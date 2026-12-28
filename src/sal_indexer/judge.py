"""Async AI Judge (rubric-v0.1) using an OpenAI-compatible LLM endpoint + optional Ed25519 signer."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

logger = logging.getLogger(__name__)

Relationship = Literal["ROOT", "EVOLUTION", "PORT_OR_REBUILD"]
VALID_RELATIONSHIPS = frozenset({"ROOT", "EVOLUTION", "PORT_OR_REBUILD"})


@dataclass(frozen=True)
class JudgeVerdict:
    """Validated verdict produced by the AI Judge."""

    target_leaf_index: int
    parent_leaf_index: int | None
    relationship: Relationship
    confidence: float
    rationale: str
    rubric_version: str
    judge_id: str
    model: str
    embedding_model: str = "BAAI/bge-m3"
    matched_candidates: tuple[dict[str, Any], ...] = ()


def normalize_chat_completions_url(api_url: str) -> str:
    """Normalize a base OpenAI-compatible URL or full endpoint to end in /chat/completions."""
    cleaned = api_url.strip().rstrip("/")
    if not cleaned:
        return cleaned
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _strip_json_fences(content: str) -> str:
    text = content.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def canonicalize_jcs(obj: Any) -> bytes:
    """Serialize a JSON-compatible Python object per RFC 8785 (JCS).

    Matches Go's `gowebpki/jcs` byte-for-byte:
    - Object keys sorted by UTF-16 code units.
    - Integer-valued finite floats (e.g. `1.0`, `0.0`) serialized as integers (`1`, `0`).
    - Compact UTF-8 output (`ensure_ascii=False`, no insignificant whitespace).
    """

    def _serialize(value: Any) -> str:
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"RFC 8785 does not permit non-finite float: {value!r}")
            if value == 0.0:
                return "0"
            if value.is_integer() and abs(value) < 1e21:
                return str(int(value))
            return json.dumps(value)
        if isinstance(value, str):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, (list, tuple)):
            return "[" + ",".join(_serialize(item) for item in value) + "]"
        if isinstance(value, dict):
            sorted_keys = sorted(
                value.keys(),
                key=lambda k: str(k).encode("utf-16-be"),
            )
            items = [
                f"{json.dumps(str(k), ensure_ascii=False)}:{_serialize(value[k])}"
                for k in sorted_keys
            ]
            return "{" + ",".join(items) + "}"
        raise TypeError(f"Unsupported type for JCS canonicalization: {type(value).__name__}")

    return _serialize(obj).encode("utf-8")


def load_ed25519_private_key(private_key_b64: str) -> Ed25519PrivateKey:
    """Decode and validate a base64 / base64url Ed25519 private key (32-byte seed or 64-byte key)."""
    raw_str = (private_key_b64 or "").strip()
    if not raw_str:
        raise ValueError("SAL_JUDGE_PRIVATE_KEY_B64 is empty or unset.")

    padded = raw_str + "=" * (-len(raw_str) % 4)
    decoded: bytes | None = None
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            candidate = decoder(padded)
            if len(candidate) in (32, 64):
                decoded = candidate
                break
        except Exception:
            continue

    if decoded is None:
        raise ValueError(
            "SAL_JUDGE_PRIVATE_KEY_B64 must be a base64-encoded 32-byte Ed25519 seed (or 64-byte key)."
        )
    seed = decoded[:32]
    return Ed25519PrivateKey.from_private_bytes(seed)


def sign_verdict_payload(payload: dict[str, Any], private_key_b64: str) -> dict[str, Any]:
    """Attach an Ed25519 `signer` block over RFC 8785 canonical JSON of a VERDICT payload."""
    private_key = load_ed25519_private_key(private_key_b64)
    public_key_bytes = private_key.public_key().public_bytes(
        encoding=Encoding.Raw,
        format=PublicFormat.Raw,
    )

    body_to_sign = {k: v for k, v in payload.items() if k != "signer"}
    canonical_body = canonicalize_jcs(body_to_sign)
    signature = private_key.sign(canonical_body)

    signed = dict(body_to_sign)
    signed["signer"] = {
        "key_algorithm": "ed25519",
        "public_key": "ed25519:" + base64.b64encode(public_key_bytes).decode("ascii"),
        "signature": base64.b64encode(signature).decode("ascii"),
    }
    return signed


def build_submit_envelope(signed_event: dict[str, Any], private_key_b64: str) -> dict[str, Any]:
    """Wrap a signed SAL event in SAL-log's `POST /v1/submit` envelope: `{"event": ..., "signature": ...}`.

    SAL-log verifies the envelope `signature` over `RFC 8785(event)` using `event.signer.public_key`.
    """
    private_key = load_ed25519_private_key(private_key_b64)
    canonical_event = canonicalize_jcs(signed_event)
    envelope_sig = private_key.sign(canonical_event)
    return {
        "event": signed_event,
        "signature": base64.b64encode(envelope_sig).decode("ascii"),
    }


def parse_fallback_models(raw: str | Sequence[str] | None) -> list[str]:
    """Parse a comma-separated string or sequence of fallback model identifiers."""
    if not raw:
        return []
    if isinstance(raw, str):
        items = raw.split(",")
    else:
        items = list(raw)
    return [str(m).strip() for m in items if str(m).strip()]


def _default_jitter() -> float:
    return random.uniform(0.5, 1.5)


def _is_reasoning_effort_error(status_code: int, body: str) -> bool:
    if status_code != 400:
        return False
    lowered = body.lower()
    return "reasoning_effort" in lowered or "thinking_level" in lowered


def _is_daily_quota_error(status_code: int, body: str) -> bool:
    if status_code != 429:
        return False
    lowered = body.lower()
    return "per day" in lowered or "requests per day" in lowered or "daily" in lowered


class AIJudge:
    """Evaluates new SUBMISSION entries against top-K prior art using rubric-v0.1."""

    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        rubric_path: Path,
        rubric_version: str = "rubric-v0.1",
        embedding_model: str = "BAAI/bge-m3",
        mode: Literal["dry-run", "live"] = "dry-run",
        judge_id: str = "sal-judge-default",
        private_key_b64: str = "",
        log_url: str = "",
        log_submit_path: str = "/v1/submit",
        log_auth_token: str = "",
        timeout: float = 45.0,
        fallback_models: str | Sequence[str] = "",
        reasoning_effort: str = "",
        min_similarity: float = 0.55,
        max_retries: int = 1,
        retry_base_delay: float = 1.0,
        jitter_fn: Callable[[], float] = _default_jitter,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_url = normalize_chat_completions_url(api_url)
        self.api_key = api_key
        self.model = model.strip()
        self.fallback_models = parse_fallback_models(fallback_models)
        seen: set[str] = set()
        chain: list[str] = []
        for m in [self.model, *self.fallback_models]:
            if m and m not in seen:
                seen.add(m)
                chain.append(m)
        self.model_chain = chain
        self.rubric_path = rubric_path
        self.rubric_version = rubric_version
        self.embedding_model = embedding_model
        self.mode = mode
        self.judge_id = judge_id
        self.private_key_b64 = private_key_b64
        self.log_url = log_url.rstrip("/")
        self.log_submit_path = "/" + (log_submit_path.strip().lstrip("/") or "v1/submit")
        self.log_auth_token = log_auth_token.strip()
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort.strip()
        self.min_similarity = float(min_similarity)
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay = max(0.0, float(retry_base_delay))
        self._jitter_fn = jitter_fn
        self._sleep_fn = sleep_fn
        self._external_client = client
        self._rubric_text: str | None = None

    def load_rubric(self) -> str:
        if self._rubric_text is None:
            self._rubric_text = self.rubric_path.read_text(encoding="utf-8")
        return self._rubric_text

    def build_user_prompt(
        self,
        candidate_leaf_index: int,
        candidate_manifest: dict[str, Any],
        prior_art: list[dict[str, Any]],
    ) -> str:
        candidate_summary = {
            "leaf_index": candidate_leaf_index,
            "domain_profile": candidate_manifest.get("domain_profile"),
            "project": candidate_manifest.get("project"),
            "claims": candidate_manifest.get("claims"),
        }
        prior_summaries = [
            {
                "leaf_index": item["leaf_index"],
                "similarity": round(float(item.get("similarity", 0.0)), 4),
                "domain_profile": item.get("domain_profile"),
                "indexed_text": item.get("indexed_text"),
                "project": (item.get("raw_json") or {}).get("project"),
            }
            for item in prior_art
        ]
        return (
            "Evaluate the following CANDIDATE manifest against the PRIOR_ART list.\n\n"
            f"CANDIDATE:\n{json.dumps(candidate_summary, indent=2)}\n\n"
            f"PRIOR_ART (sorted by semantic similarity, all leaf_index < {candidate_leaf_index}):\n"
            f"{json.dumps(prior_summaries, indent=2)}"
        )

    def parse_verdict_json(
        self,
        raw_content: str,
        candidate_leaf_index: int,
        allowed_parent_ids: set[int],
        matched_candidates: tuple[dict[str, Any], ...] = (),
        model_used: str | None = None,
    ) -> JudgeVerdict:
        cleaned = _strip_json_fences(raw_content)
        data = json.loads(cleaned)

        raw_rel = data.get("classification") or data.get("relationship") or "ROOT"
        relationship = str(raw_rel).upper()
        if relationship not in VALID_RELATIONSHIPS:
            raise ValueError(f"Invalid relationship from judge: {relationship!r}")

        parent_raw = data.get("parent_leaf_index")
        parent_leaf_index: int | None
        if relationship == "ROOT":
            parent_leaf_index = None
        else:
            if parent_raw is None:
                raise ValueError(f"Relationship {relationship} requires a non-null parent_leaf_index")
            parent_leaf_index = int(parent_raw)
            if parent_leaf_index >= candidate_leaf_index or parent_leaf_index not in allowed_parent_ids:
                raise ValueError(
                    f"parent_leaf_index {parent_leaf_index} is not a valid prior-art candidate "
                    f"for leaf {candidate_leaf_index}"
                )

        confidence = float(data.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))
        rationale = str(data.get("rationale", "")).strip()

        return JudgeVerdict(
            target_leaf_index=candidate_leaf_index,
            parent_leaf_index=parent_leaf_index,
            relationship=relationship,  # type: ignore[arg-type]
            confidence=confidence,
            rationale=rationale,
            rubric_version=self.rubric_version,
            judge_id=self.judge_id,
            model=model_used or self.model,
            embedding_model=self.embedding_model,
            matched_candidates=matched_candidates,
        )

    async def evaluate(
        self,
        candidate_leaf_index: int,
        candidate_manifest: dict[str, Any],
        prior_art: list[dict[str, Any]],
    ) -> JudgeVerdict:
        """Evaluate a candidate submission, pre-filtering via BGE-M3 similarity before calling the LLM."""
        valid_prior = [p for p in prior_art if int(p["leaf_index"]) < candidate_leaf_index]
        if not valid_prior:
            return JudgeVerdict(
                target_leaf_index=candidate_leaf_index,
                parent_leaf_index=None,
                relationship="ROOT",
                confidence=1.0,
                rationale="No prior-art submissions exist in the ledger before this entry.",
                rubric_version=self.rubric_version,
                judge_id=self.judge_id,
                model="bge-m3-prefilter",
                embedding_model=self.embedding_model,
                matched_candidates=(),
            )

        matched = tuple(
            {
                "leaf_index": int(p["leaf_index"]),
                "similarity_score": max(0.0, min(1.0, round(float(p.get("similarity", 0.0)), 6))),
            }
            for p in valid_prior
        )
        top_similarity = max(float(p.get("similarity", 0.0)) for p in valid_prior)
        if top_similarity < self.min_similarity:
            return JudgeVerdict(
                target_leaf_index=candidate_leaf_index,
                parent_leaf_index=None,
                relationship="ROOT",
                confidence=0.95,
                rationale=(
                    f"No prior-art candidates exceeded the BGE-M3 similarity threshold "
                    f"(top cosine similarity {top_similarity:.4f} < {self.min_similarity:.2f})."
                ),
                rubric_version=self.rubric_version,
                judge_id=self.judge_id,
                model="bge-m3-prefilter",
                embedding_model=self.embedding_model,
                matched_candidates=matched,
            )

        rubric_text = self.load_rubric()
        user_prompt = self.build_user_prompt(candidate_leaf_index, candidate_manifest, valid_prior)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        base_request_body: dict[str, Any] = {
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": rubric_text},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.reasoning_effort:
            base_request_body["reasoning_effort"] = self.reasoning_effort

        payload, winning_model = await self._post_chat_completions(
            candidate_leaf_index=candidate_leaf_index,
            headers=headers,
            base_request_body=base_request_body,
        )

        content = payload["choices"][0]["message"]["content"]
        allowed_ids = {int(p["leaf_index"]) for p in valid_prior}
        return self.parse_verdict_json(
            content,
            candidate_leaf_index,
            allowed_ids,
            matched_candidates=matched,
            model_used=winning_model,
        )

    async def _post_chat_completions(
        self,
        candidate_leaf_index: int,
        headers: dict[str, str],
        base_request_body: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        """POST across model_chain with jittered backoff, 400 reasoning_effort strip, and failover."""
        req_timeout = httpx.Timeout(
            connect=min(15.0, self.timeout),
            read=self.timeout,
            write=min(30.0, self.timeout),
            pool=min(15.0, self.timeout),
        )
        last_exc: Exception | None = None

        async with self._client_context() as client:
            for model_idx, model_name in enumerate(self.model_chain):
                has_fallback = model_idx < (len(self.model_chain) - 1)
                request_body = dict(base_request_body)
                request_body["model"] = model_name
                stripped_reasoning_effort = False
                attempt = 0

                while attempt <= self.max_retries:
                    try:
                        resp = await client.post(
                            self.api_url,
                            headers=headers,
                            json=request_body,
                            timeout=req_timeout,
                        )
                    except httpx.TimeoutException as exc:
                        last_exc = exc
                        if attempt < self.max_retries:
                            delay = (self.retry_base_delay * (2**attempt)) * self._jitter_fn()
                            logger.warning(
                                "Judge LLM model=%s timed out after %.1fs for leaf %d (attempt %d/%d); retrying in %.2fs.",
                                model_name,
                                self.timeout,
                                candidate_leaf_index,
                                attempt + 1,
                                self.max_retries + 1,
                                delay,
                            )
                            if delay > 0:
                                await self._sleep_fn(delay)
                            attempt += 1
                            continue
                        if has_fallback:
                            logger.warning(
                                "Judge LLM model=%s timed out after %.1fs for leaf %d; failing over to %s.",
                                model_name,
                                self.timeout,
                                candidate_leaf_index,
                                self.model_chain[model_idx + 1],
                            )
                            break
                        logger.error(
                            "Judge LLM model=%s timed out after %.1fs for leaf %d (all models exhausted): %s",
                            model_name,
                            self.timeout,
                            candidate_leaf_index,
                            exc,
                        )
                        raise

                    if 200 <= resp.status_code < 300:
                        return resp.json(), model_name

                    body_preview = (resp.text or "")[:500]

                    # Strip reasoning_effort once if this specific model rejects it with HTTP 400
                    if (
                        _is_reasoning_effort_error(resp.status_code, body_preview)
                        and "reasoning_effort" in request_body
                        and not stripped_reasoning_effort
                    ):
                        logger.warning(
                            "Judge LLM model=%s rejected reasoning_effort for leaf %d (HTTP 400); retrying once without reasoning_effort.",
                            model_name,
                            candidate_leaf_index,
                        )
                        request_body.pop("reasoning_effort", None)
                        stripped_reasoning_effort = True
                        continue

                    # Daily quota 429: fail straight over to the next fallback model without burning retries
                    if _is_daily_quota_error(resp.status_code, body_preview):
                        if has_fallback:
                            logger.warning(
                                "Judge LLM model=%s hit daily quota (HTTP 429) for leaf %d; failing straight over to %s. Body: %s",
                                model_name,
                                candidate_leaf_index,
                                self.model_chain[model_idx + 1],
                                body_preview,
                            )
                            break
                        logger.error(
                            "Judge LLM model=%s hit daily quota (HTTP 429) for leaf %d and no fallback models remain. Body: %s",
                            model_name,
                            candidate_leaf_index,
                            body_preview,
                        )
                        resp.raise_for_status()

                    retryable = resp.status_code == 429 or 500 <= resp.status_code < 600
                    if retryable and attempt < self.max_retries:
                        delay = (self.retry_base_delay * (2**attempt)) * self._jitter_fn()
                        retry_after = resp.headers.get("Retry-After")
                        if retry_after and retry_after.isdigit():
                            delay = max(delay, min(float(retry_after), 60.0))
                        logger.warning(
                            "Judge LLM model=%s HTTP %d for leaf %d (attempt %d/%d); retrying in %.2fs. Body: %s",
                            model_name,
                            resp.status_code,
                            candidate_leaf_index,
                            attempt + 1,
                            self.max_retries + 1,
                            delay,
                            body_preview,
                        )
                        if delay > 0:
                            await self._sleep_fn(delay)
                        attempt += 1
                        continue

                    if (retryable or resp.status_code == 404) and has_fallback:
                        logger.warning(
                            "Judge LLM model=%s failed with HTTP %d for leaf %d; failing over to %s. Body: %s",
                            model_name,
                            resp.status_code,
                            candidate_leaf_index,
                            self.model_chain[model_idx + 1],
                            body_preview,
                        )
                        break

                    logger.error(
                        "Judge LLM model=%s HTTP %d for leaf %d (non-retryable or all models exhausted). Body: %s",
                        model_name,
                        resp.status_code,
                        candidate_leaf_index,
                        body_preview,
                    )
                    resp.raise_for_status()

        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Judge LLM request failed unexpectedly for leaf {candidate_leaf_index}")

    def build_verdict_event(self, verdict: JudgeVerdict) -> dict[str, Any]:
        """Convert a JudgeVerdict into a SAL events-v0.1.schema.json compliant VERDICT event."""
        rationale = (verdict.rationale or "").strip()
        if len(rationale) < 20:
            rationale = (
                f"{rationale} (Automated SAL {verdict.relationship} classification.)"
            ).strip()
        return {
            "spec_version": "0.1",
            "event_type": "VERDICT",
            "submission_leaf_index": verdict.target_leaf_index,
            "classification": verdict.relationship,
            "parent_leaf_index": verdict.parent_leaf_index,
            "confidence": verdict.confidence,
            "rubric_version": verdict.rubric_version,
            "embedding_model": verdict.embedding_model,
            "judge_model": verdict.model,
            "matched_candidates": list(verdict.matched_candidates),
            "rationale": rationale,
        }

    def build_signed_verdict_event(self, verdict: JudgeVerdict) -> dict[str, Any]:
        """Build and Ed25519-sign a SAL events-v0.1.schema.json VERDICT event."""
        event = self.build_verdict_event(verdict)
        return sign_verdict_payload(event, self.private_key_b64)

    def build_signed_submit_envelope(self, verdict: JudgeVerdict) -> dict[str, Any]:
        """Build the full `{"event": ..., "signature": ...}` envelope for SAL-log `POST /v1/submit`."""
        signed_event = self.build_signed_verdict_event(verdict)
        return build_submit_envelope(signed_event, self.private_key_b64)

    async def submit_signed_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST a pre-signed VERDICT envelope (or signed event) to `<SAL_LOG_URL><SAL_LOG_SUBMIT_PATH>`."""
        if not self.log_url:
            raise ValueError("SAL_LOG_URL must be configured in live judge mode.")

        if "event" in payload and "signature" in payload:
            envelope = payload
            leaf_idx = (payload.get("event") or {}).get("submission_leaf_index")
        else:
            envelope = build_submit_envelope(payload, self.private_key_b64)
            leaf_idx = payload.get("submission_leaf_index")

        submit_url = f"{self.log_url}{self.log_submit_path}"
        headers = {"Content-Type": "application/json"}
        if self.log_auth_token:
            headers["Authorization"] = f"Bearer {self.log_auth_token}"

        async with self._client_context() as client:
            resp = await client.post(
                submit_url,
                headers=headers,
                json=envelope,
                timeout=httpx.Timeout(self.timeout),
            )
            if not (200 <= resp.status_code < 300):
                body_preview = (resp.text or "")[:500]
                logger.error(
                    "SAL-log verdict submission failed (HTTP %d) at %s for submission_leaf_index=%s. Body: %s",
                    resp.status_code,
                    submit_url,
                    leaf_idx,
                    body_preview,
                )
                resp.raise_for_status()
            return resp.json() if resp.content else {"status": "submitted"}

    async def submit_live_verdict(self, verdict: JudgeVerdict) -> dict[str, Any]:
        """Sign the VERDICT with Ed25519 and POST the JCS envelope to SAL-log (used in live mode)."""
        envelope = self.build_signed_submit_envelope(verdict)
        return await self.submit_signed_event(envelope)

    def _client_context(self) -> _AsyncClientCtx:
        return _AsyncClientCtx(self._external_client, self.timeout)


class _AsyncClientCtx:
    def __init__(self, external: httpx.AsyncClient | None, timeout: float) -> None:
        self._external = external
        self._timeout = timeout
        self._owned: httpx.AsyncClient | None = None

    async def __aenter__(self) -> httpx.AsyncClient:
        if self._external is not None:
            return self._external
        self._owned = httpx.AsyncClient(timeout=self._timeout)
        return self._owned

    async def __aexit__(self, *args: Any) -> None:
        if self._owned is not None:
            await self._owned.aclose()
