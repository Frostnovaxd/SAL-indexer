"""Tests for Gemini judge compat, similarity pre-filter, domain_profile fallback, METADATA_UPDATE, and backfills."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from sal_indexer.api import create_app
from sal_indexer.backlink import BacklinkVerifier, extract_project_urls
from sal_indexer.config import Settings
from sal_indexer.embedder import BGEM3Embedder
from sal_indexer.graph import InMemoryLineageStore
from sal_indexer.judge import AIJudge, normalize_chat_completions_url
from sal_indexer.metadata import merge_manifest_overlay, resolve_domain_profile
from sal_indexer.tailer import LogEntry, TLogTailer
from sal_indexer.worker import IndexerWorker


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        ),
        (
            "https://api.openai.com/v1",
            "https://api.openai.com/v1/chat/completions",
        ),
        (
            "https://api.openai.com/v1/chat/completions",
            "https://api.openai.com/v1/chat/completions",
        ),
    ],
)
def test_normalize_chat_completions_url(raw_url: str, expected: str) -> None:
    assert normalize_chat_completions_url(raw_url) == expected


@pytest.mark.asyncio
async def test_judge_reasoning_effort_and_429_retry_with_fence_stripping(tmp_path: Path) -> None:
    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON only.", encoding="utf-8")

    base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
    expected_url = f"{base_url}/chat/completions"

    fenced_json = (
        "```json\n"
        + json.dumps(
            {
                "classification": "EVOLUTION",
                "parent_leaf_index": 0,
                "confidence": 0.89,
                "rationale": "Extends leaf 0 with new distributed verification claims.",
            }
        )
        + "\n```"
    )

    with respx.mock() as router:
        route = router.post(expected_url).mock(
            side_effect=[
                httpx.Response(429, text="Rate limit exceeded"),
                httpx.Response(503, text="Backend temporarily unavailable"),
                httpx.Response(
                    200,
                    json={"choices": [{"message": {"content": fenced_json}}]},
                ),
            ]
        )

        async with httpx.AsyncClient() as client:
            judge = AIJudge(
                api_url=base_url,
                api_key="gem-key",
                model="gemini-3.5-flash-lite",
                rubric_path=rubric,
                reasoning_effort="low",
                min_similarity=0.55,
                max_retries=3,
                retry_base_delay=0.0,
                client=client,
            )
            verdict = await judge.evaluate(
                candidate_leaf_index=2,
                candidate_manifest={"claims": {"problem_statement": "Distributed ledger"}},
                prior_art=[{"leaf_index": 0, "similarity": 0.82, "indexed_text": "Ledger"}],
            )

    assert route.call_count == 3
    sent_body = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert sent_body["reasoning_effort"] == "low"
    assert sent_body["response_format"] == {"type": "json_object"}
    assert verdict.relationship == "EVOLUTION"
    assert verdict.parent_leaf_index == 0
    assert verdict.model == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_judge_omits_reasoning_effort_when_unset(tmp_path: Path) -> None:
    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON only.", encoding="utf-8")
    url = "https://api.openai.com/v1/chat/completions"

    with respx.mock() as router:
        route = router.post(url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "classification": "ROOT",
                                        "parent_leaf_index": None,
                                        "confidence": 0.9,
                                        "rationale": "Distinct functional claims.",
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        )
        async with httpx.AsyncClient() as client:
            judge = AIJudge(
                api_url=url,
                api_key="k",
                model="gpt-4o-mini",
                rubric_path=rubric,
                reasoning_effort="",
                min_similarity=0.55,
                client=client,
            )
            verdict = await judge.evaluate(
                candidate_leaf_index=1,
                candidate_manifest={"claims": {"problem_statement": "Something"}},
                prior_art=[{"leaf_index": 0, "similarity": 0.75, "indexed_text": "Other"}],
            )

    assert verdict.relationship == "ROOT"
    sent_body = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert "reasoning_effort" not in sent_body
    assert sent_body["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_similarity_prefilter_bypasses_llm(tmp_path: Path) -> None:
    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON only.", encoding="utf-8")
    url = "https://api.openai.com/v1/chat/completions"

    with respx.mock(assert_all_called=False) as router:
        route = router.post(url).mock(return_value=httpx.Response(500, text="Should never be called"))
        async with httpx.AsyncClient() as client:
            judge = AIJudge(
                api_url=url,
                api_key="k",
                model="gemini-3.5-flash-lite",
                rubric_path=rubric,
                min_similarity=0.55,
                client=client,
            )
            verdict = await judge.evaluate(
                candidate_leaf_index=3,
                candidate_manifest={"claims": {"problem_statement": "Completely unrelated domain"}},
                prior_art=[{"leaf_index": 0, "similarity": 0.41, "indexed_text": "Other software"}],
            )

    assert route.call_count == 0
    assert verdict.relationship == "ROOT"
    assert verdict.parent_leaf_index is None
    assert verdict.model == "bge-m3-prefilter"
    assert "0.4100 < 0.55" in verdict.rationale


def test_domain_profile_fallback_and_multi_field_url_extraction() -> None:
    v01_manifest = {
        "domain_profile": {"profile_type": "general_software"},
        "project": {
            "name": "SAL",
            "homepage_url": "https://sal.arflabs.dev",
            "repository_url": "https://github.com/Frostnovaxd/SAL-spec",
            "canonical_urls": [
                "https://sal.arflabs.dev",
                "https://docs.sal.arflabs.dev",
            ],
            "url": "https://legacy.sal.arflabs.dev",
        },
    }
    assert resolve_domain_profile(v01_manifest, None) == "general_software"
    assert resolve_domain_profile({"domain_profile": {"type": "game"}}, None) == "game"

    urls = extract_project_urls(v01_manifest)
    assert urls == [
        "https://sal.arflabs.dev",
        "https://docs.sal.arflabs.dev",
        "https://github.com/Frostnovaxd/SAL-spec",
        "https://legacy.sal.arflabs.dev",
    ]


class _OverlayTestDB(InMemoryLineageStore):
    """In-memory DB supporting log_entries, embeddings, verified_urls, overlays, and backfills."""

    def __init__(self) -> None:
        super().__init__()
        self.event_types: dict[int, str] = {}
        self.embeddings: dict[int, tuple[list[float], str, str | None]] = {}
        self.verified_urls: dict[int, list[dict[str, Any]]] = {}
        self.overlays: dict[int, dict[str, Any]] = {}

    def insert_log_entry(self, leaf_index: int, event_type: str, raw_json: dict[str, Any]) -> bool:
        if leaf_index in self.entries:
            return False
        self.entries[leaf_index] = dict(raw_json)
        self.event_types[leaf_index] = event_type
        return True

    def get_log_entry(self, leaf_index: int) -> dict[str, Any] | None:
        if leaf_index not in self.entries:
            return None
        return {
            "leaf_index": leaf_index,
            "event_type": self.event_types[leaf_index],
            "raw_json": self.entries[leaf_index],
            "ingested_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        }

    def upsert_embedding(
        self,
        leaf_index: int,
        embedding: Sequence[float],
        indexed_text: str,
        domain_profile: str | None,
    ) -> None:
        self.embeddings[leaf_index] = (list(embedding), indexed_text, domain_profile)

    def search_similar_prior(
        self,
        query_embedding: Sequence[float],
        current_leaf_index: int,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        rows = []
        for idx, (vec, txt, dom) in self.embeddings.items():
            if idx < current_leaf_index and self.event_types.get(idx) == "SUBMISSION":
                sim = sum(a * b for a, b in zip(query_embedding, vec))
                rows.append(
                    {
                        "leaf_index": idx,
                        "raw_json": self.entries[idx],
                        "indexed_text": txt,
                        "domain_profile": dom,
                        "similarity": sim,
                    }
                )
        rows.sort(key=lambda r: r["similarity"], reverse=True)
        return rows[:limit]

    def search_semantic(
        self,
        query_embedding: Sequence[float],
        domain: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        rows = []
        for idx, (vec, txt, dom) in self.embeddings.items():
            eff_dom = resolve_domain_profile(self.entries[idx], dom)
            if domain is not None and eff_dom != domain:
                continue
            sim = sum(a * b for a, b in zip(query_embedding, vec))
            edge = self.edges.get(idx)
            ov = self.overlays.get(idx) or {}
            rows.append(
                {
                    "leaf_index": idx,
                    "event_type": self.event_types.get(idx, "SUBMISSION"),
                    "raw_json": self.entries[idx],
                    "indexed_text": txt,
                    "domain_profile": dom,  # deliberately pass stored (possibly None) to test fallback
                    "similarity": sim,
                    "parent_leaf_index": edge.parent_leaf_index if edge else None,
                    "relationship": edge.relationship if edge else None,
                    "confidence": edge.confidence if edge else None,
                    "rubric_version": edge.rubric_version if edge else None,
                    "metadata_update_leaf_index": ov.get("latest_update_leaf_index"),
                    "updated_project": ov.get("updated_project"),
                    "updated_identity_proofs": ov.get("updated_identity_proofs"),
                    "children_count": self.children_count(idx),
                }
            )
        rows.sort(key=lambda r: r["similarity"], reverse=True)
        return rows[:limit]

    def upsert_verified_url(
        self,
        leaf_index: int,
        url: str,
        is_verified: bool,
        verification_method: str | None,
    ) -> None:
        existing = [u for u in self.verified_urls.get(leaf_index, []) if u["url"] != url]
        existing.append(
            {
                "leaf_index": leaf_index,
                "url": url,
                "is_verified": is_verified,
                "verification_method": verification_method,
                "last_checked_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
            }
        )
        self.verified_urls[leaf_index] = existing

    def get_verified_urls_for_leaf(self, leaf_index: int) -> list[dict[str, Any]]:
        return list(self.verified_urls.get(leaf_index, []))

    def get_verified_urls_for_leaves(self, leaf_indices: Sequence[int]) -> dict[int, list[dict[str, Any]]]:
        return {idx: list(self.verified_urls.get(idx, [])) for idx in leaf_indices}

    def upsert_metadata_overlay(
        self,
        target_leaf_index: int,
        latest_update_leaf_index: int,
        updated_project: dict[str, Any],
        updated_identity_proofs: list[dict[str, Any]] | None = None,
    ) -> None:
        prev = self.overlays.get(target_leaf_index)
        merged_proj = dict(prev["updated_project"]) if prev else {}
        merged_proj.update(updated_project)
        self.overlays[target_leaf_index] = {
            "target_leaf_index": target_leaf_index,
            "latest_update_leaf_index": max(
                latest_update_leaf_index,
                prev["latest_update_leaf_index"] if prev else -1,
            ),
            "updated_project": merged_proj,
            "updated_identity_proofs": (
                updated_identity_proofs
                if updated_identity_proofs is not None
                else (prev["updated_identity_proofs"] if prev else None)
            ),
        }

    def get_metadata_overlay(self, target_leaf_index: int) -> dict[str, Any] | None:
        return self.overlays.get(target_leaf_index)

    def get_entry_detail(self, leaf_index: int) -> dict[str, Any] | None:
        if leaf_index not in self.entries:
            return None
        edge = self.edges.get(leaf_index)
        ov = self.overlays.get(leaf_index) or {}
        return {
            "leaf_index": leaf_index,
            "event_type": self.event_types[leaf_index],
            "raw_json": self.entries[leaf_index],
            "ingested_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "domain_profile": None,  # test fallback
            "parent_leaf_index": edge.parent_leaf_index if edge else None,
            "relationship": edge.relationship if edge else None,
            "confidence": edge.confidence if edge else None,
            "rationale": edge.rationale if edge else None,
            "rubric_version": edge.rubric_version if edge else None,
            "verdict_leaf_index": edge.verdict_leaf_index if edge else None,
            "metadata_update_leaf_index": ov.get("latest_update_leaf_index"),
            "updated_project": ov.get("updated_project"),
            "updated_identity_proofs": ov.get("updated_identity_proofs"),
            "children_count": self.children_count(leaf_index),
        }

    def get_submissions_missing_verified_urls(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = []
        for idx in sorted(self.entries):
            if self.event_types[idx] == "SUBMISSION" and not self.verified_urls.get(idx):
                ov = self.overlays.get(idx) or {}
                rows.append(
                    {
                        "leaf_index": idx,
                        "raw_json": self.entries[idx],
                        "updated_project": ov.get("updated_project"),
                        "updated_identity_proofs": ov.get("updated_identity_proofs"),
                    }
                )
        return rows[:limit]

    def get_submissions_missing_verdicts(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = []
        for idx in sorted(self.entries):
            if self.event_types[idx] == "SUBMISSION" and idx not in self.edges:
                emb = self.embeddings.get(idx)
                emb_text = "[" + ",".join(str(x) for x in emb[0]) + "]" if emb else None
                rows.append(
                    {
                        "leaf_index": idx,
                        "raw_json": self.entries[idx],
                        "embedding_text": emb_text,
                    }
                )
        return rows[:limit]


@pytest.mark.asyncio
async def test_metadata_update_signer_validation_overlay_and_api(tmp_path: Path) -> None:
    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON.", encoding="utf-8")

    db = _OverlayTestDB()
    embedder = BGEM3Embedder(mock=True)
    settings = Settings(embedding_mock=True, judge_mode="dry-run")

    original_manifest = {
        "spec_version": "0.1",
        "event_type": "SUBMISSION",
        "project": {
            "name": "SAL",
            "version": "0.1.0",
            "license": "AGPL-3.0-or-later",
            "homepage_url": "https://old.example.org",
        },
        "signer": {
            "key_algorithm": "ed25519",
            "public_key": "ed25519:VALIDKEY1234567890",
        },
        "claims": {
            "target_user": "Developers",
            "problem_statement": "Software provenance tracking",
            "functional_claims": ["Append-only log"],
        },
        "domain_profile": {"profile_type": "general_software"},
    }

    with respx.mock(assert_all_called=False) as router:
        router.get("https://old.example.org").mock(return_value=httpx.Response(200, text="no link"))
        router.get("https://old.example.org/.well-known/sal.txt").mock(return_value=httpx.Response(404))
        router.get("https://new.example.org").mock(
            return_value=httpx.Response(200, text='<a href="https://sal.arflabs.dev/entry/0">SAL</a>')
        )

        async with httpx.AsyncClient() as client:
            worker = IndexerWorker(
                settings=settings,
                db=db,  # type: ignore[arg-type]
                tailer=TLogTailer(base_url="https://sal.arflabs.dev", client=client),
                embedder=embedder,
                judge=AIJudge(
                    api_url="https://api.openai.com/v1",
                    api_key="k",
                    model="gpt-4o-mini",
                    rubric_path=rubric,
                    client=client,
                ),
                backlink_verifier=BacklinkVerifier(
                    public_entry_base_url="https://sal.arflabs.dev/entry",
                    client=client,
                ),
            )

            # Ingest original SUBMISSION leaf 0
            await worker.process_entry(LogEntry(leaf_index=0, event_type="SUBMISSION", raw_json=original_manifest))
            assert db.entries[0]["project"]["homepage_url"] == "https://old.example.org"

            # Mismatched signer METADATA_UPDATE leaf 1 MUST be ignored
            bad_update = {
                "spec_version": "0.1.2",
                "event_type": "METADATA_UPDATE",
                "target_leaf_index": 0,
                "updated_project": {"homepage_url": "https://attacker.example.org"},
                "signer": {"key_algorithm": "ed25519", "public_key": "ed25519:ATTACKERKEY999"},
            }
            await worker.process_entry(LogEntry(leaf_index=1, event_type="METADATA_UPDATE", raw_json=bad_update))
            assert db.get_metadata_overlay(0) is None

            # Matching signer (without 'ed25519:' prefix to test normalization!) MUST apply overlay
            good_update = {
                "spec_version": "0.1.2",
                "event_type": "METADATA_UPDATE",
                "target_leaf_index": 0,
                "updated_project": {
                    "version": "0.1.2",
                    "canonical_urls": ["https://new.example.org"],
                    "name": "ShouldBeIgnoredBecauseNotMutable",
                },
                "signer": {"key_algorithm": "ed25519", "public_key": "VALIDKEY1234567890"},
            }
            await worker.process_entry(LogEntry(leaf_index=2, event_type="METADATA_UPDATE", raw_json=good_update))

    # Original raw_json in log_entries MUST remain immutable
    assert db.entries[0]["project"]["version"] == "0.1.0"
    assert "canonical_urls" not in db.entries[0]["project"]

    # Overlay applied & backlink re-verified for new canonical URL
    ov = db.get_metadata_overlay(0)
    assert ov is not None
    assert ov["latest_update_leaf_index"] == 2
    assert "name" not in ov["updated_project"]
    verified_by_url = {u["url"]: u for u in db.get_verified_urls_for_leaf(0)}
    assert verified_by_url["https://new.example.org"]["is_verified"] is True
    assert verified_by_url["https://new.example.org"]["verification_method"] == "backlink"

    # FastAPI Read API returns merged effective metadata + metadata_update_leaf_index + domain_profile
    app = create_app(db=db, embedder=embedder)
    api_client = TestClient(app)

    entry_resp = api_client.get("/v1/entry/0")
    assert entry_resp.status_code == 200
    entry_body = entry_resp.json()
    assert entry_body["metadata_update_leaf_index"] == 2
    assert entry_body["domain_profile"] == "general_software"
    assert entry_body["manifest"]["project"]["version"] == "0.1.2"
    assert entry_body["manifest"]["project"]["name"] == "SAL"
    assert entry_body["manifest"]["project"]["canonical_urls"] == ["https://new.example.org"]

    search_resp = api_client.get("/v1/search", params={"q": "Software provenance"})
    assert search_resp.status_code == 200
    hit = search_resp.json()["results"][0]
    assert hit["domain_profile"] == "general_software"
    assert hit["metadata_update_leaf_index"] == 2
    assert hit["project"]["version"] == "0.1.2"


@pytest.mark.asyncio
async def test_worker_startup_backfill_self_heals_missing_verdicts_and_backlinks(tmp_path: Path) -> None:
    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON.", encoding="utf-8")

    db = _OverlayTestDB()
    embedder = BGEM3Embedder(mock=True)
    settings = Settings(embedding_mock=True, judge_mode="dry-run")

    # Seed a historical SUBMISSION leaf 0 with NO verified_urls and NO lineage_edges
    manifest = {
        "spec_version": "0.1",
        "event_type": "SUBMISSION",
        "project": {
            "name": "Genesis",
            "homepage_url": "https://genesis.example.org",
        },
        "claims": {
            "target_user": "Maintainers",
            "problem_statement": "Original software provenance",
            "functional_claims": ["Tamper-evident ledger"],
        },
        "domain_profile": {"profile_type": "general_software"},
    }
    db.insert_log_entry(0, "SUBMISSION", manifest)

    with respx.mock() as router:
        router.get("https://genesis.example.org").mock(
            return_value=httpx.Response(200, text="sal-entry:0")
        )

        async with httpx.AsyncClient() as client:
            worker = IndexerWorker(
                settings=settings,
                db=db,  # type: ignore[arg-type]
                tailer=TLogTailer(base_url="https://sal.arflabs.dev", client=client),
                embedder=embedder,
                judge=AIJudge(
                    api_url="https://api.openai.com/v1",
                    api_key="k",
                    model="gemini-3.5-flash-lite",
                    rubric_path=rubric,
                    client=client,
                ),
                backlink_verifier=BacklinkVerifier(
                    public_entry_base_url="https://sal.arflabs.dev/entry",
                    client=client,
                ),
            )
            counts = await worker.backfill_missing()

    assert counts == {"verified_urls": 1, "verdicts": 1}
    assert 0 in db.edges
    assert db.edges[0].relationship == "ROOT"
    urls = db.get_verified_urls_for_leaf(0)
    assert len(urls) == 1
    assert urls[0]["url"] == "https://genesis.example.org"
    assert urls[0]["is_verified"] is True


@pytest.mark.asyncio
async def test_judge_503_failover_jitter_and_winning_model(tmp_path: Path) -> None:
    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON only.", encoding="utf-8")
    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

    sleep_delays: list[float] = []
    jitter_values = iter([0.75, 1.25])

    async def _fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    def _fake_jitter() -> float:
        return next(jitter_values, 1.0)

    requested_models: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requested_models.append(body["model"])
        if body["model"] == "gemini-3.5-flash-lite":
            return httpx.Response(503, text="Model overloaded")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "classification": "EVOLUTION",
                                    "parent_leaf_index": 0,
                                    "confidence": 0.86,
                                    "rationale": "Fallback model succeeded after primary 503.",
                                }
                            )
                        }
                    }
                ]
            },
        )

    with respx.mock() as router:
        router.post(url).mock(side_effect=_handler)
        async with httpx.AsyncClient() as client:
            judge = AIJudge(
                api_url=url,
                api_key="k",
                model="gemini-3.5-flash-lite",
                fallback_models="gemini-3.1-flash-lite,gemini-3.8-flash",
                rubric_path=rubric,
                max_retries=1,  # 2 attempts per model
                retry_base_delay=2.0,
                jitter_fn=_fake_jitter,
                sleep_fn=_fake_sleep,
                client=client,
            )
            verdict = await judge.evaluate(
                candidate_leaf_index=5,
                candidate_manifest={"claims": {"problem_statement": "Evolutionary ledger"}},
                prior_art=[{"leaf_index": 0, "similarity": 0.88, "indexed_text": "Base ledger"}],
            )

    # Primary tried twice (attempt 0 + 1 retry), then failed over to second model
    assert requested_models == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ]
    # Jittered backoff delay: base=2.0 * 2^0 * 0.75 = 1.5s
    assert sleep_delays == [1.5]
    # Winning fallback model is recorded on verdict and event payload
    assert verdict.model == "gemini-3.1-flash-lite"
    assert judge.build_verdict_event(verdict)["judge_model"] == "gemini-3.1-flash-lite"


@pytest.mark.asyncio
async def test_judge_400_strips_reasoning_effort_before_failover(tmp_path: Path) -> None:
    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON only.", encoding="utf-8")
    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

    seen_bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(
                400,
                text='{"error":{"message":"Unsupported parameter: reasoning_effort / thinking_level"}}',
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "classification": "ROOT",
                                    "parent_leaf_index": None,
                                    "confidence": 0.92,
                                    "rationale": "Distinct claims after stripping reasoning_effort.",
                                }
                            )
                        }
                    }
                ]
            },
        )

    with respx.mock() as router:
        router.post(url).mock(side_effect=_handler)
        async with httpx.AsyncClient() as client:
            judge = AIJudge(
                api_url=url,
                api_key="k",
                model="gemini-3.1-flash-lite",
                fallback_models="gemini-3.8-flash",
                reasoning_effort="minimal",
                rubric_path=rubric,
                max_retries=1,
                retry_base_delay=0.0,
                client=client,
            )
            verdict = await judge.evaluate(
                candidate_leaf_index=4,
                candidate_manifest={"claims": {"problem_statement": "Unique tool"}},
                prior_art=[{"leaf_index": 0, "similarity": 0.72, "indexed_text": "Other tool"}],
            )

    # Retried once on the SAME model without reasoning_effort, without needing failover
    assert len(seen_bodies) == 2
    assert seen_bodies[0]["model"] == "gemini-3.1-flash-lite"
    assert seen_bodies[0]["reasoning_effort"] == "minimal"
    assert seen_bodies[1]["model"] == "gemini-3.1-flash-lite"
    assert "reasoning_effort" not in seen_bodies[1]
    assert verdict.model == "gemini-3.1-flash-lite"
    assert verdict.relationship == "ROOT"


def test_default_judge_timeout_and_retry_budget() -> None:
    s = Settings()
    assert s.judge_timeout_seconds == 45.0
    assert s.judge_max_retries == 1
    assert s.judge_fallback_models == ""


@pytest.mark.asyncio
async def test_submit_live_verdict_posts_to_v1_submit_with_auth_and_valid_signature(tmp_path: Path) -> None:
    import base64
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
    from sal_indexer.judge import JudgeVerdict, canonicalize_jcs

    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON.", encoding="utf-8")

    priv = Ed25519PrivateKey.generate()
    priv_b64 = base64.b64encode(priv.private_bytes_raw()).decode("ascii")

    verdict = JudgeVerdict(
        target_leaf_index=3,
        parent_leaf_index=0,
        relationship="EVOLUTION",
        confidence=1.0,  # integer-valued float: RFC 8785 JCS must serialize as `1`, not `1.0`
        rationale="Builds on leaf 0 with distributed verification capabilities.",
        rubric_version="rubric-v0.1",
        judge_id="sal-judge-1",
        model="gemini-3.1-flash-lite",
        embedding_model="BAAI/bge-m3",
        matched_candidates=({"leaf_index": 0, "similarity_score": 0.84},),
    )

    with respx.mock() as router:
        route = router.post("https://sal.arflabs.dev/v1/submit").mock(
            return_value=httpx.Response(201, json={"leaf_index": 4})
        )
        async with httpx.AsyncClient() as client:
            judge = AIJudge(
                api_url="https://api.openai.com/v1",
                api_key="llm-key",
                model="gemini-3.1-flash-lite",
                rubric_path=rubric,
                mode="live",
                private_key_b64=priv_b64,
                log_url="https://sal.arflabs.dev",
                log_auth_token="sal-secret-token",
                client=client,
            )
            result = await judge.submit_live_verdict(verdict)

    assert result == {"leaf_index": 4}
    assert route.call_count == 1
    req = route.calls[0].request
    assert str(req.url) == "https://sal.arflabs.dev/v1/submit"
    assert req.headers["Authorization"] == "Bearer sal-secret-token"

    envelope = json.loads(req.content.decode("utf-8"))
    assert set(envelope.keys()) == {"event", "signature"}
    event = envelope["event"]
    assert set(event.keys()) == {
        "spec_version",
        "event_type",
        "submission_leaf_index",
        "classification",
        "parent_leaf_index",
        "confidence",
        "rubric_version",
        "embedding_model",
        "judge_model",
        "matched_candidates",
        "rationale",
        "signer",
    }
    assert event["event_type"] == "VERDICT"
    assert event["submission_leaf_index"] == 3
    assert event["classification"] == "EVOLUTION"
    assert event["judge_model"] == "gemini-3.1-flash-lite"

    # Verify SAL-log's exact envelope verification: signature over RFC 8785 JCS of full `event`
    signer = event["signer"]
    assert signer["key_algorithm"] == "ed25519"
    pub_raw = base64.b64decode(signer["public_key"].removeprefix("ed25519:"))
    env_sig_raw = base64.b64decode(envelope["signature"])
    canonical_event = canonicalize_jcs(event)
    assert b'"confidence":1,' in canonical_event
    Ed25519PublicKey.from_public_bytes(pub_raw).verify(env_sig_raw, canonical_event)


def test_startup_fail_fast_validation_for_live_and_dry_run_warning(caplog: pytest.LogCaptureFixture) -> None:
    import base64
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from sal_indexer.worker import validate_judge_startup_config

    # Live mode missing private key -> fails fast
    with pytest.raises(ValueError, match="SAL_JUDGE_PRIVATE_KEY_B64"):
        validate_judge_startup_config(
            Settings(judge_mode="live", judge_private_key_b64="", log_auth_token="tok")
        )

    # Live mode invalid base64 / wrong length key -> fails fast
    with pytest.raises(ValueError, match="SAL_JUDGE_PRIVATE_KEY_B64"):
        validate_judge_startup_config(
            Settings(judge_mode="live", judge_private_key_b64="not-a-valid-key", log_auth_token="tok")
        )

    valid_key = base64.b64encode(Ed25519PrivateKey.generate().private_bytes_raw()).decode("ascii")

    # Live mode missing SAL_LOG_AUTH_TOKEN -> fails fast
    with pytest.raises(ValueError, match="SAL_LOG_AUTH_TOKEN"):
        validate_judge_startup_config(
            Settings(judge_mode="live", judge_private_key_b64=valid_key, log_auth_token="")
        )

    # Live mode with both valid key and token -> passes
    validate_judge_startup_config(
        Settings(judge_mode="live", judge_private_key_b64=valid_key, log_auth_token="tok")
    )

    # Non-local dry-run logs a clear warning
    caplog.clear()
    with caplog.at_level("WARNING"):
        validate_judge_startup_config(
            Settings(judge_mode="dry-run", log_url="https://sal.arflabs.dev")
        )
    assert any("dry-run" in r.message and "sal.arflabs.dev" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_live_mode_publishes_genesis_prefilter_and_backfills_unlogged_idempotently(tmp_path: Path) -> None:
    import base64
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON.", encoding="utf-8")
    priv_b64 = base64.b64encode(Ed25519PrivateKey.generate().private_bytes_raw()).decode("ascii")

    class _FullLiveDB(_OverlayTestDB):
        def __init__(self) -> None:
            super().__init__()
            self.pending: dict[int, dict[str, Any]] = {}

        def upsert_pending_verdict(
            self,
            submission_leaf_index: int,
            signed_payload: dict[str, Any],
            attempts: int = 0,
            last_error: str | None = None,
        ) -> None:
            self.pending[submission_leaf_index] = {
                "submission_leaf_index": submission_leaf_index,
                "signed_payload": signed_payload,
                "attempts": attempts,
                "last_error": last_error,
            }

        def delete_pending_verdict(self, submission_leaf_index: int) -> None:
            self.pending.pop(submission_leaf_index, None)

        def set_verdict_leaf_index(self, child_leaf_index: int, verdict_leaf_index: int) -> None:
            edge = self.edges[child_leaf_index]
            self.upsert_lineage_edge(
                child_leaf_index=edge.child_leaf_index,
                parent_leaf_index=edge.parent_leaf_index,
                relationship=edge.relationship,
                confidence=edge.confidence,
                rationale=edge.rationale,
                rubric_version=edge.rubric_version,
                verdict_leaf_index=verdict_leaf_index,
            )

        def get_unlogged_verdicts(self, limit: int = 50) -> list[dict[str, Any]]:
            rows = []
            for idx, edge in sorted(self.edges.items()):
                if edge.verdict_leaf_index is None:
                    pv = self.pending.get(idx) or {}
                    rows.append(
                        {
                            "submission_leaf_index": idx,
                            "parent_leaf_index": edge.parent_leaf_index,
                            "relationship": edge.relationship,
                            "confidence": edge.confidence,
                            "rationale": edge.rationale,
                            "rubric_version": edge.rubric_version,
                            "signed_payload": pv.get("signed_payload"),
                        }
                    )
            return rows[:limit]

    db = _FullLiveDB()
    embedder = BGEM3Embedder(mock=True)
    settings = Settings(
        embedding_mock=True,
        judge_mode="live",
        judge_min_similarity=0.99,  # force pre-filter ROOT on leaf 1 too
        backlink_enabled=False,
    )

    m0 = {
        "spec_version": "0.1",
        "event_type": "SUBMISSION",
        "project": {"name": "Genesis"},
        "claims": {"problem_statement": "Genesis software provenance", "functional_claims": ["Log"]},
        "domain_profile": {"profile_type": "general_software"},
    }
    m1 = {
        "spec_version": "0.1",
        "event_type": "SUBMISSION",
        "project": {"name": "Unrelated"},
        "claims": {"problem_statement": "Recipe book organizer", "functional_claims": ["Recipes"]},
        "domain_profile": {"profile_type": "general_software"},
    }

    # Seed Genesis leaf 0 as already judged locally with verdict_leaf_index=None (historical unlogged verdict)
    db.insert_log_entry(0, "SUBMISSION", m0)
    vec0, txt0, dom0 = embedder.embed_manifest(m0)
    db.upsert_embedding(0, vec0, txt0, dom0)
    db.upsert_lineage_edge(
        0, None, "ROOT", 1.0, "No prior-art submissions exist in the ledger before this entry.", "rubric-v0.1", None
    )

    llm_url = "https://api.openai.com/v1/chat/completions"
    submit_url = "https://sal.arflabs.dev/v1/submit"

    with respx.mock(assert_all_called=False) as router:
        llm_route = router.post(llm_url).mock(return_value=httpx.Response(500, text="Should not call LLM"))
        submit_route = router.post(submit_url).mock(
            side_effect=[
                httpx.Response(201, json={"leaf_index": 10}),  # backfill of Genesis #0
                httpx.Response(201, json={"leaf_index": 11}),  # live pre-filter ROOT of leaf #1
            ]
        )

        async with httpx.AsyncClient() as client:
            worker = IndexerWorker(
                settings=settings,
                db=db,  # type: ignore[arg-type]
                tailer=TLogTailer(base_url="https://sal.arflabs.dev", client=client),
                embedder=embedder,
                judge=AIJudge(
                    api_url=llm_url,
                    api_key="k",
                    model="gpt-4o-mini",
                    rubric_path=rubric,
                    mode="live",
                    private_key_b64=priv_b64,
                    log_url="https://sal.arflabs.dev",
                    log_auth_token="tok",
                    min_similarity=0.99,
                    client=client,
                ),
                backlink_verifier=BacklinkVerifier(client=client),
            )

            # 1. Backfill submits unlogged Genesis #0 without calling LLM and stores verdict_leaf_index=10
            await worker.backfill_missing()
            assert llm_route.call_count == 0
            assert submit_route.call_count == 1
            assert db.edges[0].verdict_leaf_index == 10

            # 2. Second backfill does NOT re-submit Genesis #0 (verdict_leaf_index is now set!)
            await worker.backfill_missing()
            assert submit_route.call_count == 1

            # 3. New submission leaf #1 hits pre-filter ROOT and STILL publishes to /v1/submit in live mode
            await worker.process_entry(LogEntry(leaf_index=1, event_type="SUBMISSION", raw_json=m1))
            assert llm_route.call_count == 0
            assert submit_route.call_count == 2
            assert db.edges[1].verdict_leaf_index == 11

            # 4. Tailer later ingests VERDICT leaf 11 idempotently (no duplicate edges, no re-judging)
            verdict_leaf_11 = {
                "spec_version": "0.1",
                "event_type": "VERDICT",
                "submission_leaf_index": 1,
                "classification": "ROOT",
                "parent_leaf_index": None,
                "confidence": 0.95,
                "rubric_version": "rubric-v0.1",
                "embedding_model": "BAAI/bge-m3",
                "judge_model": "bge-m3-prefilter",
                "matched_candidates": [],
                "rationale": "Pre-filter ROOT verdict ingested from log.",
            }
            await worker.process_entry(LogEntry(leaf_index=11, event_type="VERDICT", raw_json=verdict_leaf_11))
            assert db.edges[1].verdict_leaf_index == 11
            assert submit_route.call_count == 2
            assert llm_route.call_count == 0


@pytest.mark.asyncio
async def test_failed_live_post_caches_pending_verdict_and_retries_without_llm(tmp_path: Path) -> None:
    import base64
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON.", encoding="utf-8")

    priv = Ed25519PrivateKey.generate()
    priv_b64 = base64.b64encode(priv.private_bytes_raw()).decode("ascii")

    class _PendingVerdictDB(_OverlayTestDB):
        def __init__(self) -> None:
            super().__init__()
            self.pending: dict[int, dict[str, Any]] = {}

        def upsert_pending_verdict(
            self,
            submission_leaf_index: int,
            signed_payload: dict[str, Any],
            attempts: int = 0,
            last_error: str | None = None,
        ) -> None:
            self.pending[submission_leaf_index] = {
                "submission_leaf_index": submission_leaf_index,
                "signed_payload": signed_payload,
                "attempts": attempts,
                "last_error": last_error,
            }

        def get_pending_verdicts(self, limit: int = 50) -> list[dict[str, Any]]:
            return list(self.pending.values())[:limit]

        def delete_pending_verdict(self, submission_leaf_index: int) -> None:
            self.pending.pop(submission_leaf_index, None)

    db = _PendingVerdictDB()
    embedder = BGEM3Embedder(mock=True)
    settings = Settings(
        embedding_mock=True,
        judge_mode="live",
        judge_min_similarity=0.0,
        backlink_enabled=False,
    )

    m0 = {
        "spec_version": "0.1",
        "event_type": "SUBMISSION",
        "project": {"name": "Base"},
        "claims": {"problem_statement": "Base ledger", "functional_claims": ["Log"]},
        "domain_profile": {"profile_type": "general_software"},
    }
    m1 = {
        "spec_version": "0.1",
        "event_type": "SUBMISSION",
        "project": {"name": "Child"},
        "claims": {"problem_statement": "Base ledger", "functional_claims": ["Log", "UI"]},
        "domain_profile": {"profile_type": "general_software"},
    }
    db.insert_log_entry(0, "SUBMISSION", m0)
    vec0, txt0, dom0 = embedder.embed_manifest(m0)
    db.upsert_embedding(0, vec0, txt0, dom0)
    db.upsert_lineage_edge(0, None, "ROOT", 1.0, "Genesis", "rubric-v0.1", None)

    llm_url = "https://api.openai.com/v1/chat/completions"
    submit_url = "https://sal.arflabs.dev/v1/submit"

    with respx.mock() as router:
        llm_route = router.post(llm_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "classification": "EVOLUTION",
                                        "parent_leaf_index": 0,
                                        "confidence": 0.9,
                                        "rationale": "Extends leaf 0 with UI claims.",
                                    }
                                )
                            }
                        }
                    ]
                },
            )
        )
        # First POST to /v1/submit fails with 500; retry during backfill succeeds with 201
        submit_route = router.post(submit_url).mock(
            side_effect=[
                httpx.Response(500, text="Temporary SAL-log error"),
                httpx.Response(201, json={"leaf_index": 2}),
            ]
        )

        async with httpx.AsyncClient() as client:
            worker = IndexerWorker(
                settings=settings,
                db=db,  # type: ignore[arg-type]
                tailer=TLogTailer(base_url="https://sal.arflabs.dev", client=client),
                embedder=embedder,
                judge=AIJudge(
                    api_url=llm_url,
                    api_key="k",
                    model="gpt-4o-mini",
                    rubric_path=rubric,
                    mode="live",
                    private_key_b64=priv_b64,
                    log_url="https://sal.arflabs.dev",
                    min_similarity=0.0,
                    client=client,
                ),
                backlink_verifier=BacklinkVerifier(client=client),
            )

            # Ingest leaf 1: LLM runs once, POST fails, verdict preserved locally + queued in pending_verdicts
            await worker.process_entry(LogEntry(leaf_index=1, event_type="SUBMISSION", raw_json=m1))
            assert llm_route.call_count == 1
            assert submit_route.call_count == 1
            assert 1 in db.edges
            assert 1 in db.pending

            # Backfill flushes pending verdict to /v1/submit WITHOUT calling the LLM again
            await worker.backfill_missing()
            assert llm_route.call_count == 1
            assert submit_route.call_count == 2
            assert 1 not in db.pending
