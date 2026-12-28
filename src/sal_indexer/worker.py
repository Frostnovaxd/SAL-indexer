"""Background worker orchestrating tailer -> embedder -> judge -> backlink."""

from __future__ import annotations

import asyncio
import logging
import signal
import time
from typing import Any
from urllib.parse import urlparse

from sal_indexer.alerts import ResendAlerter
from sal_indexer.backlink import BacklinkVerifier
from sal_indexer.config import Settings, get_settings
from sal_indexer.db import Database
from sal_indexer.embedder import BGEM3Embedder
from sal_indexer.graph import LineageGraph
from sal_indexer.judge import AIJudge, JudgeVerdict, load_ed25519_private_key
from sal_indexer.metadata import (
    extract_allowed_project_updates,
    extract_signer_public_key,
    merge_manifest_overlay,
)
from sal_indexer.tailer import (
    CheckpointMismatchError,
    LogEntry,
    TLogTailer,
    validate_checkpoint_continuity,
)

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_judge_startup_config(settings: Settings) -> None:
    """Validate judge mode configuration at startup (fail fast in live mode; warn in non-local dry-run)."""
    if not settings.judge_enabled:
        return

    if settings.judge_mode == "dry-run":
        host = (urlparse(settings.log_url).hostname or "").lower()
        if host and host not in _LOCAL_HOSTS:
            logger.warning(
                "SAL_JUDGE_MODE=dry-run is active while SAL_LOG_URL=%s is non-local; "
                "verdicts will be stored locally only and NOT published to SAL-log.",
                settings.log_url,
            )
        return

    # live mode: fail fast on missing/invalid Ed25519 signing key or missing auth token
    load_ed25519_private_key(settings.judge_private_key_b64)
    if not settings.log_auth_token.strip():
        raise ValueError(
            "SAL_LOG_AUTH_TOKEN must be configured when SAL_JUDGE_MODE=live."
        )


class IndexerWorker:
    """Polls SAL-log, indexes submissions, runs the AI judge, and verifies backlinks."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        tailer: TLogTailer,
        embedder: BGEM3Embedder,
        judge: AIJudge,
        backlink_verifier: BacklinkVerifier,
        alerter: ResendAlerter | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.tailer = tailer
        self.embedder = embedder
        self.judge = judge
        self.backlink_verifier = backlink_verifier
        self.alerter = alerter or ResendAlerter()
        self.graph = LineageGraph(db)

    async def process_entry(self, entry: LogEntry) -> None:
        """Persist and process a single SAL log entry according to its event_type."""
        inserted = self.db.insert_log_entry(
            leaf_index=entry.leaf_index,
            event_type=entry.event_type,
            raw_json=entry.raw_json,
        )
        if not inserted:
            logger.debug("Leaf %d already ingested; skipping.", entry.leaf_index)
            return

        if entry.event_type == "SUBMISSION":
            await self._handle_submission(entry)
        elif entry.event_type == "VERDICT":
            applied = self.graph.apply_verdict(entry.raw_json, verdict_leaf_index=entry.leaf_index)
            logger.info("Ingested VERDICT leaf %d (applied=%s).", entry.leaf_index, applied)
        elif entry.event_type == "DISPUTE":
            logger.info("Ingested DISPUTE leaf %d.", entry.leaf_index)
        elif entry.event_type == "DISPUTE_RESOLUTION":
            updated = self.graph.apply_dispute_resolution(
                entry.raw_json,
                resolution_leaf_index=entry.leaf_index,
            )
            logger.info(
                "Ingested DISPUTE_RESOLUTION leaf %d (reparented=%s).",
                entry.leaf_index,
                updated is not None,
            )
        elif entry.event_type == "METADATA_UPDATE":
            await self._handle_metadata_update(entry)
        else:
            logger.warning("Ingested unknown event_type %r at leaf %d.", entry.event_type, entry.leaf_index)

    async def _handle_metadata_update(self, entry: LogEntry) -> bool:
        """Validate signer ownership, apply append-only overlay, and re-verify URLs."""
        payload = entry.raw_json
        target_leaf = payload.get("target_leaf_index")
        if target_leaf is None:
            logger.warning("METADATA_UPDATE leaf %d missing target_leaf_index; ignoring.", entry.leaf_index)
            return False
        target_leaf_index = int(target_leaf)

        original = self.db.get_log_entry(target_leaf_index)
        if original is None or original.get("event_type") != "SUBMISSION":
            logger.warning(
                "METADATA_UPDATE leaf %d targets non-existent or non-SUBMISSION leaf %d; ignoring.",
                entry.leaf_index,
                target_leaf_index,
            )
            return False

        update_pubkey = extract_signer_public_key(payload)
        original_pubkey = extract_signer_public_key(original.get("raw_json") or {})
        if not update_pubkey or not original_pubkey or update_pubkey != original_pubkey:
            logger.warning(
                "METADATA_UPDATE leaf %d signer mismatch for target leaf %d; ignoring.",
                entry.leaf_index,
                target_leaf_index,
            )
            return False

        updated_project = extract_allowed_project_updates(payload.get("updated_project"))
        raw_proofs = payload.get("updated_identity_proofs")
        updated_proofs = raw_proofs if isinstance(raw_proofs, list) and raw_proofs else None
        if not updated_project and updated_proofs is None:
            logger.warning(
                "METADATA_UPDATE leaf %d contains no allowed updates for leaf %d; ignoring.",
                entry.leaf_index,
                target_leaf_index,
            )
            return False

        self.db.upsert_metadata_overlay(
            target_leaf_index=target_leaf_index,
            latest_update_leaf_index=entry.leaf_index,
            updated_project=updated_project,
            updated_identity_proofs=updated_proofs,
        )
        logger.info(
            "Applied METADATA_UPDATE leaf %d onto SUBMISSION leaf %d.",
            entry.leaf_index,
            target_leaf_index,
        )

        # Re-verify URLs using effective overlaid manifest
        if self.settings.backlink_enabled:
            overlay = self.db.get_metadata_overlay(target_leaf_index)
            effective_manifest = merge_manifest_overlay(
                original.get("raw_json") or {},
                updated_project=(overlay or {}).get("updated_project") or updated_project,
                updated_identity_proofs=(overlay or {}).get("updated_identity_proofs") or updated_proofs,
            )
            await self._verify_backlinks_for_leaf(target_leaf_index, effective_manifest)
        return True

    async def _judge_submission(
        self,
        leaf_index: int,
        manifest: dict[str, Any],
        embedding: list[float],
    ) -> None:
        prior_art = self.db.search_similar_prior(
            query_embedding=embedding,
            current_leaf_index=leaf_index,
            limit=self.settings.judge_top_k,
        )
        candidate_count = len(prior_art)
        top_candidate_leaf_index = prior_art[0]["leaf_index"] if prior_art else None
        top_similarity = float(prior_art[0].get("similarity", 0.0)) if prior_art else 0.0
        will_skip = candidate_count == 0 or top_similarity < self.settings.judge_min_similarity
        logger.info(
            "Judge pre-filter leaf=%d candidate_count=%d top_candidate_leaf_index=%s "
            "top_similarity=%.4f threshold=%.2f decision=%s",
            leaf_index,
            candidate_count,
            top_candidate_leaf_index,
            top_similarity,
            self.settings.judge_min_similarity,
            "skip_llm_root" if will_skip else "invoke_llm",
        )
        verdict = await self.judge.evaluate(
            candidate_leaf_index=leaf_index,
            candidate_manifest=manifest,
            prior_art=prior_art,
        )
        # Persist verdict locally immediately so a failed SAL-log POST never loses work or re-triggers the LLM
        self.db.upsert_lineage_edge(
            child_leaf_index=verdict.target_leaf_index,
            parent_leaf_index=verdict.parent_leaf_index,
            relationship=verdict.relationship,
            confidence=verdict.confidence,
            rationale=verdict.rationale,
            rubric_version=verdict.rubric_version,
            verdict_leaf_index=None,
        )

        if self.settings.judge_mode == "live":
            await self._publish_live_verdict(verdict)
        else:
            logger.info(
                "Stored %s VERDICT for leaf %d -> %s (parent=%s, model=%s).",
                "prefilter" if verdict.model == "bge-m3-prefilter" else "dry-run",
                leaf_index,
                verdict.relationship,
                verdict.parent_leaf_index,
                verdict.model,
            )

    async def _publish_live_verdict(
        self,
        verdict: JudgeVerdict | None = None,
        *,
        submission_leaf_index: int | None = None,
        cached_envelope: dict[str, Any] | None = None,
    ) -> int | None:
        """Sign (if needed), cache in pending_verdicts, POST to SAL-log, and record returned leaf_index."""
        if cached_envelope is not None:
            envelope = cached_envelope
            leaf_idx = (
                submission_leaf_index
                if submission_leaf_index is not None
                else int((cached_envelope.get("event") or {}).get("submission_leaf_index", -1))
            )
        elif verdict is not None:
            envelope = self.judge.build_signed_submit_envelope(verdict)
            leaf_idx = verdict.target_leaf_index
        else:
            raise ValueError("Either verdict or cached_envelope must be provided.")

        if hasattr(self.db, "upsert_pending_verdict"):
            self.db.upsert_pending_verdict(
                submission_leaf_index=leaf_idx,
                signed_payload=envelope,
                attempts=0,
                last_error=None,
            )

        try:
            resp = await self.judge.submit_signed_event(envelope)
            returned_leaf = resp.get("leaf_index") if isinstance(resp, dict) else None
            if returned_leaf is not None and hasattr(self.db, "set_verdict_leaf_index"):
                self.db.set_verdict_leaf_index(leaf_idx, int(returned_leaf))
            if hasattr(self.db, "delete_pending_verdict"):
                self.db.delete_pending_verdict(leaf_idx)
            logger.info(
                "Submitted signed live VERDICT for leaf %d -> log leaf %s.",
                leaf_idx,
                returned_leaf,
            )
            return int(returned_leaf) if returned_leaf is not None else None
        except Exception as exc:
            if hasattr(self.db, "upsert_pending_verdict"):
                self.db.upsert_pending_verdict(
                    submission_leaf_index=leaf_idx,
                    signed_payload=envelope,
                    attempts=1,
                    last_error=str(exc)[:500],
                )
            logger.error(
                "Failed to POST live VERDICT for leaf %d; cached in pending_verdicts for retry without re-invoking LLM: %s",
                leaf_idx,
                exc,
            )
            return None

    async def _verify_backlinks_for_leaf(self, leaf_index: int, manifest: dict[str, Any]) -> None:
        results = await self.backlink_verifier.verify_manifest(leaf_index, manifest)
        for res in results:
            self.db.upsert_verified_url(
                leaf_index=res.leaf_index,
                url=res.url,
                is_verified=res.is_verified,
                verification_method=res.verification_method,
            )

    async def backfill_missing(self, limit: int = 50) -> dict[str, int]:
        """Self-heal any SUBMISSION leaves missing verified_urls or lineage_edges."""
        backfilled_urls = 0
        backfilled_verdicts = 0

        if self.settings.backlink_enabled:
            missing_url_rows = self.db.get_submissions_missing_verified_urls(limit=limit)
            for row in missing_url_rows:
                leaf_idx = int(row["leaf_index"])
                effective = merge_manifest_overlay(
                    row.get("raw_json") or {},
                    updated_project=row.get("updated_project"),
                    updated_identity_proofs=row.get("updated_identity_proofs"),
                )
                try:
                    await self._verify_backlinks_for_leaf(leaf_idx, effective)
                    backfilled_urls += 1
                except Exception:
                    logger.exception("Backfill backlink verification failed for leaf %d.", leaf_idx)

        if self.settings.judge_enabled and self.settings.judge_mode == "live":
            # Backfill already-judged submissions whose verdict has not yet been logged (verdict_leaf_index IS NULL)
            unlogged_rows: list[dict[str, Any]] = []
            if hasattr(self.db, "get_unlogged_verdicts"):
                unlogged_rows = self.db.get_unlogged_verdicts(limit=limit)
            elif hasattr(self.db, "get_pending_verdicts"):
                unlogged_rows = self.db.get_pending_verdicts(limit=limit)

            for row in unlogged_rows:
                sub_leaf = int(row["submission_leaf_index"])
                cached_payload = row.get("signed_payload")
                if cached_payload:
                    await self._publish_live_verdict(
                        submission_leaf_index=sub_leaf,
                        cached_envelope=cached_payload,
                    )
                else:
                    reconstructed = JudgeVerdict(
                        target_leaf_index=sub_leaf,
                        parent_leaf_index=row.get("parent_leaf_index"),
                        relationship=row.get("relationship", "ROOT"),
                        confidence=float(row.get("confidence") if row.get("confidence") is not None else 1.0),
                        rationale=row.get("rationale") or "Historical verdict backfilled to SAL-log.",
                        rubric_version=row.get("rubric_version") or self.settings.judge_rubric_version,
                        judge_id=self.settings.judge_id,
                        model="bge-m3-prefilter" if row.get("parent_leaf_index") is None else self.settings.judge_model,
                        embedding_model=self.settings.embedding_model,
                        matched_candidates=(),
                    )
                    await self._publish_live_verdict(reconstructed)

        if self.settings.judge_enabled:
            missing_verdict_rows = self.db.get_submissions_missing_verdicts(limit=limit)
            for row in missing_verdict_rows:
                leaf_idx = int(row["leaf_index"])
                manifest = row.get("raw_json") or {}
                try:
                    emb_text = row.get("embedding_text")
                    if isinstance(emb_text, str) and emb_text.startswith("[") and emb_text.endswith("]"):
                        embedding = [float(x) for x in emb_text[1:-1].split(",") if x.strip()]
                    else:
                        embedding, indexed_text, domain_profile = await asyncio.to_thread(
                            self.embedder.embed_manifest,
                            manifest,
                        )
                        self.db.upsert_embedding(
                            leaf_index=leaf_idx,
                            embedding=embedding,
                            indexed_text=indexed_text,
                            domain_profile=domain_profile,
                        )
                    await self._judge_submission(leaf_idx, manifest, embedding)
                    backfilled_verdicts += 1
                except Exception:
                    logger.exception("Backfill judging failed for leaf %d.", leaf_idx)

        if backfilled_urls or backfilled_verdicts:
            logger.info(
                "Backfill completed (verified_urls=%d, verdicts=%d).",
                backfilled_urls,
                backfilled_verdicts,
            )
        return {"verified_urls": backfilled_urls, "verdicts": backfilled_verdicts}

    async def _handle_submission(self, entry: LogEntry) -> None:
        # 1. Embed descriptive claims with BGE-M3
        embedding: list[float] | None = None
        try:
            embedding, indexed_text, domain_profile = await asyncio.to_thread(
                self.embedder.embed_manifest,
                entry.raw_json,
            )
            self.db.upsert_embedding(
                leaf_index=entry.leaf_index,
                embedding=embedding,
                indexed_text=indexed_text,
                domain_profile=domain_profile,
            )
        except Exception:
            logger.exception("Failed to embed SUBMISSION leaf %d.", entry.leaf_index)

        # 2. Run async AI Judge against top-K prior entries (leaf_index < current)
        if self.settings.judge_enabled and embedding is not None:
            try:
                await self._judge_submission(entry.leaf_index, entry.raw_json, embedding)
            except Exception:
                logger.exception("AI Judge failed for SUBMISSION leaf %d.", entry.leaf_index)

        # 3. Verify canonical URLs / backlinks
        if self.settings.backlink_enabled:
            try:
                await self._verify_backlinks_for_leaf(entry.leaf_index, entry.raw_json)
            except Exception:
                logger.exception("Backlink verification failed for leaf %d.", entry.leaf_index)

    async def sync_once(self) -> int:
        """Poll SAL-log once and process all newly available entries. Returns count processed."""
        state = self.db.get_sync_state()
        last_indexed_leaf = int(state["last_indexed_leaf"])
        previous_origin = state.get("last_checkpoint_origin")

        checkpoint = await self.tailer.fetch_checkpoint()
        validate_checkpoint_continuity(
            checkpoint,
            last_indexed_leaf=last_indexed_leaf,
            expected_origin=self.settings.log_origin,
            previous_origin=previous_origin,
        )

        _, entries = await self.tailer.fetch_new_entries(last_indexed_leaf, checkpoint=checkpoint)
        if not entries:
            if (
                checkpoint.tree_size != int(state["last_checkpoint_size"])
                or checkpoint.origin != previous_origin
            ):
                self.db.update_sync_state(
                    last_indexed_leaf=last_indexed_leaf,
                    last_checkpoint_size=checkpoint.tree_size,
                    last_checkpoint_root=checkpoint.root_hash,
                    last_checkpoint_origin=checkpoint.origin,
                )
            return 0

        processed = 0
        for entry in entries:
            await self.process_entry(entry)
            last_indexed_leaf = entry.leaf_index
            self.db.update_sync_state(
                last_indexed_leaf=last_indexed_leaf,
                last_checkpoint_size=checkpoint.tree_size,
                last_checkpoint_root=checkpoint.root_hash,
                last_checkpoint_origin=checkpoint.origin,
            )
            processed += 1

        logger.info(
            "Synced %d new entries (last_indexed_leaf=%d, tree_size=%d, origin=%s).",
            processed,
            last_indexed_leaf,
            checkpoint.tree_size,
            checkpoint.origin,
        )
        return processed

    async def run_forever(self, stop_event: asyncio.Event | None = None) -> None:
        """Continuously poll SAL-log with exponential backoff on transient errors."""
        event = stop_event or asyncio.Event()
        logger.info(
            "Starting SAL-indexer worker (log_url=%s, judge_mode=%s, interval=%.1fs, alerts=%s).",
            self.settings.log_url,
            self.settings.judge_mode,
            self.settings.poll_interval_seconds,
            "enabled" if self.alerter.enabled else "disabled",
        )
        consecutive_failures = 0
        base_interval = self.settings.poll_interval_seconds
        max_backoff = self.settings.worker_max_backoff_seconds
        last_backfill_at = 0.0

        while not event.is_set():
            delay = base_interval
            try:
                await self.sync_once()
                now = time.monotonic()
                if (now - last_backfill_at) >= self.settings.worker_backfill_interval_seconds or last_backfill_at == 0.0:
                    await self.backfill_missing()
                    last_backfill_at = now
                if consecutive_failures > 0:
                    logger.info(
                        "Worker sync recovered after %d consecutive failure(s).",
                        consecutive_failures,
                    )
                consecutive_failures = 0
            except CheckpointMismatchError as exc:
                consecutive_failures += 1
                delay = min(base_interval * (2 ** min(consecutive_failures - 1, 6)), max_backoff)
                logger.error("%s (retrying in %.1fs)", exc, delay)
                if consecutive_failures >= self.settings.worker_alert_failure_threshold:
                    await self.alerter.notify(
                        error_class="worker_sync:CheckpointMismatchError",
                        subject="[SAL-indexer] Upstream SAL-log origin or tree reset detected",
                        body=f"{exc}\nLog URL: {self.settings.log_url}\nNext retry in {delay:.1f}s.",
                    )
            except Exception as exc:
                consecutive_failures += 1
                error_class = type(exc).__name__
                delay = min(base_interval * (2 ** min(consecutive_failures - 1, 6)), max_backoff)
                logger.exception(
                    "Error during sync_once pass (%d consecutive failure(s)); backing off %.1fs.",
                    consecutive_failures,
                    delay,
                )
                if consecutive_failures >= self.settings.worker_alert_failure_threshold:
                    await self.alerter.notify(
                        error_class=f"worker_sync:{error_class}",
                        subject=f"[SAL-indexer] Worker sync failing ({error_class})",
                        body=(
                            f"SAL-indexer worker failed {consecutive_failures} consecutive time(s).\n"
                            f"Log URL: {self.settings.log_url}\n"
                            f"Error ({error_class}): {exc}\n"
                            f"Next retry in {delay:.1f}s."
                        ),
                    )
            try:
                await asyncio.wait_for(event.wait(), timeout=delay)
            except asyncio.TimeoutError:
                continue


def build_worker(settings: Settings | None = None) -> tuple[Database, IndexerWorker]:
    """Construct a wired Database and IndexerWorker from Settings."""
    cfg = settings or get_settings()
    db = Database(dsn=cfg.database_url, sql_dir=cfg.sql_dir)
    tailer = TLogTailer(base_url=cfg.log_url)
    embedder = BGEM3Embedder(
        model_name=cfg.embedding_model,
        device=cfg.embedding_device,
        mock=cfg.embedding_mock,
    )
    judge = AIJudge(
        api_url=cfg.judge_api_url,
        api_key=cfg.judge_api_key,
        model=cfg.judge_model,
        fallback_models=cfg.judge_fallback_models,
        rubric_path=cfg.judge_rubric_path,
        rubric_version=cfg.judge_rubric_version,
        embedding_model=cfg.embedding_model,
        mode=cfg.judge_mode,
        judge_id=cfg.judge_id,
        private_key_b64=cfg.judge_private_key_b64,
        log_url=cfg.log_url,
        log_submit_path=cfg.log_submit_path,
        log_auth_token=cfg.log_auth_token,
        timeout=cfg.judge_timeout_seconds,
        reasoning_effort=cfg.judge_reasoning_effort,
        min_similarity=cfg.judge_min_similarity,
        max_retries=cfg.judge_max_retries,
    )
    backlink_verifier = BacklinkVerifier(
        public_entry_base_url=cfg.public_entry_base_url,
        timeout=cfg.backlink_timeout_seconds,
        max_response_bytes=cfg.backlink_max_response_bytes,
        skip_well_known_hosts=cfg.backlink_skip_well_known_hosts,
    )
    alerter = ResendAlerter(
        api_key=cfg.resend_api_key,
        alert_from=cfg.alert_from,
        alert_to=cfg.alert_to,
        cooldown_seconds=cfg.alert_cooldown_seconds,
    )
    worker = IndexerWorker(
        settings=cfg,
        db=db,
        tailer=tailer,
        embedder=embedder,
        judge=judge,
        backlink_verifier=backlink_verifier,
        alerter=alerter,
    )
    return db, worker


async def _run_cli() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    validate_judge_startup_config(settings)
    db, worker = build_worker(settings)
    db.open()
    db.init_schema()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        await worker.run_forever(stop_event=stop_event)
    finally:
        db.close()


def main() -> None:
    asyncio.run(_run_cli())


if __name__ == "__main__":
    main()
