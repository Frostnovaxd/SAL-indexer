"""Background worker orchestrating tailer -> embedder -> judge -> backlink."""

from __future__ import annotations

import asyncio
import logging
import signal
from typing import Any

from sal_indexer.alerts import ResendAlerter
from sal_indexer.backlink import BacklinkVerifier
from sal_indexer.config import Settings, get_settings
from sal_indexer.db import Database
from sal_indexer.embedder import BGEM3Embedder
from sal_indexer.graph import LineageGraph
from sal_indexer.judge import AIJudge
from sal_indexer.tailer import LogEntry, TLogTailer

logger = logging.getLogger(__name__)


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
        else:
            logger.warning("Ingested unknown event_type %r at leaf %d.", entry.event_type, entry.leaf_index)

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
                prior_art = self.db.search_similar_prior(
                    query_embedding=embedding,
                    current_leaf_index=entry.leaf_index,
                    limit=self.settings.judge_top_k,
                )
                verdict = await self.judge.evaluate(
                    candidate_leaf_index=entry.leaf_index,
                    candidate_manifest=entry.raw_json,
                    prior_art=prior_art,
                )
                if self.settings.judge_mode == "live":
                    await self.judge.submit_live_verdict(verdict)
                    logger.info(
                        "Submitted signed live VERDICT for leaf %d -> %s (parent=%s).",
                        entry.leaf_index,
                        verdict.relationship,
                        verdict.parent_leaf_index,
                    )
                else:
                    self.db.upsert_lineage_edge(
                        child_leaf_index=verdict.target_leaf_index,
                        parent_leaf_index=verdict.parent_leaf_index,
                        relationship=verdict.relationship,
                        confidence=verdict.confidence,
                        rationale=verdict.rationale,
                        rubric_version=verdict.rubric_version,
                        verdict_leaf_index=None,
                    )
                    logger.info(
                        "Stored dry-run VERDICT for leaf %d -> %s (parent=%s).",
                        entry.leaf_index,
                        verdict.relationship,
                        verdict.parent_leaf_index,
                    )
            except Exception:
                logger.exception("AI Judge failed for SUBMISSION leaf %d.", entry.leaf_index)

        # 3. Verify canonical URLs / backlinks
        if self.settings.backlink_enabled:
            try:
                results = await self.backlink_verifier.verify_manifest(
                    entry.leaf_index,
                    entry.raw_json,
                )
                for res in results:
                    self.db.upsert_verified_url(
                        leaf_index=res.leaf_index,
                        url=res.url,
                        is_verified=res.is_verified,
                        verification_method=res.verification_method,
                    )
            except Exception:
                logger.exception("Backlink verification failed for leaf %d.", entry.leaf_index)

    async def sync_once(self) -> int:
        """Poll SAL-log once and process all newly available entries. Returns count processed."""
        state = self.db.get_sync_state()
        last_indexed_leaf = int(state["last_indexed_leaf"])

        checkpoint, entries = await self.tailer.fetch_new_entries(last_indexed_leaf)
        if not entries:
            if checkpoint.tree_size != int(state["last_checkpoint_size"]):
                self.db.update_sync_state(
                    last_indexed_leaf=last_indexed_leaf,
                    last_checkpoint_size=checkpoint.tree_size,
                    last_checkpoint_root=checkpoint.root_hash,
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
            )
            processed += 1

        logger.info(
            "Synced %d new entries (last_indexed_leaf=%d, tree_size=%d).",
            processed,
            last_indexed_leaf,
            checkpoint.tree_size,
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

        while not event.is_set():
            delay = base_interval
            try:
                await self.sync_once()
                if consecutive_failures > 0:
                    logger.info(
                        "Worker sync recovered after %d consecutive failure(s).",
                        consecutive_failures,
                    )
                consecutive_failures = 0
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
        rubric_path=cfg.judge_rubric_path,
        rubric_version=cfg.judge_rubric_version,
        embedding_model=cfg.embedding_model,
        mode=cfg.judge_mode,
        judge_id=cfg.judge_id,
        private_key_b64=cfg.judge_private_key_b64,
        log_url=cfg.log_url,
        timeout=cfg.judge_timeout_seconds,
    )
    backlink_verifier = BacklinkVerifier(
        public_entry_base_url=cfg.public_entry_base_url,
        timeout=cfg.backlink_timeout_seconds,
        max_response_bytes=cfg.backlink_max_response_bytes,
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
