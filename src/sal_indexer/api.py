"""FastAPI Read API for SAL-indexer."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Query

from sal_indexer import __version__
from sal_indexer.config import Settings, get_settings
from sal_indexer.db import Database
from sal_indexer.embedder import BGEM3Embedder
from sal_indexer.graph import LineageGraph, resolve_node_type
from sal_indexer.metadata import merge_manifest_overlay, resolve_domain_profile

logger = logging.getLogger(__name__)


def _serialize_verified_urls(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for row in rows:
        checked = row.get("last_checked_at")
        serialized.append(
            {
                "url": row["url"],
                "is_verified": bool(row["is_verified"]),
                "verification_method": row.get("verification_method"),
                "last_checked_at": checked.isoformat() if hasattr(checked, "isoformat") else checked,
            }
        )
    return serialized


def create_app(
    settings: Settings | None = None,
    db: Any | None = None,
    embedder: BGEM3Embedder | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    owns_db = db is None
    database = db or Database(dsn=cfg.database_url, sql_dir=cfg.sql_dir)
    emb = embedder or BGEM3Embedder(
        model_name=cfg.embedding_model,
        device=cfg.embedding_device,
        mock=cfg.embedding_mock,
    )
    graph = LineageGraph(database)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if owns_db:
            database.open()
            database.init_schema()
        if not emb.mock:
            await asyncio.to_thread(emb.preload)
        try:
            yield
        finally:
            if owns_db:
                database.close()

    app = FastAPI(
        title="SAL-indexer Read API",
        version=__version__,
        description=(
            "Semantic search, entry lookup, backlink verification status, and dynamic "
            "Root -> Branch -> Leaf lineage graph queries for SAL (Software Authenticity Ledger)."
        ),
        lifespan=lifespan,
        max_body_size=cfg.api_max_body_size,
    )

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        try:
            state = database.check_health()
            return {
                "status": "ok",
                "db_connected": True,
                "last_indexed_leaf": int(state.get("last_indexed_leaf", -1)),
                "last_checkpoint_size": int(state.get("last_checkpoint_size", 0)),
                "embedding_model": emb.model_name,
            }
        except Exception as exc:
            logger.exception("Health check failed.")
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "degraded",
                    "db_connected": False,
                    "error": str(exc),
                    "embedding_model": emb.model_name,
                },
            ) from exc

    @app.get("/v1/search")
    def search_entries(
        q: str = Query(..., min_length=1, max_length=1000, description="Natural-language search query"),
        domain: str | None = Query(default=None, description="Optional domain_profile filter"),
        limit: int = Query(default=10, ge=1, le=50, description="Maximum results to return"),
    ) -> dict[str, Any]:
        query_vec = emb.embed_text(q)
        rows = database.search_semantic(query_embedding=query_vec, domain=domain, limit=limit)
        leaf_ids = [int(r["leaf_index"]) for r in rows]
        urls_by_leaf = database.get_verified_urls_for_leaves(leaf_ids)

        results: list[dict[str, Any]] = []
        for row in rows:
            leaf_idx = int(row["leaf_index"])
            parent_idx = row.get("parent_leaf_index")
            children_count = int(row.get("children_count", 0))
            raw_json = row.get("raw_json") or {}
            effective = (
                merge_manifest_overlay(
                    raw_json,
                    updated_project=row.get("updated_project"),
                    updated_identity_proofs=row.get("updated_identity_proofs"),
                )
                if isinstance(raw_json, dict)
                else {}
            )
            results.append(
                {
                    "leaf_index": leaf_idx,
                    "similarity": round(float(row["similarity"]), 6),
                    "node_type": resolve_node_type(parent_idx, children_count),
                    "relationship": row.get("relationship"),
                    "parent_leaf_index": parent_idx,
                    "children_count": children_count,
                    "domain_profile": resolve_domain_profile(raw_json, row.get("domain_profile")),
                    "project": effective.get("project") if isinstance(effective, dict) else None,
                    "claims": effective.get("claims") if isinstance(effective, dict) else None,
                    "metadata_update_leaf_index": row.get("metadata_update_leaf_index"),
                    "verified_urls": _serialize_verified_urls(urls_by_leaf.get(leaf_idx, [])),
                }
            )

        return {
            "query": q,
            "domain": domain,
            "limit": limit,
            "embedding_model": emb.model_name,
            "results": results,
        }

    @app.get("/v1/entry/{leaf_index}")
    def get_entry(leaf_index: int) -> dict[str, Any]:
        row = database.get_entry_detail(leaf_index)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Entry {leaf_index} not found")

        parent_idx = row.get("parent_leaf_index")
        children_count = int(row.get("children_count", 0))
        verified_urls = database.get_verified_urls_for_leaf(leaf_index)
        ingested_at = row.get("ingested_at")

        verdict = None
        if row.get("relationship") is not None:
            verdict = {
                "relationship": row["relationship"],
                "parent_leaf_index": parent_idx,
                "confidence": row.get("confidence"),
                "rationale": row.get("rationale"),
                "rubric_version": row.get("rubric_version"),
                "verdict_leaf_index": row.get("verdict_leaf_index"),
            }

        raw_manifest = row["raw_json"]
        effective_manifest = (
            merge_manifest_overlay(
                raw_manifest,
                updated_project=row.get("updated_project"),
                updated_identity_proofs=row.get("updated_identity_proofs"),
            )
            if isinstance(raw_manifest, dict)
            else raw_manifest
        )

        return {
            "leaf_index": int(row["leaf_index"]),
            "event_type": row["event_type"],
            "ingested_at": ingested_at.isoformat() if hasattr(ingested_at, "isoformat") else ingested_at,
            "manifest": effective_manifest,
            "domain_profile": resolve_domain_profile(raw_manifest, row.get("domain_profile")),
            "metadata_update_leaf_index": row.get("metadata_update_leaf_index"),
            "verdict": verdict,
            "node_type": resolve_node_type(parent_idx, children_count),
            "parent_leaf_index": parent_idx,
            "children_count": children_count,
            "verified_urls": _serialize_verified_urls(verified_urls),
        }

    @app.get("/v1/lineage/{leaf_index}")
    def get_lineage(leaf_index: int) -> dict[str, Any]:
        lineage = graph.build_lineage_response(leaf_index)
        if lineage is None:
            raise HTTPException(status_code=404, detail=f"Lineage for entry {leaf_index} not found")
        return lineage

    return app


def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    app = create_app(settings=settings)
    uvicorn.run(app, host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    main()
