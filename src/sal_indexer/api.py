"""FastAPI Read API for SAL-indexer."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware

from sal_indexer import __version__
from sal_indexer.badge import render_flat_badge_svg, resolve_badge_spec
from sal_indexer.config import Settings, get_settings
from sal_indexer.db import Database
from sal_indexer.embedder import BGEM3Embedder
from sal_indexer.graph import LineageGraph, resolve_node_type
from sal_indexer.metadata import merge_manifest_overlay, resolve_domain_profile
from sal_indexer.tailer import parse_checkpoint

logger = logging.getLogger(__name__)

_BADGE_CSP = (
    "default-src 'none'; script-src 'none'; object-src 'none'; "
    "base-uri 'none'; form-action 'none'"
)
_TREE_SIZE_CACHE_TTL_SECONDS = 30.0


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


def _parse_cors_origins(raw: str) -> list[str]:
    return [origin.strip() for origin in (raw or "").split(",") if origin.strip()]


def _format_entry_summary(
    row: dict[str, Any],
    verified_urls: list[dict[str, Any]],
    *,
    include_similarity: bool = False,
) -> dict[str, Any]:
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
    item: dict[str, Any] = {
        "leaf_index": leaf_idx,
        "node_type": resolve_node_type(parent_idx, children_count),
        "relationship": row.get("relationship"),
        "parent_leaf_index": parent_idx,
        "children_count": children_count,
        "domain_profile": resolve_domain_profile(raw_json, row.get("domain_profile")),
        "project": effective.get("project") if isinstance(effective, dict) else None,
        "claims": effective.get("claims") if isinstance(effective, dict) else None,
        "metadata_update_leaf_index": row.get("metadata_update_leaf_index"),
        "verified_urls": _serialize_verified_urls(verified_urls),
    }
    if include_similarity:
        item["similarity"] = round(float(row["similarity"]), 6)
    return item


def _format_lineage_node(row: dict[str, Any]) -> dict[str, Any]:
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
    project = effective.get("project") if isinstance(effective, dict) else None
    project_name = project.get("name") if isinstance(project, dict) else None
    return {
        "leaf_index": int(row["leaf_index"]),
        "parent_leaf_index": parent_idx,
        "node_type": resolve_node_type(parent_idx, children_count),
        "relationship": row.get("relationship"),
        "confidence": row.get("confidence"),
        "rationale": row.get("rationale"),
        "rubric_version": row.get("rubric_version"),
        "verdict_leaf_index": row.get("verdict_leaf_index"),
        "children_count": children_count,
        "project_name": project_name,
        "project": project,
        "domain_profile": resolve_domain_profile(raw_json, row.get("domain_profile")),
        "metadata_update_leaf_index": row.get("metadata_update_leaf_index"),
    }


def create_app(
    settings: Settings | None = None,
    db: Any | None = None,
    embedder: BGEM3Embedder | None = None,
    http_client: httpx.AsyncClient | None = None,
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
    tree_size_cache: dict[str, Any] = {"value": None, "expires_at": 0.0}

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
            "Semantic search, paginated browse, stats, SVG badges, entry lookup, and dynamic "
            "Root -> Branch -> Leaf lineage graph queries for SAL (Software Authenticity Ledger)."
        ),
        lifespan=lifespan,
        max_body_size=cfg.api_max_body_size,
    )

    cors_origins = _parse_cors_origins(cfg.cors_origins)
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "OPTIONS"],
            allow_headers=["Accept", "Content-Type", "Origin", "User-Agent"],
        )

    async def _get_cached_log_tree_size(fallback_size: int) -> int:
        now = time.monotonic()
        if tree_size_cache["value"] is not None and now < tree_size_cache["expires_at"]:
            return int(tree_size_cache["value"])

        checkpoint_url = f"{cfg.log_url.rstrip('/')}/checkpoint"
        try:
            if http_client is not None:
                resp = await http_client.get(checkpoint_url, timeout=httpx.Timeout(3.0))
            else:
                async with httpx.AsyncClient(timeout=httpx.Timeout(3.0)) as client:
                    resp = await client.get(checkpoint_url)
            if 200 <= resp.status_code < 300:
                cp = parse_checkpoint(resp.text)
                tree_size_cache["value"] = cp.tree_size
                tree_size_cache["expires_at"] = now + _TREE_SIZE_CACHE_TTL_SECONDS
                return cp.tree_size
        except Exception:
            logger.debug("Failed to refresh live log_tree_size from %s; using cached sync_state.", checkpoint_url)

        tree_size_cache["value"] = fallback_size
        tree_size_cache["expires_at"] = now + _TREE_SIZE_CACHE_TTL_SECONDS
        return fallback_size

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

    @app.get("/v1/stats")
    async def get_stats() -> dict[str, Any]:
        state = database.check_health()
        counts = database.get_index_stats()
        last_indexed_leaf = int(state.get("last_indexed_leaf", -1))
        fallback_tree_size = int(state.get("last_checkpoint_size", 0))
        log_tree_size = await _get_cached_log_tree_size(fallback_tree_size)
        return {
            "total_submissions": int(counts.get("total_submissions", 0)),
            "roots": int(counts.get("roots", 0)),
            "branches": int(counts.get("branches", 0)),
            "leaves": int(counts.get("leaves", 0)),
            "verified_projects": int(counts.get("verified_projects", 0)),
            "pending_verdicts": int(counts.get("pending_verdicts", 0)),
            "last_indexed_leaf": last_indexed_leaf,
            "log_tree_size": log_tree_size,
            "embedding_model": emb.model_name,
        }

    @app.get("/v1/entries")
    def browse_entries(
        limit: int = Query(default=20, ge=1, le=100, description="Maximum items to return"),
        offset: int = Query(default=0, ge=0, description="Pagination offset"),
        sort: Literal["newest", "oldest", "most_children"] = Query(
            default="newest",
            description="Sort order: newest, oldest, or most_children",
        ),
        domain: str | None = Query(default=None, description="Optional domain_profile filter"),
        node_type: Literal["Root", "Branch", "Leaf"] | None = Query(
            default=None,
            description="Optional dynamic node_type filter",
        ),
        verified: bool | None = Query(
            default=None,
            description="Optional filter for entries with at least one verified URL",
        ),
    ) -> dict[str, Any]:
        total, rows = database.browse_entries(
            limit=limit,
            offset=offset,
            sort=sort,
            domain=domain,
            node_type=node_type,
            verified=verified,
        )
        leaf_ids = [int(r["leaf_index"]) for r in rows]
        urls_by_leaf = database.get_verified_urls_for_leaves(leaf_ids)
        items = [
            _format_entry_summary(row, urls_by_leaf.get(int(row["leaf_index"]), []))
            for row in rows
        ]
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": items,
        }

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

        results = [
            _format_entry_summary(
                row,
                urls_by_leaf.get(int(row["leaf_index"]), []),
                include_similarity=True,
            )
            for row in rows
        ]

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

    @app.get("/v1/entry/{leaf_index}/lineage")
    def get_entry_lineage(leaf_index: int) -> dict[str, Any]:
        row = database.get_entry_detail(leaf_index)
        if row is None or row.get("event_type") != "SUBMISSION":
            raise HTTPException(status_code=404, detail=f"SUBMISSION entry {leaf_index} not found")

        ancestors_raw = database.get_lineage_ancestors(leaf_index)
        # Filter out the target node itself so ancestors is strictly Root -> ... -> Parent
        ancestors = [
            _format_lineage_node(r)
            for r in ancestors_raw
            if int(r["leaf_index"]) != leaf_index
        ]
        children_raw = database.get_entry_direct_children(leaf_index)
        children = [_format_lineage_node(r) for r in children_raw]

        return {
            "entry": _format_lineage_node(row),
            "ancestors": ancestors,
            "children": children,
        }

    @app.get("/v1/lineage/{leaf_index}")
    def get_lineage(leaf_index: int) -> dict[str, Any]:
        lineage = graph.build_lineage_response(leaf_index)
        if lineage is None:
            raise HTTPException(status_code=404, detail=f"Lineage for entry {leaf_index} not found")
        return lineage

    @app.get("/v1/badge/{leaf_index}.svg")
    def get_badge_svg(leaf_index: int) -> Response:
        row = database.get_entry_detail(leaf_index)
        verified_urls = (
            database.get_verified_urls_for_leaf(leaf_index)
            if row is not None and row.get("event_type") == "SUBMISSION"
            else []
        )
        status_text, color_hex, http_status, max_age = resolve_badge_spec(row, verified_urls)
        svg_body = render_flat_badge_svg(label="SAL", status=status_text, status_color=color_hex)
        return Response(
            content=svg_body,
            status_code=http_status,
            media_type="image/svg+xml; charset=utf-8",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": _BADGE_CSP,
                "Cache-Control": f"public, max-age={max_age}",
            },
        )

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
