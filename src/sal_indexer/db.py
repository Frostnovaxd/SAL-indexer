"""PostgreSQL (psycopg3) connection pool and static .sql query loader."""

from __future__ import annotations

import json
import logging
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

logger = logging.getLogger(__name__)

_QUERY_HEADER_RE = re.compile(r"^--\s*name:\s*([a-zA-Z0-9_]+)\s*$")


def format_vector(vec: Sequence[float]) -> str:
    """Format a float vector as a pgvector text literal, e.g. '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


class SQLQueryLoader:
    """Loads static .sql files from disk and indexes `-- name: <id>` query blocks."""

    def __init__(self, sql_dir: Path) -> None:
        self.sql_dir = sql_dir
        self._queries: dict[str, str] = {}
        self.reload()

    def reload(self) -> None:
        self._queries.clear()
        queries_dir = self.sql_dir / "queries"
        if not queries_dir.is_dir():
            return
        for sql_file in sorted(queries_dir.glob("*.sql")):
            self._load_file(sql_file)

    def _load_file(self, path: Path) -> None:
        current_name: str | None = None
        current_lines: list[str] = []

        def _flush() -> None:
            if current_name is not None:
                sql = "\n".join(current_lines).strip()
                if sql:
                    self._queries[current_name] = sql

        for line in path.read_text(encoding="utf-8").splitlines():
            match = _QUERY_HEADER_RE.match(line.strip())
            if match:
                _flush()
                current_name = match.group(1)
                current_lines = []
            else:
                if current_name is not None:
                    current_lines.append(line)
        _flush()

    def get(self, name: str) -> str:
        try:
            return self._queries[name]
        except KeyError as exc:
            raise KeyError(f"SQL query '{name}' not found in {self.sql_dir / 'queries'}") from exc

    def schema_sql(self) -> str:
        return (self.sql_dir / "schema.sql").read_text(encoding="utf-8")


class Database:
    """Thin psycopg3 wrapper executing static SQL queries."""

    def __init__(self, dsn: str, sql_dir: Path, min_size: int = 1, max_size: int = 10) -> None:
        self.dsn = dsn
        self.queries = SQLQueryLoader(sql_dir)
        self.pool = ConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            kwargs={"row_factory": dict_row},
            open=False,
        )

    def open(self) -> None:
        self.pool.open(wait=True)

    def close(self) -> None:
        self.pool.close()

    @contextmanager
    def connection(self) -> Iterator[Any]:
        with self.pool.connection() as conn:
            yield conn

    def init_schema(self) -> None:
        """Apply sql/schema.sql idempotently."""
        schema = self.queries.schema_sql()
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(schema)
            conn.commit()
        logger.info("Database schema initialized.")

    def check_health(self) -> dict[str, Any]:
        """Return DB connectivity status and current sync_state."""
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_sync_state"))
                row = cur.fetchone()
        return dict(row) if row else {"last_indexed_leaf": -1, "last_checkpoint_size": 0}

    def get_sync_state(self) -> dict[str, Any]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_sync_state"))
                row = cur.fetchone()
        return (
            dict(row)
            if row
            else {
                "last_indexed_leaf": -1,
                "last_checkpoint_size": 0,
                "last_checkpoint_root": None,
                "last_checkpoint_origin": None,
            }
        )

    def update_sync_state(
        self,
        last_indexed_leaf: int,
        last_checkpoint_size: int,
        last_checkpoint_root: str | None = None,
        last_checkpoint_origin: str | None = None,
    ) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("update_sync_state"),
                    {
                        "last_indexed_leaf": last_indexed_leaf,
                        "last_checkpoint_size": last_checkpoint_size,
                        "last_checkpoint_root": last_checkpoint_root,
                        "last_checkpoint_origin": last_checkpoint_origin,
                    },
                )
            conn.commit()

    def insert_log_entry(self, leaf_index: int, event_type: str, raw_json: dict[str, Any]) -> bool:
        """Insert a raw log entry. Returns True if newly inserted, False if already existed."""
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("insert_log_entry"),
                    {
                        "leaf_index": leaf_index,
                        "event_type": event_type,
                        "raw_json": json.dumps(raw_json),
                    },
                )
                row = cur.fetchone()
            conn.commit()
        return row is not None

    def get_log_entry(self, leaf_index: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_log_entry"), {"leaf_index": leaf_index})
                row = cur.fetchone()
        return dict(row) if row else None

    def upsert_embedding(
        self,
        leaf_index: int,
        embedding: Sequence[float],
        indexed_text: str,
        domain_profile: str | None,
    ) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("upsert_embedding_v1"),
                    {
                        "leaf_index": leaf_index,
                        "embedding": format_vector(embedding),
                        "indexed_text": indexed_text,
                        "domain_profile": domain_profile,
                    },
                )
            conn.commit()

    def search_similar_prior(
        self,
        query_embedding: Sequence[float],
        current_leaf_index: int,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("search_similar_prior"),
                    {
                        "query_embedding": format_vector(query_embedding),
                        "current_leaf_index": current_leaf_index,
                        "limit": limit,
                    },
                )
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def search_semantic(
        self,
        query_embedding: Sequence[float],
        domain: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("search_semantic"),
                    {
                        "query_embedding": format_vector(query_embedding),
                        "domain": domain,
                        "limit": limit,
                    },
                )
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def upsert_lineage_edge(
        self,
        child_leaf_index: int,
        parent_leaf_index: int | None,
        relationship: str,
        confidence: float | None = None,
        rationale: str | None = None,
        rubric_version: str | None = None,
        verdict_leaf_index: int | None = None,
    ) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("upsert_lineage_edge"),
                    {
                        "child_leaf_index": child_leaf_index,
                        "parent_leaf_index": parent_leaf_index,
                        "relationship": relationship,
                        "confidence": confidence,
                        "rationale": rationale,
                        "rubric_version": rubric_version,
                        "verdict_leaf_index": verdict_leaf_index,
                    },
                )
            conn.commit()

    def reparent_lineage_edge(
        self,
        child_leaf_index: int,
        new_parent_leaf_index: int | None,
        relationship: str | None = None,
        rationale: str | None = None,
        resolution_leaf_index: int | None = None,
    ) -> dict[str, Any] | None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("reparent_lineage_edge"),
                    {
                        "child_leaf_index": child_leaf_index,
                        "new_parent_leaf_index": new_parent_leaf_index,
                        "relationship": relationship,
                        "rationale": rationale,
                        "resolution_leaf_index": resolution_leaf_index,
                    },
                )
                row = cur.fetchone()
            conn.commit()
        return dict(row) if row else None

    def upsert_verified_url(
        self,
        leaf_index: int,
        url: str,
        is_verified: bool,
        verification_method: str | None,
    ) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("upsert_verified_url"),
                    {
                        "leaf_index": leaf_index,
                        "url": url,
                        "is_verified": is_verified,
                        "verification_method": verification_method,
                    },
                )
            conn.commit()

    def get_verified_urls_for_leaf(self, leaf_index: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_verified_urls_for_leaf"), {"leaf_index": leaf_index})
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def get_verified_urls_for_leaves(self, leaf_indices: Sequence[int]) -> dict[int, list[dict[str, Any]]]:
        if not leaf_indices:
            return {}
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("get_verified_urls_for_leaves"),
                    {"leaf_indices": list(leaf_indices)},
                )
                rows = cur.fetchall()
        grouped: dict[int, list[dict[str, Any]]] = {idx: [] for idx in leaf_indices}
        for row in rows:
            grouped.setdefault(row["leaf_index"], []).append(dict(row))
        return grouped

    def get_entry_detail(self, leaf_index: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_entry_detail"), {"leaf_index": leaf_index})
                row = cur.fetchone()
        return dict(row) if row else None

    def get_lineage_ancestors(self, leaf_index: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_lineage_ancestors"), {"leaf_index": leaf_index})
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def get_lineage_descendants(self, leaf_index: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_lineage_descendants"), {"leaf_index": leaf_index})
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def get_entry_direct_children(self, leaf_index: int) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_entry_direct_children"), {"leaf_index": leaf_index})
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def browse_entries(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        sort: str = "newest",
        domain: str | None = None,
        node_type: str | None = None,
        verified: bool | None = None,
    ) -> tuple[int, list[dict[str, Any]]]:
        query_map = {
            "newest": "browse_entries_newest",
            "oldest": "browse_entries_oldest",
            "most_children": "browse_entries_most_children",
        }
        query_name = query_map.get(sort, "browse_entries_newest")
        filter_params = {
            "domain": domain,
            "node_type": node_type,
            "verified": verified,
        }
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("browse_entries_count"), filter_params)
                count_row = cur.fetchone()
                total = int(count_row["total"]) if count_row else 0
                cur.execute(
                    self.queries.get(query_name),
                    {**filter_params, "limit": limit, "offset": offset},
                )
                rows = cur.fetchall()
        return total, [dict(r) for r in rows]

    def get_index_stats(self) -> dict[str, int]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_index_stats"))
                row = cur.fetchone()
        if not row:
            return {
                "total_submissions": 0,
                "roots": 0,
                "branches": 0,
                "leaves": 0,
                "verified_projects": 0,
                "pending_verdicts": 0,
            }
        return {k: int(v or 0) for k, v in row.items()}

    def upsert_metadata_overlay(
        self,
        target_leaf_index: int,
        latest_update_leaf_index: int,
        updated_project: dict[str, Any],
        updated_identity_proofs: list[dict[str, Any]] | None = None,
    ) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("upsert_metadata_overlay"),
                    {
                        "target_leaf_index": target_leaf_index,
                        "latest_update_leaf_index": latest_update_leaf_index,
                        "updated_project": json.dumps(updated_project or {}),
                        "updated_identity_proofs": (
                            json.dumps(updated_identity_proofs)
                            if updated_identity_proofs is not None
                            else None
                        ),
                    },
                )
            conn.commit()

    def get_metadata_overlay(self, target_leaf_index: int) -> dict[str, Any] | None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("get_metadata_overlay"),
                    {"target_leaf_index": target_leaf_index},
                )
                row = cur.fetchone()
        return dict(row) if row else None

    def get_submissions_missing_verified_urls(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("get_submissions_missing_verified_urls"),
                    {"limit": limit},
                )
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def get_submissions_missing_verdicts(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("get_submissions_missing_verdicts"),
                    {"limit": limit},
                )
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def upsert_pending_verdict(
        self,
        submission_leaf_index: int,
        signed_payload: dict[str, Any],
        attempts: int = 0,
        last_error: str | None = None,
    ) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("upsert_pending_verdict"),
                    {
                        "submission_leaf_index": submission_leaf_index,
                        "signed_payload": json.dumps(signed_payload),
                        "attempts": attempts,
                        "last_error": last_error,
                    },
                )
            conn.commit()

    def get_pending_verdicts(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_pending_verdicts"), {"limit": limit})
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def get_unlogged_verdicts(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(self.queries.get("get_unlogged_verdicts"), {"limit": limit})
                rows = cur.fetchall()
        return [dict(r) for r in rows]

    def set_verdict_leaf_index(self, child_leaf_index: int, verdict_leaf_index: int) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("set_verdict_leaf_index"),
                    {
                        "child_leaf_index": child_leaf_index,
                        "verdict_leaf_index": verdict_leaf_index,
                    },
                )
            conn.commit()

    def delete_pending_verdict(self, submission_leaf_index: int) -> None:
        with self.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    self.queries.get("delete_pending_verdict"),
                    {"submission_leaf_index": submission_leaf_index},
                )
            conn.commit()
