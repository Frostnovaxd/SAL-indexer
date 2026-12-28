"""Tests for CORS, /v1/entries, /v1/stats, /v1/entry/{i}/lineage, /v1/badge/{i}.svg, origin safety, and 429 daily quota failover."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from sal_indexer.api import create_app
from sal_indexer.badge import render_flat_badge_svg
from sal_indexer.config import Settings
from sal_indexer.embedder import BGEM3Embedder
from sal_indexer.graph import InMemoryLineageStore, resolve_node_type
from sal_indexer.judge import AIJudge
from sal_indexer.metadata import resolve_domain_profile
from sal_indexer.tailer import Checkpoint, CheckpointMismatchError, validate_checkpoint_continuity


class _ExplorerStubDB(InMemoryLineageStore):
    """In-memory DB implementing browse, stats, entry lineage, and badge queries."""

    def __init__(self) -> None:
        super().__init__()
        self.event_types: dict[int, str] = {}
        self.verified_urls: dict[int, list[dict[str, Any]]] = {}
        self.overlays: dict[int, dict[str, Any]] = {}
        self.last_indexed_leaf = 4
        self.last_checkpoint_size = 5

    def add_submission(
        self,
        leaf_index: int,
        raw_json: dict[str, Any],
        *,
        event_type: str = "SUBMISSION",
    ) -> None:
        self.entries[leaf_index] = dict(raw_json)
        self.event_types[leaf_index] = event_type

    def check_health(self) -> dict[str, Any]:
        return {
            "last_indexed_leaf": self.last_indexed_leaf,
            "last_checkpoint_size": self.last_checkpoint_size,
        }

    def get_verified_urls_for_leaf(self, leaf_index: int) -> list[dict[str, Any]]:
        return list(self.verified_urls.get(leaf_index, []))

    def get_verified_urls_for_leaves(self, leaf_indices: Sequence[int]) -> dict[int, list[dict[str, Any]]]:
        return {idx: list(self.verified_urls.get(idx, [])) for idx in leaf_indices}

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
            "domain_profile": resolve_domain_profile(self.entries[leaf_index], None),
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

    def get_entry_direct_children(self, leaf_index: int) -> list[dict[str, Any]]:
        rows = []
        for child_idx, edge in sorted(self.edges.items()):
            if edge.parent_leaf_index == leaf_index and self.event_types.get(child_idx) == "SUBMISSION":
                ov = self.overlays.get(child_idx) or {}
                rows.append(
                    {
                        "leaf_index": child_idx,
                        "parent_leaf_index": edge.parent_leaf_index,
                        "relationship": edge.relationship,
                        "confidence": edge.confidence,
                        "rationale": edge.rationale,
                        "rubric_version": edge.rubric_version,
                        "verdict_leaf_index": edge.verdict_leaf_index,
                        "raw_json": self.entries[child_idx],
                        "metadata_update_leaf_index": ov.get("latest_update_leaf_index"),
                        "updated_project": ov.get("updated_project"),
                        "updated_identity_proofs": ov.get("updated_identity_proofs"),
                        "children_count": self.children_count(child_idx),
                    }
                )
        return rows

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
        matched: list[dict[str, Any]] = []
        for idx in sorted(self.entries):
            if self.event_types[idx] != "SUBMISSION":
                continue
            detail = self.get_entry_detail(idx)
            assert detail is not None
            eff_domain = detail["domain_profile"]
            eff_type = resolve_node_type(detail["parent_leaf_index"], detail["children_count"])
            has_ver = any(bool(u.get("is_verified")) for u in self.verified_urls.get(idx, []))
            if domain is not None and eff_domain != domain:
                continue
            if node_type is not None and eff_type != node_type:
                continue
            if verified is not None and has_ver != verified:
                continue
            matched.append(detail)

        if sort == "oldest":
            matched.sort(key=lambda r: r["leaf_index"])
        elif sort == "most_children":
            matched.sort(key=lambda r: (r["children_count"], r["leaf_index"]), reverse=True)
        else:
            matched.sort(key=lambda r: r["leaf_index"], reverse=True)

        total = len(matched)
        return total, matched[offset : offset + limit]

    def get_index_stats(self) -> dict[str, int]:
        total_submissions = 0
        roots = branches = leaves = verified_projects = pending_verdicts = 0
        for idx, etype in self.event_types.items():
            if etype != "SUBMISSION":
                continue
            total_submissions += 1
            if any(bool(u.get("is_verified")) for u in self.verified_urls.get(idx, [])):
                verified_projects += 1
            edge = self.edges.get(idx)
            if edge is None:
                pending_verdicts += 1
            elif edge.parent_leaf_index is None:
                roots += 1
            elif self.children_count(idx) > 0:
                branches += 1
            else:
                leaves += 1
        return {
            "total_submissions": total_submissions,
            "roots": roots,
            "branches": branches,
            "leaves": leaves,
            "verified_projects": verified_projects,
            "pending_verdicts": pending_verdicts,
        }


def _seed_explorer_db() -> _ExplorerStubDB:
    db = _ExplorerStubDB()
    # 0: Root · Verified (general_software, 1 child)
    db.add_submission(
        0,
        {
            "event_type": "SUBMISSION",
            "project": {"name": "RootVerified"},
            "domain_profile": {"profile_type": "general_software"},
        },
    )
    db.upsert_lineage_edge(0, None, "ROOT", 1.0, "Genesis", "rubric-v0.1", 10)
    db.verified_urls[0] = [{"url": "https://sal.arflabs.dev", "is_verified": True, "verification_method": "backlink"}]

    # 1: Branch · #0 (general_software, 1 child -> leaf 2)
    db.add_submission(
        1,
        {
            "event_type": "SUBMISSION",
            "project": {"name": "BranchOne"},
            "domain_profile": {"profile_type": "general_software"},
        },
    )
    db.upsert_lineage_edge(1, 0, "EVOLUTION", 0.9, "Extends 0", "rubric-v0.1", 11)

    # 2: Leaf · #1 (game, 0 children)
    db.add_submission(
        2,
        {
            "event_type": "SUBMISSION",
            "project": {"name": "LeafTwo"},
            "domain_profile": {"profile_type": "game"},
        },
    )
    db.upsert_lineage_edge(2, 1, "PORT_OR_REBUILD", 0.85, "Port of 1", "rubric-v0.1", 12)

    # 3: Root · Unverified (game, 0 children)
    db.add_submission(
        3,
        {
            "event_type": "SUBMISSION",
            "project": {"name": "RootUnverified"},
            "domain_profile": {"profile_type": "game"},
        },
    )
    db.upsert_lineage_edge(3, None, "ROOT", 0.98, "Original game", "rubric-v0.1", 13)

    # 4: Pending submission (no lineage edge yet)
    db.add_submission(
        4,
        {
            "event_type": "SUBMISSION",
            "project": {"name": "PendingProj"},
            "domain_profile": {"profile_type": "general_software"},
        },
    )

    # 10: Non-SUBMISSION leaf (VERDICT)
    db.add_submission(10, {"event_type": "VERDICT"}, event_type="VERDICT")
    return db


def test_cors_headers_from_sal_cors_origins() -> None:
    db = _seed_explorer_db()
    settings = Settings(
        embedding_mock=True,
        cors_origins="https://sal.arflabs.dev,http://localhost:5173",
    )
    app = create_app(settings=settings, db=db, embedder=BGEM3Embedder(mock=True))
    client = TestClient(app)

    # Allowed origin
    resp = client.get("/healthz", headers={"Origin": "https://sal.arflabs.dev"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "https://sal.arflabs.dev"

    # Preflight OPTIONS for second allowed origin
    pre = client.options(
        "/v1/entries",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert pre.status_code == 200
    assert pre.headers.get("access-control-allow-origin") == "http://localhost:5173"

    # Disallowed origin does not receive ACAO header
    blocked = client.get("/healthz", headers={"Origin": "https://evil.example.com"})
    assert blocked.status_code == 200
    assert "access-control-allow-origin" not in blocked.headers


def test_browse_entries_pagination_sorting_filtering_without_embedder() -> None:
    db = _seed_explorer_db()

    class _ExplodingEmbedder(BGEM3Embedder):
        def embed_text(self, text: str) -> list[float]:
            raise AssertionError("embed_text must not be called by GET /v1/entries")

    app = create_app(
        settings=Settings(embedding_mock=True),
        db=db,
        embedder=_ExplodingEmbedder(mock=True),
    )
    client = TestClient(app)

    # Default newest + pagination
    r1 = client.get("/v1/entries", params={"limit": 2, "offset": 0, "sort": "newest"})
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["total"] == 5
    assert b1["limit"] == 2
    assert b1["offset"] == 0
    assert [i["leaf_index"] for i in b1["items"]] == [4, 3]

    # Oldest
    r2 = client.get("/v1/entries", params={"limit": 2, "offset": 1, "sort": "oldest"})
    assert [i["leaf_index"] for i in r2.json()["items"]] == [1, 2]

    # Most children
    r3 = client.get("/v1/entries", params={"sort": "most_children"})
    assert r3.json()["items"][0]["children_count"] == 1

    # Filters: domain, node_type, verified
    r_dom = client.get("/v1/entries", params={"domain": "game"})
    assert sorted(i["leaf_index"] for i in r_dom.json()["items"]) == [2, 3]

    r_branch = client.get("/v1/entries", params={"node_type": "Branch"})
    assert [i["leaf_index"] for i in r_branch.json()["items"]] == [1]

    r_ver = client.get("/v1/entries", params={"verified": "true"})
    assert [i["leaf_index"] for i in r_ver.json()["items"]] == [0]


def test_stats_endpoint_and_tree_size_caching() -> None:
    db = _seed_explorer_db()
    settings = Settings(embedding_mock=True, log_url="https://sal-log.arflabs.dev")

    with respx.mock() as router:
        cp_route = router.get("https://sal-log.arflabs.dev/checkpoint").mock(
            return_value=httpx.Response(200, text="sal-log.arflabs.dev/log\n42\nROOTHASH==\n")
        )
        app = create_app(settings=settings, db=db, embedder=BGEM3Embedder(mock=True))
        client = TestClient(app)

        resp1 = client.get("/v1/stats")
        resp2 = client.get("/v1/stats")

    assert resp1.status_code == 200
    body = resp1.json()
    assert body == {
        "total_submissions": 5,
        "roots": 2,
        "branches": 1,
        "leaves": 1,
        "verified_projects": 1,
        "pending_verdicts": 1,
        "last_indexed_leaf": 4,
        "log_tree_size": 42,
        "embedding_model": "BAAI/bge-m3",
    }
    assert resp2.json()["log_tree_size"] == 42
    # Second request hit the TTL cache instead of hammering SAL-log
    assert cp_route.call_count == 1


def test_entry_lineage_endpoint_cycle_guard_and_404() -> None:
    db = _seed_explorer_db()
    app = create_app(settings=Settings(embedding_mock=True), db=db, embedder=BGEM3Embedder(mock=True))
    client = TestClient(app)

    # Leaf 1 has ancestor [0] (Root) and direct child [2] (Leaf)
    resp = client.get("/v1/entry/1/lineage")
    assert resp.status_code == 200
    body = resp.json()
    assert body["entry"]["leaf_index"] == 1
    assert body["entry"]["node_type"] == "Branch"
    assert [a["leaf_index"] for a in body["ancestors"]] == [0]
    assert [c["leaf_index"] for c in body["children"]] == [2]
    assert body["children"][0]["relationship"] == "PORT_OR_REBUILD"
    assert body["children"][0]["confidence"] == 0.85
    assert body["children"][0]["children_count"] == 0

    # Leaf 2 has ancestors [0, 1] in Root -> Parent order
    resp2 = client.get("/v1/entry/2/lineage")
    assert [a["leaf_index"] for a in resp2.json()["ancestors"]] == [0, 1]

    # Missing leaf and non-SUBMISSION leaf return 404
    assert client.get("/v1/entry/999/lineage").status_code == 404
    assert client.get("/v1/entry/10/lineage").status_code == 404

    # Cycle guard: artificially create a cycle 0 -> 1 -> 0 and ensure it terminates cleanly
    db.upsert_lineage_edge(0, 1, "EVOLUTION", 0.5, "cycle", "rubric-v0.1", None)
    resp_cycle = client.get("/v1/entry/1/lineage")
    assert resp_cycle.status_code == 200
    assert [a["leaf_index"] for a in resp_cycle.json()["ancestors"]] == [0]


def test_badge_svg_states_valid_xml_xss_escaping_and_headers() -> None:
    db = _seed_explorer_db()
    app = create_app(settings=Settings(embedding_mock=True), db=db, embedder=BGEM3Embedder(mock=True))
    client = TestClient(app)

    expected_cases = [
        # Judged ROOT renders "Root · Indexed" regardless of verified_urls (leaf 0 has verified URL, leaf 3 has none)
        (0, 200, "Root · Indexed", "#2da44e", "public, max-age=300"),
        (3, 200, "Root · Indexed", "#2da44e", "public, max-age=300"),
        (1, 200, "Branch · #0", "#2da44e", "public, max-age=300"),
        (2, 200, "Leaf · #1", "#2da44e", "public, max-age=300"),
        (4, 200, "Pending", "#0969da", "public, max-age=60"),
        (999, 404, "Not Found", "#6e7781", "public, max-age=300"),
        (10, 404, "Not Found", "#6e7781", "public, max-age=300"),  # non-SUBMISSION leaf
    ]

    for leaf_idx, expected_status, expected_text, expected_color, expected_cc in expected_cases:
        resp = client.get(f"/v1/badge/{leaf_idx}.svg")
        assert resp.status_code == expected_status
        assert resp.headers["content-type"] == "image/svg+xml; charset=utf-8"
        assert resp.headers["x-content-type-options"] == "nosniff"
        assert "script-src 'none'" in resp.headers["content-security-policy"]
        assert resp.headers["cache-control"] == expected_cc
        assert "content-disposition" not in resp.headers
        assert expected_text in resp.text
        assert expected_color in resp.text
        # Must parse as valid XML
        root = ET.fromstring(resp.text)
        assert root.tag.endswith("svg")

    # XSS escaping test on renderer directly
    xss_svg = render_flat_badge_svg('SAL', '<script>alert("xss")</script>', "#2da44e")
    assert "<script>" not in xss_svg
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in xss_svg
    ET.fromstring(xss_svg)


def test_checkpoint_origin_and_tree_reset_safety() -> None:
    cp = Checkpoint(origin="sal-log.arflabs.dev/v1", tree_size=10, root_hash="ABC", raw_text="")

    # Matching configured & previous origin passes
    validate_checkpoint_continuity(
        cp,
        last_indexed_leaf=9,
        expected_origin="sal-log.arflabs.dev/v1",
        previous_origin="sal-log.arflabs.dev/v1",
    )

    # Configured origin mismatch fails loudly
    with pytest.raises(CheckpointMismatchError, match="SAL_LOG_ORIGIN"):
        validate_checkpoint_continuity(cp, last_indexed_leaf=0, expected_origin="other.log/v1")

    # Previously synced origin changed fails loudly
    with pytest.raises(CheckpointMismatchError, match="origin changed"):
        validate_checkpoint_continuity(cp, last_indexed_leaf=0, previous_origin="old.log/v1")

    # Tree size shrank (tree wiped/reset) fails loudly
    with pytest.raises(CheckpointMismatchError, match="Merkle tree shrank"):
        validate_checkpoint_continuity(
            Checkpoint(origin="sal-log.arflabs.dev/v1", tree_size=2, root_hash="NEW", raw_text=""),
            last_indexed_leaf=5,
        )


@pytest.mark.asyncio
async def test_judge_429_per_day_quota_fails_over_immediately(tmp_path: Path) -> None:
    rubric = tmp_path / "rubric.md"
    rubric.write_text("Return JSON.", encoding="utf-8")
    url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

    requested_models: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requested_models.append(body["model"])
        if body["model"] == "gemini-primary":
            return httpx.Response(
                429,
                text='{"error":{"message":"Quota exceeded: limit of 250 requests per day reached"}}',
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
                                    "confidence": 0.9,
                                    "rationale": "Fallback succeeded immediately after daily quota 429.",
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
                model="gemini-primary",
                fallback_models="gemini-fallback",
                rubric_path=rubric,
                max_retries=3,  # even with 3 retries configured, daily quota must NOT burn retries
                retry_base_delay=5.0,
                client=client,
            )
            verdict = await judge.evaluate(
                candidate_leaf_index=2,
                candidate_manifest={"claims": {"problem_statement": "Something"}},
                prior_art=[{"leaf_index": 0, "similarity": 0.8, "indexed_text": "Other"}],
            )

    # Primary was called ONLY ONCE (zero retries burned), then failed straight over to fallback
    assert requested_models == ["gemini-primary", "gemini-fallback"]
    assert verdict.model == "gemini-fallback"
