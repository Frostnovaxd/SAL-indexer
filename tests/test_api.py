"""Tests for FastAPI Read API, BGE-M3 text extractor, AI judge signer, and backlink verifier."""

from __future__ import annotations

import base64
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import httpx
import pytest
import respx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from sal_indexer.api import create_app
from sal_indexer.backlink import BacklinkVerifier
from sal_indexer.embedder import BGEM3Embedder, EMBEDDING_DIM, extract_indexable_text
from sal_indexer.graph import InMemoryLineageStore
from sal_indexer.judge import AIJudge, sign_verdict_payload


class FakeDatabase(InMemoryLineageStore):
    """In-memory database stub implementing the Database methods used by the FastAPI Read API."""

    def __init__(self) -> None:
        super().__init__()
        self.last_indexed_leaf = 2
        self.last_checkpoint_size = 3
        self.embeddings: dict[int, tuple[list[float], str, str | None]] = {}
        self.verified_urls: dict[int, list[dict[str, Any]]] = {}

    def check_health(self) -> dict[str, Any]:
        return {
            "last_indexed_leaf": self.last_indexed_leaf,
            "last_checkpoint_size": self.last_checkpoint_size,
        }

    def search_semantic(
        self,
        query_embedding: Sequence[float],
        domain: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for leaf_idx, (vec, indexed_text, dom) in self.embeddings.items():
            if domain is not None and dom != domain:
                continue
            sim = sum(a * b for a, b in zip(query_embedding, vec))
            edge = self.edges.get(leaf_idx)
            results.append(
                {
                    "leaf_index": leaf_idx,
                    "event_type": "SUBMISSION",
                    "raw_json": self.entries.get(leaf_idx, {}),
                    "indexed_text": indexed_text,
                    "domain_profile": dom,
                    "similarity": sim,
                    "parent_leaf_index": edge.parent_leaf_index if edge else None,
                    "relationship": edge.relationship if edge else None,
                    "confidence": edge.confidence if edge else None,
                    "rubric_version": edge.rubric_version if edge else None,
                    "children_count": self.children_count(leaf_idx),
                }
            )
        results.sort(key=lambda r: r["similarity"], reverse=True)
        return results[:limit]

    def get_verified_urls_for_leaf(self, leaf_index: int) -> list[dict[str, Any]]:
        return list(self.verified_urls.get(leaf_index, []))

    def get_verified_urls_for_leaves(self, leaf_indices: Sequence[int]) -> dict[int, list[dict[str, Any]]]:
        return {idx: list(self.verified_urls.get(idx, [])) for idx in leaf_indices}

    def get_entry_detail(self, leaf_index: int) -> dict[str, Any] | None:
        if leaf_index not in self.entries:
            return None
        edge = self.edges.get(leaf_index)
        return {
            "leaf_index": leaf_index,
            "event_type": self.entries[leaf_index].get("event_type", "SUBMISSION"),
            "raw_json": self.entries[leaf_index],
            "ingested_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "parent_leaf_index": edge.parent_leaf_index if edge else None,
            "relationship": edge.relationship if edge else None,
            "confidence": edge.confidence if edge else None,
            "rationale": edge.rationale if edge else None,
            "rubric_version": edge.rubric_version if edge else None,
            "verdict_leaf_index": edge.verdict_leaf_index if edge else None,
            "children_count": self.children_count(leaf_index),
        }


def _build_seeded_client() -> TestClient:
    db = FakeDatabase()
    embedder = BGEM3Embedder(model_name="BAAI/bge-m3", mock=True)

    manifest0 = {
        "event_type": "SUBMISSION",
        "domain_profile": "developer-tools",
        "project": {
            "name": "LedgerCore",
            "url": "https://ledgercore.example.org",
            "canonical_urls": ["https://ledgercore.example.org"],
        },
        "claims": {
            "target_user": "Open-source maintainers",
            "problem_statement": "Prove software originality with tamper-evident logs",
            "functional_claims": ["Append-only transparency log", "Signed checkpoints"],
        },
    }
    manifest1 = {
        "event_type": "SUBMISSION",
        "domain_profile": "developer-tools",
        "project": {"name": "LedgerCore-UI", "url": "https://ui.ledgercore.example.org"},
        "claims": {
            "target_user": "Security auditors",
            "problem_statement": "Visualize software lineage graphs in the browser",
            "functional_claims": ["Interactive Root-Branch-Leaf viewer"],
        },
    }

    db.add_entry(0, manifest0)
    db.add_entry(1, manifest1)
    db.upsert_lineage_edge(0, None, "ROOT", 0.99, "Original ledger", "rubric-v0.1", None)
    db.upsert_lineage_edge(1, 0, "EVOLUTION", 0.92, "Adds UI over LedgerCore", "rubric-v0.1", None)

    vec0, txt0, dom0 = embedder.embed_manifest(manifest0)
    vec1, txt1, dom1 = embedder.embed_manifest(manifest1)
    db.embeddings[0] = (vec0, txt0, dom0)
    db.embeddings[1] = (vec1, txt1, dom1)
    db.verified_urls[0] = [
        {
            "leaf_index": 0,
            "url": "https://ledgercore.example.org",
            "is_verified": True,
            "verification_method": "well_known",
            "last_checked_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        }
    ]

    app = create_app(db=db, embedder=embedder)
    return TestClient(app)


def test_healthz_endpoint() -> None:
    client = _build_seeded_client()
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["db_connected"] is True
    assert body["last_indexed_leaf"] == 2
    assert body["embedding_model"] == "BAAI/bge-m3"


def test_search_endpoint() -> None:
    client = _build_seeded_client()
    resp = client.get("/v1/search", params={"q": "tamper-evident logs", "domain": "developer-tools", "limit": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["embedding_model"] == "BAAI/bge-m3"
    assert len(body["results"]) == 2
    first_by_id = {r["leaf_index"]: r for r in body["results"]}
    assert first_by_id[0]["node_type"] == "Root"
    assert first_by_id[0]["verified_urls"][0]["is_verified"] is True
    assert first_by_id[1]["node_type"] == "Leaf"

    # Non-matching domain returns empty results
    resp_empty = client.get("/v1/search", params={"q": "logs", "domain": "nonexistent"})
    assert resp_empty.status_code == 200
    assert resp_empty.json()["results"] == []


def test_entry_and_lineage_endpoints() -> None:
    client = _build_seeded_client()

    resp = client.get("/v1/entry/0")
    assert resp.status_code == 200
    entry0 = resp.json()
    assert entry0["node_type"] == "Root"
    assert entry0["children_count"] == 1
    assert entry0["verdict"]["relationship"] == "ROOT"
    assert entry0["verified_urls"][0]["verification_method"] == "well_known"

    assert client.get("/v1/entry/999").status_code == 404

    lineage_resp = client.get("/v1/lineage/1")
    assert lineage_resp.status_code == 200
    lineage = lineage_resp.json()
    assert lineage["leaf_index"] == 1
    assert lineage["node_type"] == "Leaf"
    assert [n["leaf_index"] for n in lineage["ancestry"]] == [0, 1]

    assert client.get("/v1/lineage/999").status_code == 404


def test_embedder_extracts_strictly_descriptive_fields() -> None:
    manifest = {
        "domain_profile": "security",
        "project": {"name": "ShouldNotBeIndexed", "url": "https://ignored.example.com"},
        "claims": {
            "target_user": "AppSec engineers",
            "problem_statement": "Detect supply chain tampering",
            "functional_claims": ["Verify SBOM signatures", "Track package provenance"],
        },
    }
    text, domain = extract_indexable_text(manifest)
    assert domain == "security"
    assert "AppSec engineers" in text
    assert "Detect supply chain tampering" in text
    assert "Verify SBOM signatures" in text
    assert "ShouldNotBeIndexed" not in text

    embedder = BGEM3Embedder(mock=True)
    vec = embedder.embed_text(text)
    assert len(vec) == EMBEDDING_DIM
    norm = math.sqrt(sum(v * v for v in vec))
    assert abs(norm - 1.0) < 1e-6


@pytest.mark.asyncio
async def test_judge_evaluate_and_ed25519_signing(tmp_path: Path) -> None:
    rubric = tmp_path / "rubric-v0.1.md"
    rubric.write_text("Classify as ROOT, EVOLUTION, or PORT_OR_REBUILD.", encoding="utf-8")

    api_url = "https://llm.sal.test/v1/chat/completions"
    with respx.mock() as router:
        router.post(api_url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "relationship": "EVOLUTION",
                                        "parent_leaf_index": 0,
                                        "confidence": 0.91,
                                        "rationale": "Extends prior art leaf 0 with web dashboard.",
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
                api_url=api_url,
                api_key="test-key",
                model="test-model",
                rubric_path=rubric,
                client=client,
            )
            verdict = await judge.evaluate(
                candidate_leaf_index=1,
                candidate_manifest={"claims": {"problem_statement": "Web dashboard"}},
                prior_art=[{"leaf_index": 0, "similarity": 0.87, "indexed_text": "CLI ledger"}],
            )

    assert verdict.relationship == "EVOLUTION"
    assert verdict.parent_leaf_index == 0
    assert verdict.confidence == 0.91

    # Verify Ed25519 signing (SAL events-v0.1.schema.json format)
    key = Ed25519PrivateKey.generate()
    seed = key.private_bytes_raw()
    event = judge.build_verdict_event(verdict)
    assert event["spec_version"] == "0.1"
    assert event["submission_leaf_index"] == 1
    assert event["classification"] == "EVOLUTION"
    assert event["matched_candidates"] == [{"leaf_index": 0, "similarity_score": 0.87}]

    signed = sign_verdict_payload(event, base64.b64encode(seed).decode("ascii"))
    assert signed["signer"]["key_algorithm"] == "ed25519"
    assert signed["signer"]["public_key"].startswith("ed25519:")
    assert len(base64.b64decode(signed["signer"]["signature"])) == 64


@pytest.mark.asyncio
async def test_backlink_verifier_methods() -> None:
    with respx.mock() as router:
        router.get("https://proj-a.example.org/").mock(
            return_value=httpx.Response(
                200,
                text='<a href="https://sal.example.org/entry/42">Verified on SAL</a>',
            )
        )
        router.get("https://proj-b.example.org/app").mock(
            return_value=httpx.Response(200, text="<html>No link here</html>")
        )
        router.get("https://proj-b.example.org/.well-known/sal.txt").mock(
            return_value=httpx.Response(200, text="sal-entry:42\n")
        )

        async with httpx.AsyncClient() as client:
            verifier = BacklinkVerifier(
                public_entry_base_url="https://sal.example.org/entry",
                client=client,
            )
            res_a = await verifier.verify_url(42, "https://proj-a.example.org/")
            res_b = await verifier.verify_url(42, "https://proj-b.example.org/app")

    assert res_a.is_verified is True
    assert res_a.verification_method == "backlink"
    assert res_b.is_verified is True
    assert res_b.verification_method == "well_known"
