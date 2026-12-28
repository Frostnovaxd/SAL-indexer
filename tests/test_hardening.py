"""Tests for API body/query limits, backlink streaming cap, and Resend alert throttling."""

from __future__ import annotations

from typing import AsyncIterator

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from sal_indexer.alerts import RESEND_API_URL, ResendAlerter
from sal_indexer.api import create_app
from sal_indexer.backlink import BacklinkVerifier
from sal_indexer.embedder import BGEM3Embedder


class _StubDB:
    def check_health(self) -> dict:
        return {"last_indexed_leaf": 0, "last_checkpoint_size": 1}

    def search_semantic(self, query_embedding, domain=None, limit=10) -> list:
        return []

    def get_verified_urls_for_leaves(self, leaf_indices) -> dict:
        return {}


def _make_client() -> TestClient:
    db = _StubDB()
    embedder = BGEM3Embedder(model_name="BAAI/bge-m3", mock=True)
    app = create_app(db=db, embedder=embedder)

    # Register a test POST route on the same hardened app to exercise declared & chunked bodies
    @app.post("/_test/echo")
    async def _echo(payload: dict) -> dict:
        return {"ok": True, "keys": list(payload.keys())}

    return TestClient(app)


def test_oversized_declared_body_returns_413() -> None:
    client = _make_client()
    oversized = b'{"data":"' + (b"a" * 70_000) + b'"}'
    resp = client.post(
        "/_test/echo",
        content=oversized,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413


def test_oversized_chunked_body_returns_413() -> None:
    client = _make_client()

    def _chunk_stream():
        yield b'{"data":"'
        for _ in range(8):
            yield b"b" * 10_000
        yield b'"}'

    resp = client.post(
        "/_test/echo",
        content=_chunk_stream(),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413


def test_search_query_and_limit_bounds_return_422() -> None:
    client = _make_client()

    # q > 1000 chars rejected with 422
    resp_q = client.get("/v1/search", params={"q": "x" * 1001})
    assert resp_q.status_code == 422

    # limit > 50 rejected with 422
    resp_limit = client.get("/v1/search", params={"q": "valid query", "limit": 51})
    assert resp_limit.status_code == 422

    # Boundary values (len(q) == 1000, limit == 50) succeed
    resp_ok = client.get("/v1/search", params={"q": "x" * 1000, "limit": 50})
    assert resp_ok.status_code == 200


@pytest.mark.asyncio
async def test_backlink_streaming_response_cap() -> None:
    chunks_yielded = 0

    class _HugeAsyncStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal chunks_yielded
            # Yield 100 chunks of 4 KiB each (400 KiB total), with marker only at the very end
            for _ in range(100):
                chunks_yielded += 1
                yield b"A" * 4096
            yield b"https://sal.arflabs.dev/entry/7"

    with respx.mock() as router:
        router.get("https://huge.example.org/").mock(
            return_value=httpx.Response(200, stream=_HugeAsyncStream())
        )
        router.get("https://huge.example.org/.well-known/sal.txt").mock(
            return_value=httpx.Response(404)
        )

        async with httpx.AsyncClient() as client:
            verifier = BacklinkVerifier(
                public_entry_base_url="https://sal.arflabs.dev/entry",
                timeout=5.0,
                max_response_bytes=8192,  # 8 KiB cap
                client=client,
            )
            result = await verifier.verify_url(7, "https://huge.example.org/")

    assert result.is_verified is False
    # Stream should have stopped right after exceeding 8 KiB (2-3 chunks, nowhere near 100)
    assert chunks_yielded <= 3


@pytest.mark.asyncio
async def test_resend_alerter_disabled_when_unconfigured() -> None:
    alerter = ResendAlerter(api_key="", alert_from="", alert_to="")
    assert alerter.enabled is False
    sent = await alerter.notify("worker_sync:Timeout", "Subject", "Body")
    assert sent is False


@pytest.mark.asyncio
async def test_resend_alerter_throttling_and_headers() -> None:
    now = [1000.0]

    def _clock() -> float:
        return now[0]

    with respx.mock() as router:
        route = router.post(RESEND_API_URL).mock(
            return_value=httpx.Response(200, json={"id": "email_123"})
        )

        async with httpx.AsyncClient() as client:
            alerter = ResendAlerter(
                api_key="re_test_key",
                alert_from="alerts@sal.arflabs.dev",
                alert_to="ops@sal.arflabs.dev",
                cooldown_seconds=1800,
                clock=_clock,
                client=client,
            )
            assert alerter.enabled is True

            # First alert sends
            assert await alerter.notify("worker_sync:ConnectError", "Subj 1", "Body 1") is True
            assert route.call_count == 1
            req = route.calls[0].request
            assert req.headers["Authorization"] == "Bearer re_test_key"
            assert "SAL-indexer" in req.headers["User-Agent"]
            assert len(req.headers["Idempotency-Key"]) >= 16

            # Duplicate within 30 minutes is throttled
            now[0] += 600.0
            assert await alerter.notify("worker_sync:ConnectError", "Subj 2", "Body 2") is False
            assert route.call_count == 1

            # Different error class sends immediately
            assert await alerter.notify("worker_sync:ReadTimeout", "Subj 3", "Body 3") is True
            assert route.call_count == 2

            # Original error class sends again after 30-minute cooldown elapses
            now[0] += 1201.0
            assert await alerter.notify("worker_sync:ConnectError", "Subj 4", "Body 4") is True
            assert route.call_count == 3


@pytest.mark.asyncio
async def test_backlink_skips_well_known_on_shared_forge_hosts() -> None:
    with respx.mock(assert_all_called=False) as router:
        repo_route = router.get("https://github.com/org/repo").mock(
            return_value=httpx.Response(200, text="<html>README without backlink</html>")
        )
        gh_well_known = router.get("https://github.com/.well-known/sal.txt").mock(
            return_value=httpx.Response(200, text="sal-entry:9")
        )
        custom_page = router.get("https://example.org/docs").mock(
            return_value=httpx.Response(200, text="<html>Docs without inline link</html>")
        )
        custom_well_known = router.get("https://example.org/.well-known/sal.txt").mock(
            return_value=httpx.Response(200, text="sal-entry:9\n")
        )
        pages_site = router.get("https://jj-vcs.github.io/").mock(
            return_value=httpx.Response(200, text="<html>No inline link</html>")
        )
        pages_well_known = router.get("https://jj-vcs.github.io/.well-known/sal.txt").mock(
            return_value=httpx.Response(200, text="sal-entry:9\n")
        )

        async with httpx.AsyncClient() as client:
            verifier = BacklinkVerifier(
                public_entry_base_url="https://sal.arflabs.dev/entry",
                client=client,
            )
            gh_res = await verifier.verify_url(9, "https://github.com/org/repo")
            custom_res = await verifier.verify_url(9, "https://example.org/docs")
            pages_res = await verifier.verify_url(9, "https://jj-vcs.github.io/")

    # Shared host: fetched repo page, made ZERO requests to github.com/.well-known/sal.txt
    assert repo_route.call_count == 1
    assert gh_well_known.call_count == 0
    assert gh_res.is_verified is False

    # Custom domain & project subdomain (github.io): still probes /.well-known/sal.txt
    assert custom_page.call_count == 1
    assert custom_well_known.call_count == 1
    assert custom_res.is_verified is True
    assert custom_res.verification_method == "well_known"

    assert pages_site.call_count == 1
    assert pages_well_known.call_count == 1
    assert pages_res.is_verified is True
    assert pages_res.verification_method == "well_known"
