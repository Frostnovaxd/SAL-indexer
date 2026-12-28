"""Bidirectional backlink and /.well-known/sal.txt verifier for canonical project URLs."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

VerificationMethod = Literal["backlink", "well_known"]

DEFAULT_SHARED_FORGE_HOSTS: frozenset[str] = frozenset(
    {
        "github.com",
        "gitlab.com",
        "bitbucket.org",
        "codeberg.org",
        "crates.io",
        "pypi.org",
        "npmjs.com",
        "www.npmjs.com",
        "pkg.go.dev",
        "hub.docker.com",
        "sourceforge.net",
    }
)


def parse_host_set(raw: str | Iterable[str] | None) -> frozenset[str]:
    """Parse a comma-separated string or iterable of hostnames into a lowercase frozenset."""
    if raw is None:
        return DEFAULT_SHARED_FORGE_HOSTS
    if isinstance(raw, str):
        items = raw.split(",")
    else:
        items = list(raw)
    return frozenset(str(h).strip().lower() for h in items if str(h).strip())


@dataclass(frozen=True)
class BacklinkResult:
    """Verification outcome for a single canonical URL."""

    leaf_index: int
    url: str
    is_verified: bool
    verification_method: VerificationMethod | None


def extract_project_urls(manifest: dict[str, Any]) -> list[str]:
    """Collect deduplicated http(s) URLs from project.canonical_urls, homepage_url, repository_url, and url."""
    project = manifest.get("project")
    if not isinstance(project, dict):
        return []

    candidates: list[str] = []
    canonical = project.get("canonical_urls")
    if isinstance(canonical, list):
        candidates.extend(str(u).strip() for u in canonical if isinstance(u, str) and u.strip())
    elif isinstance(canonical, str) and canonical.strip():
        candidates.append(canonical.strip())

    for key in ("homepage_url", "repository_url", "url"):
        val = project.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())

    seen: set[str] = set()
    valid: list[str] = []
    for url in candidates:
        parsed = urlparse(url)
        if parsed.scheme in {"http", "https"} and parsed.netloc and url not in seen:
            seen.add(url)
            valid.append(url)
    return valid


def _expected_markers(leaf_index: int, public_entry_base_url: str) -> list[str]:
    base = public_entry_base_url.rstrip("/")
    return [
        f"{base}/{leaf_index}",
        f"sal://entry/{leaf_index}",
        f"sal-entry:{leaf_index}",
    ]


DEFAULT_MAX_RESPONSE_BYTES = 512 * 1024  # 512 KiB


async def _fetch_capped_text(
    client: httpx.AsyncClient,
    url: str,
    timeout: float,
    max_bytes: int,
) -> tuple[int, str]:
    """Stream an HTTP GET response and stop after reading at most `max_bytes`."""
    req_timeout = httpx.Timeout(timeout)
    async with client.stream("GET", url, follow_redirects=True, timeout=req_timeout) as resp:
        if resp.status_code >= 400:
            return resp.status_code, ""
        chunks: list[bytes] = []
        total = 0
        async for chunk in resp.aiter_bytes():
            if not chunk:
                continue
            remaining = max_bytes - total
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunks.append(chunk[:remaining])
                total += remaining
                break
            chunks.append(chunk)
            total += len(chunk)
        return resp.status_code, b"".join(chunks).decode("utf-8", errors="ignore")


class BacklinkVerifier:
    """Checks canonical URLs for a backlink to the SAL entry or /.well-known/sal.txt."""

    def __init__(
        self,
        public_entry_base_url: str = "https://sal.arflabs.dev/entry",
        timeout: float = 10.0,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        skip_well_known_hosts: str | Iterable[str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.public_entry_base_url = public_entry_base_url.rstrip("/")
        self.timeout = timeout
        self.max_response_bytes = max_response_bytes
        self.skip_well_known_hosts = parse_host_set(skip_well_known_hosts)
        self._external_client = client

    async def verify_url(self, leaf_index: int, url: str) -> BacklinkResult:
        markers = _expected_markers(leaf_index, self.public_entry_base_url)

        async with self._client_context() as client:
            # 1. Check direct backlink on the canonical URL page (streamed with size cap)
            try:
                status, body = await _fetch_capped_text(
                    client,
                    url,
                    timeout=self.timeout,
                    max_bytes=self.max_response_bytes,
                )
                if status < 400 and any(marker in body for marker in markers):
                    return BacklinkResult(
                        leaf_index=leaf_index,
                        url=url,
                        is_verified=True,
                        verification_method="backlink",
                    )
            except httpx.HTTPError as exc:
                logger.debug("Backlink fetch failed for %s: %s", url, exc)

            # 2. Fallback to /.well-known/sal.txt on the same origin (skip shared multi-tenant forges)
            parsed = urlparse(url)
            hostname = (parsed.hostname or "").lower()
            if hostname in self.skip_well_known_hosts:
                logger.debug("Skipping /.well-known/sal.txt probe for shared host %s.", hostname)
                return BacklinkResult(
                    leaf_index=leaf_index,
                    url=url,
                    is_verified=False,
                    verification_method=None,
                )

            well_known_url = f"{parsed.scheme}://{parsed.netloc}/.well-known/sal.txt"
            try:
                wk_status, wk_body = await _fetch_capped_text(
                    client,
                    well_known_url,
                    timeout=self.timeout,
                    max_bytes=self.max_response_bytes,
                )
                if wk_status < 400 and any(marker in wk_body for marker in markers):
                    return BacklinkResult(
                        leaf_index=leaf_index,
                        url=url,
                        is_verified=True,
                        verification_method="well_known",
                    )
            except httpx.HTTPError as exc:
                logger.debug("Well-known fetch failed for %s: %s", well_known_url, exc)

        return BacklinkResult(
            leaf_index=leaf_index,
            url=url,
            is_verified=False,
            verification_method=None,
        )

    async def verify_manifest(self, leaf_index: int, manifest: dict[str, Any]) -> list[BacklinkResult]:
        urls = extract_project_urls(manifest)
        results: list[BacklinkResult] = []
        for url in urls:
            results.append(await self.verify_url(leaf_index, url))
        return results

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
        self._owned = httpx.AsyncClient(
            timeout=self._timeout,
            headers={"User-Agent": "SAL-indexer/0.1 (+https://github.com/Frostnovaxd/SAL-indexer)"},
        )
        return self._owned

    async def __aexit__(self, *args: Any) -> None:
        if self._owned is not None:
            await self._owned.aclose()
