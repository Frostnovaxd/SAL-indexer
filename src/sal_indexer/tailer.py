"""C2SP tlog-tiles /checkpoint and /tile/entries poller and binary bundle parser."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any

import httpx

TILE_WIDTH = 256
KNOWN_EVENT_TYPES = frozenset(
    {"SUBMISSION", "VERDICT", "DISPUTE", "DISPUTE_RESOLUTION", "METADATA_UPDATE"}
)


@dataclass(frozen=True)
class Checkpoint:
    """Parsed tlog-tiles checkpoint (signed note body)."""

    origin: str
    tree_size: int
    root_hash: str
    raw_text: str


@dataclass(frozen=True)
class LogEntry:
    """Single parsed SAL event from a tlog-tiles entry bundle."""

    leaf_index: int
    event_type: str
    raw_json: dict[str, Any]


class CheckpointMismatchError(RuntimeError):
    """Raised when the upstream SAL-log checkpoint origin changes or the tree size shrinks."""


def validate_checkpoint_continuity(
    checkpoint: Checkpoint,
    *,
    last_indexed_leaf: int,
    expected_origin: str = "",
    previous_origin: str | None = None,
) -> None:
    """Validate that the remote checkpoint origin and tree_size are continuous with local state."""
    configured = expected_origin.strip()
    if configured and checkpoint.origin != configured:
        raise CheckpointMismatchError(
            f"Upstream checkpoint origin mismatch: configured SAL_LOG_ORIGIN={configured!r}, "
            f"but remote /checkpoint returned origin={checkpoint.origin!r}. "
            "Verify SAL_LOG_URL / SAL_LOG_ORIGIN or reset the indexer database if switching logs."
        )

    prev = (previous_origin or "").strip()
    if prev and checkpoint.origin != prev:
        raise CheckpointMismatchError(
            f"Upstream checkpoint origin changed from previously synced {prev!r} to {checkpoint.origin!r}. "
            "If the upstream SAL-log was migrated or reset, wipe the indexer Postgres volume (or truncate "
            "log_entries, index_v1_bge_m3, lineage_edges, verified_urls, metadata_overlays, pending_verdicts "
            "and reset sync_state) before restarting."
        )

    if checkpoint.tree_size < last_indexed_leaf + 1:
        raise CheckpointMismatchError(
            f"Upstream Merkle tree shrank: remote tree_size={checkpoint.tree_size} < "
            f"local last_indexed_leaf + 1 ({last_indexed_leaf + 1}). "
            "This indicates the upstream SAL-log tree was wiped/reset. Reset the indexer database "
            "(truncate tables and reset sync_state to last_indexed_leaf=-1, last_checkpoint_size=0) to re-sync cleanly."
        )


def parse_checkpoint(text: str) -> Checkpoint:
    """Parse a C2SP signed-note checkpoint body.

    Format:
        <origin>
        <decimal tree size>
        <base64 root hash>
        [optional extension lines...]

        — <signer name> <base64 signature>
    """
    body = text.split("\n\n", 1)[0]
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    if len(lines) < 3:
        raise ValueError(f"Invalid checkpoint format: expected at least 3 lines, got {len(lines)}")

    origin = lines[0]
    try:
        tree_size = int(lines[1])
    except ValueError as exc:
        raise ValueError(f"Invalid checkpoint tree size: {lines[1]!r}") from exc
    if tree_size < 0:
        raise ValueError(f"Checkpoint tree size must be non-negative, got {tree_size}")

    root_hash = lines[2]
    return Checkpoint(origin=origin, tree_size=tree_size, root_hash=root_hash, raw_text=text)


def format_tile_index(tile_index: int) -> str:
    """Encode a tile index per C2SP tlog-tiles path rules.

    Examples:
        0       -> "000"
        5       -> "005"
        1234    -> "x001/234"
        1234567 -> "x001/x234/567"
    """
    if tile_index < 0:
        raise ValueError(f"tile_index must be non-negative, got {tile_index}")

    groups: list[str] = []
    n = tile_index
    while True:
        groups.append(f"{n % 1000:03d}")
        n //= 1000
        if n == 0:
            break
    groups.reverse()

    parts = [f"x{g}" for g in groups[:-1]] + [groups[-1]]
    return "/".join(parts)


def entry_tile_path(tile_index: int, partial_width: int = 0) -> str:
    """Build the /tile/entries/... path for a full or partial entry bundle."""
    encoded = format_tile_index(tile_index)
    if partial_width < 0 or partial_width >= TILE_WIDTH:
        raise ValueError(f"partial_width must be in [0, {TILE_WIDTH - 1}], got {partial_width}")
    if partial_width > 0:
        return f"/tile/entries/{encoded}.p/{partial_width}"
    return f"/tile/entries/{encoded}"


def parse_entry_bundle(data: bytes) -> list[bytes]:
    """Decode a C2SP tlog-tiles entry bundle into raw entry byte payloads.

    Each entry is encoded as a 2-byte big-endian unsigned length prefix followed
    by that many payload bytes.
    """
    entries: list[bytes] = []
    offset = 0
    total = len(data)
    while offset < total:
        if offset + 2 > total:
            raise ValueError(
                f"Truncated entry bundle at byte {offset}: expected 2-byte length prefix"
            )
        (entry_len,) = struct.unpack(">H", data[offset : offset + 2])
        offset += 2
        if offset + entry_len > total:
            raise ValueError(
                f"Truncated entry payload at byte {offset}: expected {entry_len} bytes, "
                f"only {total - offset} remaining"
            )
        entries.append(data[offset : offset + entry_len])
        offset += entry_len
    return entries


def encode_entry_bundle(payloads: list[bytes]) -> bytes:
    """Encode raw entry payloads into a C2SP tlog-tiles entry bundle (useful for tests)."""
    chunks: list[bytes] = []
    for payload in payloads:
        if len(payload) > 0xFFFF:
            raise ValueError(f"Entry payload exceeds uint16 max length: {len(payload)}")
        chunks.append(struct.pack(">H", len(payload)))
        chunks.append(payload)
    return b"".join(chunks)


def decode_log_entry(leaf_index: int, payload: bytes) -> LogEntry:
    """Decode a single JSON entry payload and normalize its event_type."""
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to decode JSON for leaf {leaf_index}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object for leaf {leaf_index}, got {type(parsed).__name__}")

    raw_type = parsed.get("event_type") or parsed.get("type") or "UNKNOWN"
    event_type = str(raw_type).upper()
    return LogEntry(leaf_index=leaf_index, event_type=event_type, raw_json=parsed)


class TLogTailer:
    """Polls a SAL-log tlog-tiles server for new entries beyond last_indexed_leaf."""

    def __init__(
        self,
        base_url: str,
        client: httpx.AsyncClient | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._external_client = client
        self._timeout = timeout

    async def fetch_checkpoint(self) -> Checkpoint:
        async with self._client_context() as client:
            resp = await client.get(f"{self.base_url}/checkpoint")
            resp.raise_for_status()
            return parse_checkpoint(resp.text)

    async def fetch_entry_tile(self, tile_index: int, partial_width: int = 0) -> list[bytes]:
        path = entry_tile_path(tile_index, partial_width=partial_width)
        async with self._client_context() as client:
            resp = await client.get(f"{self.base_url}{path}")
            resp.raise_for_status()
            return parse_entry_bundle(resp.content)

    async def fetch_new_entries(
        self,
        last_indexed_leaf: int,
        checkpoint: Checkpoint | None = None,
    ) -> tuple[Checkpoint, list[LogEntry]]:
        """Fetch all entries with leaf_index in [last_indexed_leaf + 1, checkpoint.tree_size - 1]."""
        cp = checkpoint if checkpoint is not None else await self.fetch_checkpoint()
        start_leaf = last_indexed_leaf + 1
        if start_leaf >= cp.tree_size:
            return cp, []

        entries: list[LogEntry] = []
        first_tile = start_leaf // TILE_WIDTH
        last_tile = (cp.tree_size - 1) // TILE_WIDTH

        for tile_idx in range(first_tile, last_tile + 1):
            tile_start_leaf = tile_idx * TILE_WIDTH
            remaining_in_tree = cp.tree_size - tile_start_leaf
            partial_width = remaining_in_tree if remaining_in_tree < TILE_WIDTH else 0

            raw_payloads = await self.fetch_entry_tile(tile_idx, partial_width=partial_width)
            expected_count = partial_width if partial_width > 0 else TILE_WIDTH
            if len(raw_payloads) != expected_count:
                raise ValueError(
                    f"Tile {tile_idx} returned {len(raw_payloads)} entries, expected {expected_count}"
                )

            for offset_in_tile, payload in enumerate(raw_payloads):
                leaf_idx = tile_start_leaf + offset_in_tile
                if leaf_idx < start_leaf:
                    continue
                if leaf_idx >= cp.tree_size:
                    break
                entries.append(decode_log_entry(leaf_idx, payload))

        return cp, entries

    def _client_context(self) -> _AsyncClientCtx:
        return _AsyncClientCtx(self._external_client, self._timeout)


class _AsyncClientCtx:
    """Context manager reusing an injected httpx.AsyncClient or creating a temporary one."""

    def __init__(self, external: httpx.AsyncClient | None, timeout: float) -> None:
        self._external = external
        self._timeout = timeout
        self._owned: httpx.AsyncClient | None = None

    async def __aenter__(self) -> httpx.AsyncClient:
        if self._external is not None:
            return self._external
        self._owned = httpx.AsyncClient(timeout=self._timeout)
        return self._owned

    async def __aexit__(self, *args: Any) -> None:
        if self._owned is not None:
            await self._owned.aclose()
