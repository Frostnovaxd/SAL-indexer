"""Unit tests for tlog-tiles checkpoint & entry bundle parsing and polling."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from sal_indexer.tailer import (
    TILE_WIDTH,
    TLogTailer,
    decode_log_entry,
    encode_entry_bundle,
    entry_tile_path,
    format_tile_index,
    parse_checkpoint,
    parse_entry_bundle,
)


def test_parse_checkpoint_valid() -> None:
    raw = (
        "sal.example.org/log\n"
        "42\n"
        "YWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXoxMjM0NTY=\n"
        "\n"
        "— sal.example.org/log AAAABBBBCCCC\n"
    )
    cp = parse_checkpoint(raw)
    assert cp.origin == "sal.example.org/log"
    assert cp.tree_size == 42
    assert cp.root_hash == "YWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXoxMjM0NTY="


def test_parse_checkpoint_invalid() -> None:
    with pytest.raises(ValueError, match="at least 3 lines"):
        parse_checkpoint("only-one-line\n")

    with pytest.raises(ValueError, match="tree size"):
        parse_checkpoint("origin\nnot-an-int\nhash\n")


@pytest.mark.parametrize(
    ("tile_index", "expected"),
    [
        (0, "000"),
        (5, "005"),
        (999, "999"),
        (1000, "x001/000"),
        (1234, "x001/234"),
        (1234567, "x001/x234/567"),
    ],
)
def test_format_tile_index(tile_index: int, expected: str) -> None:
    assert format_tile_index(tile_index) == expected


def test_entry_tile_path() -> None:
    assert entry_tile_path(0) == "/tile/entries/000"
    assert entry_tile_path(0, partial_width=3) == "/tile/entries/000.p/3"
    assert entry_tile_path(1234, partial_width=17) == "/tile/entries/x001/234.p/17"


def test_entry_bundle_roundtrip_and_truncation() -> None:
    payloads = [
        json.dumps({"event_type": "SUBMISSION", "project": {"name": "alpha"}}).encode("utf-8"),
        json.dumps({"event_type": "VERDICT", "target_leaf_index": 0, "relationship": "ROOT"}).encode("utf-8"),
    ]
    bundle = encode_entry_bundle(payloads)
    decoded = parse_entry_bundle(bundle)
    assert decoded == payloads

    entry0 = decode_log_entry(0, decoded[0])
    entry1 = decode_log_entry(1, decoded[1])
    assert entry0.event_type == "SUBMISSION"
    assert entry0.raw_json["project"]["name"] == "alpha"
    assert entry1.event_type == "VERDICT"
    assert entry1.leaf_index == 1

    # Truncated payload raises ValueError
    with pytest.raises(ValueError, match="Truncated"):
        parse_entry_bundle(bundle[:-3])


@pytest.mark.asyncio
async def test_tailer_fetches_partial_and_resumes() -> None:
    base_url = "https://log.sal.test"
    entries_data = [
        json.dumps({"event_type": "SUBMISSION", "id": f"e{i}"}).encode("utf-8")
        for i in range(4)
    ]
    bundle = encode_entry_bundle(entries_data)

    with respx.mock(base_url=base_url) as router:
        router.get("/checkpoint").mock(
            return_value=httpx.Response(
                200,
                text="log.sal.test\n4\nROOTHASH==\n\n— log.sal.test SIG==\n",
            )
        )
        router.get("/tile/entries/000.p/4").mock(
            return_value=httpx.Response(200, content=bundle)
        )

        async with httpx.AsyncClient() as client:
            tailer = TLogTailer(base_url=base_url, client=client)
            cp, entries = await tailer.fetch_new_entries(last_indexed_leaf=1)

    assert cp.tree_size == 4
    assert [e.leaf_index for e in entries] == [2, 3]
    assert [e.raw_json["id"] for e in entries] == ["e2", "e3"]


@pytest.mark.asyncio
async def test_tailer_spans_tile_boundary() -> None:
    base_url = "https://log.sal.test"
    tile0_payloads = [
        json.dumps({"event_type": "SUBMISSION", "n": i}).encode("utf-8")
        for i in range(TILE_WIDTH)
    ]
    tile1_payloads = [
        json.dumps({"event_type": "VERDICT", "n": TILE_WIDTH + i}).encode("utf-8")
        for i in range(2)
    ]

    with respx.mock(base_url=base_url) as router:
        router.get("/checkpoint").mock(
            return_value=httpx.Response(
                200,
                text=f"log.sal.test\n{TILE_WIDTH + 2}\nROOTHASH2==\n",
            )
        )
        router.get("/tile/entries/000").mock(
            return_value=httpx.Response(200, content=encode_entry_bundle(tile0_payloads))
        )
        router.get("/tile/entries/001.p/2").mock(
            return_value=httpx.Response(200, content=encode_entry_bundle(tile1_payloads))
        )

        async with httpx.AsyncClient() as client:
            tailer = TLogTailer(base_url=base_url, client=client)
            cp, entries = await tailer.fetch_new_entries(last_indexed_leaf=TILE_WIDTH - 2)

    assert cp.tree_size == TILE_WIDTH + 2
    assert [e.leaf_index for e in entries] == [TILE_WIDTH - 1, TILE_WIDTH, TILE_WIDTH + 1]
    assert entries[0].event_type == "SUBMISSION"
    assert entries[1].event_type == "VERDICT"
