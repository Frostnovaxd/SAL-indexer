"""Unit tests for dynamic Root -> Branch -> Leaf promotion and UPHELD dispute re-parenting."""

from __future__ import annotations

from sal_indexer.graph import InMemoryLineageStore, LineageGraph, resolve_node_type


def test_resolve_node_type_rules() -> None:
    assert resolve_node_type(None, 0) == "Root"
    assert resolve_node_type(None, 3) == "Root"
    assert resolve_node_type(0, 0) == "Leaf"
    assert resolve_node_type(0, 1) == "Branch"
    assert resolve_node_type(5, 4) == "Branch"


def test_dynamic_leaf_to_branch_promotion() -> None:
    store = InMemoryLineageStore()
    graph = LineageGraph(store)

    store.add_entry(0, {"project": {"name": "OriginDB"}})
    store.add_entry(1, {"project": {"name": "OriginDB-Cloud"}})
    store.add_entry(2, {"project": {"name": "OriginDB-Cloud-Edge"}})

    # Leaf 0 is Root
    graph.apply_verdict(
        {"target_leaf_index": 0, "parent_leaf_index": None, "relationship": "ROOT", "confidence": 0.99},
        verdict_leaf_index=10,
    )
    assert store.get_node_type(0) == "Root"

    # Leaf 1 evolves from 0 -> starts as Leaf
    graph.apply_verdict(
        {"target_leaf_index": 1, "parent_leaf_index": 0, "relationship": "EVOLUTION", "confidence": 0.91},
        verdict_leaf_index=11,
    )
    assert store.get_node_type(0) == "Root"
    assert store.get_node_type(1) == "Leaf"

    # Leaf 2 evolves from 1 -> Leaf 1 is dynamically promoted from Leaf to Branch!
    graph.apply_verdict(
        {"target_leaf_index": 2, "parent_leaf_index": 1, "relationship": "EVOLUTION", "confidence": 0.88},
        verdict_leaf_index=12,
    )
    assert store.get_node_type(0) == "Root"
    assert store.get_node_type(1) == "Branch"
    assert store.get_node_type(2) == "Leaf"

    # Verify full lineage traversal for Leaf 2
    lineage = graph.build_lineage_response(2)
    assert lineage is not None
    assert lineage["node_type"] == "Leaf"
    assert [(n["leaf_index"], n["node_type"]) for n in lineage["ancestry"]] == [
        (0, "Root"),
        (1, "Branch"),
        (2, "Leaf"),
    ]

    # Verify full descendants tree from Root 0
    root_lineage = graph.build_lineage_response(0)
    assert root_lineage is not None
    assert root_lineage["descendants"]["leaf_index"] == 0
    assert root_lineage["descendants"]["children"][0]["leaf_index"] == 1
    assert root_lineage["descendants"]["children"][0]["node_type"] == "Branch"
    assert root_lineage["descendants"]["children"][0]["children"][0]["leaf_index"] == 2
    assert root_lineage["descendants"]["children"][0]["children"][0]["node_type"] == "Leaf"


def test_upheld_dispute_reparenting_without_mutating_entries() -> None:
    store = InMemoryLineageStore()
    graph = LineageGraph(store)

    original_entry_5 = {"event_type": "SUBMISSION", "project": {"name": "WidgetPro"}}
    store.add_entry(0, {"event_type": "SUBMISSION", "project": {"name": "PriorArt-A"}})
    store.add_entry(3, {"event_type": "SUBMISSION", "project": {"name": "WrongParent-B"}})
    store.add_entry(5, original_entry_5)

    # Initial AI verdicts: 0 is Root, 3 is Root, 5 was mistakenly linked under 3
    graph.apply_verdict({"target_leaf_index": 0, "parent_leaf_index": None, "relationship": "ROOT"})
    graph.apply_verdict({"target_leaf_index": 3, "parent_leaf_index": None, "relationship": "ROOT"})
    graph.apply_verdict(
        {
            "target_leaf_index": 5,
            "parent_leaf_index": 3,
            "relationship": "EVOLUTION",
            "confidence": 0.72,
            "rationale": "Initial AI verdict",
        },
        verdict_leaf_index=6,
    )

    assert store.edges[5].parent_leaf_index == 3
    assert store.children_count(3) == 1
    assert store.children_count(0) == 0

    # A REJECTED dispute resolution must NOT change lineage_edges
    rejected = graph.apply_dispute_resolution(
        {
            "event_type": "DISPUTE_RESOLUTION",
            "outcome": "REJECTED",
            "disputed_leaf_index": 5,
            "winning_prior_art_leaf_index": 0,
        },
        resolution_leaf_index=7,
    )
    assert rejected is None
    assert store.edges[5].parent_leaf_index == 3

    # An UPHELD dispute resolution (events-v0.1.schema.json format) cleanly re-parents 5 under 0
    upheld = graph.apply_dispute_resolution(
        {
            "spec_version": "0.1",
            "event_type": "DISPUTE_RESOLUTION",
            "dispute_leaf_index": 7,
            "target_submission_leaf_index": 5,
            "outcome": "UPHELD",
            "reparent_to_leaf_index": 0,
            "updated_classification": "PORT_OR_REBUILD",
            "adjudication_notes": "Verified earlier commit history on PriorArt-A",
        },
        resolution_leaf_index=8,
    )
    assert upheld is not None
    assert upheld["parent_leaf_index"] == 0
    assert store.edges[5].parent_leaf_index == 0
    assert store.edges[5].relationship == "PORT_OR_REBUILD"
    assert store.edges[5].verdict_leaf_index == 8
    assert store.children_count(3) == 0
    assert store.children_count(0) == 1

    # Immutable log entry payload must remain untouched
    assert store.entries[5] == original_entry_5

    # Ancestry of 5 now traces cleanly to 0 -> 5
    lineage = graph.build_lineage_response(5)
    assert lineage is not None
    assert [n["leaf_index"] for n in lineage["ancestry"]] == [0, 5]
