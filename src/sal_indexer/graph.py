"""Dynamic Root -> Branch -> Leaf node-type resolver and dispute re-parenting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

NodeType = Literal["Root", "Branch", "Leaf"]


def resolve_node_type(parent_leaf_index: int | None, children_count: int) -> NodeType:
    """Resolve dynamic node type from current lineage state.

    Rules:
        - parent_leaf_index IS NULL                      -> "Root"
        - parent_leaf_index IS NOT NULL and children > 0 -> "Branch"
        - parent_leaf_index IS NOT NULL and children == 0 -> "Leaf"
    """
    if parent_leaf_index is None:
        return "Root"
    if children_count > 0:
        return "Branch"
    return "Leaf"


@dataclass(frozen=True)
class LineageEdge:
    """Representation of a lineage_edges record."""

    child_leaf_index: int
    parent_leaf_index: int | None
    relationship: str
    confidence: float | None = None
    rationale: str | None = None
    rubric_version: str | None = None
    verdict_leaf_index: int | None = None


class LineageStore(Protocol):
    """Minimal storage interface required by LineageGraph (satisfied by Database and in-memory stores)."""

    def upsert_lineage_edge(
        self,
        child_leaf_index: int,
        parent_leaf_index: int | None,
        relationship: str,
        confidence: float | None = None,
        rationale: str | None = None,
        rubric_version: str | None = None,
        verdict_leaf_index: int | None = None,
    ) -> None: ...

    def reparent_lineage_edge(
        self,
        child_leaf_index: int,
        new_parent_leaf_index: int | None,
        relationship: str | None = None,
        rationale: str | None = None,
        resolution_leaf_index: int | None = None,
    ) -> dict[str, Any] | None: ...

    def get_lineage_ancestors(self, leaf_index: int) -> list[dict[str, Any]]: ...

    def get_lineage_descendants(self, leaf_index: int) -> list[dict[str, Any]]: ...


class InMemoryLineageStore:
    """In-memory LineageStore implementation for unit testing dynamic graph semantics."""

    def __init__(self) -> None:
        self.edges: dict[int, LineageEdge] = {}
        self.entries: dict[int, dict[str, Any]] = {}

    def add_entry(self, leaf_index: int, raw_json: dict[str, Any]) -> None:
        self.entries[leaf_index] = dict(raw_json)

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
        existing = self.edges.get(child_leaf_index)
        self.edges[child_leaf_index] = LineageEdge(
            child_leaf_index=child_leaf_index,
            parent_leaf_index=parent_leaf_index,
            relationship=relationship,
            confidence=confidence,
            rationale=rationale,
            rubric_version=rubric_version,
            verdict_leaf_index=verdict_leaf_index
            if verdict_leaf_index is not None
            else (existing.verdict_leaf_index if existing else None),
        )

    def reparent_lineage_edge(
        self,
        child_leaf_index: int,
        new_parent_leaf_index: int | None,
        relationship: str | None = None,
        rationale: str | None = None,
        resolution_leaf_index: int | None = None,
    ) -> dict[str, Any] | None:
        existing = self.edges.get(child_leaf_index)
        if existing is None:
            return None
        resolved_rel = relationship or ("ROOT" if new_parent_leaf_index is None else existing.relationship)
        self.edges[child_leaf_index] = LineageEdge(
            child_leaf_index=child_leaf_index,
            parent_leaf_index=new_parent_leaf_index,
            relationship=resolved_rel,
            confidence=existing.confidence,
            rationale=rationale if rationale is not None else existing.rationale,
            rubric_version=existing.rubric_version,
            verdict_leaf_index=resolution_leaf_index
            if resolution_leaf_index is not None
            else existing.verdict_leaf_index,
        )
        return {
            "child_leaf_index": child_leaf_index,
            "parent_leaf_index": new_parent_leaf_index,
            "relationship": resolved_rel,
        }

    def children_count(self, leaf_index: int) -> int:
        return sum(1 for edge in self.edges.values() if edge.parent_leaf_index == leaf_index)

    def get_node_type(self, leaf_index: int) -> NodeType:
        edge = self.edges.get(leaf_index)
        parent = edge.parent_leaf_index if edge else None
        return resolve_node_type(parent, self.children_count(leaf_index))

    def get_lineage_ancestors(self, leaf_index: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        current = leaf_index
        depth = 0
        seen: set[int] = set()
        while current in self.edges and current not in seen and depth < 64:
            seen.add(current)
            edge = self.edges[current]
            rows.append(
                {
                    "leaf_index": edge.child_leaf_index,
                    "parent_leaf_index": edge.parent_leaf_index,
                    "relationship": edge.relationship,
                    "confidence": edge.confidence,
                    "rationale": edge.rationale,
                    "rubric_version": edge.rubric_version,
                    "verdict_leaf_index": edge.verdict_leaf_index,
                    "depth": depth,
                    "raw_json": self.entries.get(edge.child_leaf_index, {}),
                    "children_count": self.children_count(edge.child_leaf_index),
                }
            )
            if edge.parent_leaf_index is None:
                break
            current = edge.parent_leaf_index
            depth += 1
        rows.sort(key=lambda r: r["depth"], reverse=True)
        return rows

    def get_lineage_descendants(self, leaf_index: int) -> list[dict[str, Any]]:
        if leaf_index not in self.edges:
            return []
        rows: list[dict[str, Any]] = []
        queue: list[tuple[int, int]] = [(leaf_index, 0)]
        seen: set[int] = set()
        while queue:
            curr, depth = queue.pop(0)
            if curr in seen or curr not in self.edges or depth >= 64:
                continue
            seen.add(curr)
            edge = self.edges[curr]
            rows.append(
                {
                    "leaf_index": edge.child_leaf_index,
                    "parent_leaf_index": edge.parent_leaf_index,
                    "relationship": edge.relationship,
                    "confidence": edge.confidence,
                    "rationale": edge.rationale,
                    "rubric_version": edge.rubric_version,
                    "verdict_leaf_index": edge.verdict_leaf_index,
                    "depth": depth,
                    "raw_json": self.entries.get(edge.child_leaf_index, {}),
                    "children_count": self.children_count(edge.child_leaf_index),
                }
            )
            children = sorted(
                e.child_leaf_index for e in self.edges.values() if e.parent_leaf_index == curr
            )
            for child_idx in children:
                queue.append((child_idx, depth + 1))
        return rows


class LineageGraph:
    """High-level lineage operations over a LineageStore."""

    def __init__(self, store: LineageStore) -> None:
        self.store = store

    def apply_verdict(
        self,
        verdict_payload: dict[str, Any],
        verdict_leaf_index: int | None = None,
    ) -> bool:
        """Apply a VERDICT event payload into lineage_edges.

        Returns True if an edge was recorded, False if required fields were missing.
        """
        target = verdict_payload.get("submission_leaf_index")
        if target is None:
            target = verdict_payload.get("target_leaf_index")
        if target is None:
            target = verdict_payload.get("subject_leaf_index")
        if target is None:
            target = verdict_payload.get("child_leaf_index")
        if target is None:
            return False

        raw_rel = verdict_payload.get("classification") or verdict_payload.get("relationship") or "ROOT"
        relationship = str(raw_rel).upper()
        if relationship not in {"ROOT", "EVOLUTION", "PORT_OR_REBUILD"}:
            return False

        parent = verdict_payload.get("parent_leaf_index")
        if relationship == "ROOT":
            parent = None
        elif parent is not None:
            parent = int(parent)

        confidence_raw = verdict_payload.get("confidence")
        confidence = float(confidence_raw) if confidence_raw is not None else None

        self.store.upsert_lineage_edge(
            child_leaf_index=int(target),
            parent_leaf_index=parent,
            relationship=relationship,
            confidence=confidence,
            rationale=verdict_payload.get("rationale"),
            rubric_version=verdict_payload.get("rubric_version"),
            verdict_leaf_index=verdict_leaf_index,
        )
        return True

    def apply_dispute_resolution(
        self,
        resolution_payload: dict[str, Any],
        resolution_leaf_index: int,
    ) -> dict[str, Any] | None:
        """Process a DISPUTE_RESOLUTION event.

        When `outcome == "UPHELD"`, re-parents the disputed entry cleanly under the
        winning prior-art entry in `lineage_edges` without mutating `log_entries`.
        """
        outcome = str(resolution_payload.get("outcome", "")).upper()
        if outcome != "UPHELD":
            return None

        disputed_leaf = resolution_payload.get("target_submission_leaf_index")
        if disputed_leaf is None:
            disputed_leaf = resolution_payload.get("disputed_leaf_index")
        if disputed_leaf is None:
            disputed_leaf = resolution_payload.get("target_leaf_index")
        if disputed_leaf is None:
            disputed_leaf = resolution_payload.get("child_leaf_index")
        if disputed_leaf is None:
            return None

        winning_parent = resolution_payload.get("reparent_to_leaf_index")
        if winning_parent is None:
            winning_parent = resolution_payload.get("winning_prior_art_leaf_index")
        if winning_parent is None:
            winning_parent = resolution_payload.get("winning_parent_leaf_index")
        if winning_parent is None:
            winning_parent = resolution_payload.get("prior_art_leaf_index")
        if winning_parent is None:
            winning_parent = resolution_payload.get("new_parent_leaf_index")
        if winning_parent is None:
            winning_parent = resolution_payload.get("parent_leaf_index")

        if winning_parent is not None:
            winning_parent = int(winning_parent)

        relationship = (
            resolution_payload.get("updated_classification")
            or resolution_payload.get("relationship")
        )
        if relationship is not None:
            relationship = str(relationship).upper()
        elif winning_parent is not None:
            relationship = "EVOLUTION"
        else:
            relationship = "ROOT"

        rationale = (
            resolution_payload.get("adjudication_notes")
            or resolution_payload.get("rationale")
            or resolution_payload.get("summary")
        )

        updated = self.store.reparent_lineage_edge(
            child_leaf_index=int(disputed_leaf),
            new_parent_leaf_index=winning_parent,
            relationship=relationship,
            rationale=rationale,
            resolution_leaf_index=resolution_leaf_index,
        )
        if updated is None:
            # Edge did not exist yet; create it directly under the winning prior-art entry
            self.store.upsert_lineage_edge(
                child_leaf_index=int(disputed_leaf),
                parent_leaf_index=winning_parent,
                relationship=relationship,
                confidence=1.0,
                rationale=rationale,
                rubric_version="dispute-resolution",
                verdict_leaf_index=resolution_leaf_index,
            )
            return {
                "child_leaf_index": int(disputed_leaf),
                "parent_leaf_index": winning_parent,
                "relationship": relationship,
            }
        return updated

    def build_lineage_response(self, leaf_index: int) -> dict[str, Any] | None:
        """Return upstream ancestry (Root -> ... -> leaf) and nested downstream tree."""
        ancestors_raw = self.store.get_lineage_ancestors(leaf_index)
        descendants_raw = self.store.get_lineage_descendants(leaf_index)
        if not ancestors_raw and not descendants_raw:
            return None

        def _format_node(row: dict[str, Any]) -> dict[str, Any]:
            parent = row["parent_leaf_index"]
            children_count = int(row.get("children_count", 0))
            raw_json = row.get("raw_json") or {}
            project = raw_json.get("project") if isinstance(raw_json, dict) else {}
            project_name = project.get("name") if isinstance(project, dict) else None
            return {
                "leaf_index": row["leaf_index"],
                "parent_leaf_index": parent,
                "node_type": resolve_node_type(parent, children_count),
                "relationship": row["relationship"],
                "confidence": row.get("confidence"),
                "rationale": row.get("rationale"),
                "rubric_version": row.get("rubric_version"),
                "verdict_leaf_index": row.get("verdict_leaf_index"),
                "children_count": children_count,
                "project_name": project_name,
            }

        ancestry = [_format_node(r) for r in ancestors_raw]

        # Build nested descendants tree rooted at leaf_index
        nodes_by_id: dict[int, dict[str, Any]] = {}
        for row in descendants_raw:
            node = _format_node(row)
            node["children"] = []
            nodes_by_id[row["leaf_index"]] = node

        for row in descendants_raw:
            idx = row["leaf_index"]
            parent_idx = row["parent_leaf_index"]
            if idx != leaf_index and parent_idx in nodes_by_id:
                nodes_by_id[parent_idx]["children"].append(nodes_by_id[idx])

        tree = nodes_by_id.get(leaf_index)
        target_node = next((n for n in ancestry if n["leaf_index"] == leaf_index), None)

        return {
            "leaf_index": leaf_index,
            "node_type": target_node["node_type"] if target_node else "Root",
            "ancestry": ancestry,
            "descendants": tree,
        }
