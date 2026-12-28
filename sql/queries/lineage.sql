-- name: upsert_lineage_edge
INSERT INTO lineage_edges (
    child_leaf_index,
    parent_leaf_index,
    relationship,
    confidence,
    rationale,
    rubric_version,
    verdict_leaf_index,
    updated_at
)
VALUES (
    %(child_leaf_index)s,
    %(parent_leaf_index)s,
    %(relationship)s,
    %(confidence)s,
    %(rationale)s,
    %(rubric_version)s,
    %(verdict_leaf_index)s,
    NOW()
)
ON CONFLICT (child_leaf_index) DO UPDATE
SET parent_leaf_index = EXCLUDED.parent_leaf_index,
    relationship = EXCLUDED.relationship,
    confidence = EXCLUDED.confidence,
    rationale = EXCLUDED.rationale,
    rubric_version = EXCLUDED.rubric_version,
    verdict_leaf_index = COALESCE(EXCLUDED.verdict_leaf_index, lineage_edges.verdict_leaf_index),
    updated_at = NOW();

-- name: reparent_lineage_edge
UPDATE lineage_edges
SET parent_leaf_index = %(new_parent_leaf_index)s,
    relationship = COALESCE(%(relationship)s, CASE WHEN %(new_parent_leaf_index)s IS NULL THEN 'ROOT' ELSE relationship END),
    rationale = COALESCE(%(rationale)s, rationale),
    verdict_leaf_index = COALESCE(%(resolution_leaf_index)s, verdict_leaf_index),
    updated_at = NOW()
WHERE child_leaf_index = %(child_leaf_index)s
RETURNING child_leaf_index, parent_leaf_index, relationship;

-- name: get_lineage_ancestors
WITH RECURSIVE ancestors AS (
    SELECT
        le.child_leaf_index AS leaf_index,
        le.parent_leaf_index,
        le.relationship,
        le.confidence,
        le.rationale,
        le.rubric_version,
        le.verdict_leaf_index,
        0 AS depth,
        ARRAY[le.child_leaf_index] AS path
    FROM lineage_edges le
    WHERE le.child_leaf_index = %(leaf_index)s

    UNION ALL

    SELECT
        parent_le.child_leaf_index AS leaf_index,
        parent_le.parent_leaf_index,
        parent_le.relationship,
        parent_le.confidence,
        parent_le.rationale,
        parent_le.rubric_version,
        parent_le.verdict_leaf_index,
        a.depth + 1 AS depth,
        a.path || parent_le.child_leaf_index
    FROM lineage_edges parent_le
    JOIN ancestors a ON parent_le.child_leaf_index = a.parent_leaf_index
    WHERE a.depth < 64
      AND NOT (parent_le.child_leaf_index = ANY(a.path))
)
SELECT
    a.leaf_index,
    a.parent_leaf_index,
    a.relationship,
    a.confidence,
    a.rationale,
    a.rubric_version,
    a.verdict_leaf_index,
    a.depth,
    e.raw_json,
    mo.latest_update_leaf_index AS metadata_update_leaf_index,
    mo.updated_project,
    mo.updated_identity_proofs,
    (
        SELECT COUNT(*)::BIGINT
        FROM lineage_edges c
        WHERE c.parent_leaf_index = a.leaf_index
    ) AS children_count
FROM ancestors a
JOIN log_entries e ON e.leaf_index = a.leaf_index
LEFT JOIN metadata_overlays mo ON mo.target_leaf_index = a.leaf_index
ORDER BY a.depth DESC;

-- name: get_entry_direct_children
SELECT
    le.child_leaf_index AS leaf_index,
    le.parent_leaf_index,
    le.relationship,
    le.confidence,
    le.rationale,
    le.rubric_version,
    le.verdict_leaf_index,
    e.raw_json,
    mo.latest_update_leaf_index AS metadata_update_leaf_index,
    mo.updated_project,
    mo.updated_identity_proofs,
    (
        SELECT COUNT(*)::BIGINT
        FROM lineage_edges c
        WHERE c.parent_leaf_index = le.child_leaf_index
    ) AS children_count
FROM lineage_edges le
JOIN log_entries e ON e.leaf_index = le.child_leaf_index
LEFT JOIN metadata_overlays mo ON mo.target_leaf_index = le.child_leaf_index
WHERE le.parent_leaf_index = %(leaf_index)s
  AND e.event_type = 'SUBMISSION'
ORDER BY le.child_leaf_index ASC;

-- name: get_lineage_descendants
WITH RECURSIVE descendants AS (
    SELECT
        le.child_leaf_index AS leaf_index,
        le.parent_leaf_index,
        le.relationship,
        le.confidence,
        le.rationale,
        le.rubric_version,
        le.verdict_leaf_index,
        0 AS depth,
        ARRAY[le.child_leaf_index] AS path
    FROM lineage_edges le
    WHERE le.child_leaf_index = %(leaf_index)s

    UNION ALL

    SELECT
        child_le.child_leaf_index AS leaf_index,
        child_le.parent_leaf_index,
        child_le.relationship,
        child_le.confidence,
        child_le.rationale,
        child_le.rubric_version,
        child_le.verdict_leaf_index,
        d.depth + 1 AS depth,
        d.path || child_le.child_leaf_index
    FROM lineage_edges child_le
    JOIN descendants d ON child_le.parent_leaf_index = d.leaf_index
    WHERE d.depth < 64
      AND NOT (child_le.child_leaf_index = ANY(d.path))
)
SELECT
    d.leaf_index,
    d.parent_leaf_index,
    d.relationship,
    d.confidence,
    d.rationale,
    d.rubric_version,
    d.verdict_leaf_index,
    d.depth,
    e.raw_json,
    (
        SELECT COUNT(*)::BIGINT
        FROM lineage_edges c
        WHERE c.parent_leaf_index = d.leaf_index
    ) AS children_count
FROM descendants d
JOIN log_entries e ON e.leaf_index = d.leaf_index
ORDER BY d.depth ASC, d.leaf_index ASC;
