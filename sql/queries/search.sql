-- name: search_similar_prior
SELECT
    idx.leaf_index,
    e.raw_json,
    idx.indexed_text,
    idx.domain_profile,
    1.0 - (idx.embedding <=> %(query_embedding)s::vector) AS similarity
FROM index_v1_bge_m3 idx
JOIN log_entries e ON e.leaf_index = idx.leaf_index
WHERE idx.leaf_index < %(current_leaf_index)s
  AND e.event_type = 'SUBMISSION'
ORDER BY idx.embedding <=> %(query_embedding)s::vector ASC
LIMIT %(limit)s;

-- name: search_semantic
SELECT
    idx.leaf_index,
    e.event_type,
    e.raw_json,
    idx.indexed_text,
    COALESCE(
        idx.domain_profile,
        e.raw_json->'domain_profile'->>'profile_type',
        e.raw_json->'domain_profile'->>'type'
    ) AS domain_profile,
    1.0 - (idx.embedding <=> %(query_embedding)s::vector) AS similarity,
    le.parent_leaf_index,
    le.relationship,
    le.confidence,
    le.rubric_version,
    mo.latest_update_leaf_index AS metadata_update_leaf_index,
    mo.updated_project,
    mo.updated_identity_proofs,
    (
        SELECT COUNT(*)::BIGINT
        FROM lineage_edges c
        WHERE c.parent_leaf_index = idx.leaf_index
    ) AS children_count
FROM index_v1_bge_m3 idx
JOIN log_entries e ON e.leaf_index = idx.leaf_index
LEFT JOIN lineage_edges le ON le.child_leaf_index = idx.leaf_index
LEFT JOIN metadata_overlays mo ON mo.target_leaf_index = idx.leaf_index
WHERE (
    %(domain)s::TEXT IS NULL
    OR COALESCE(
        idx.domain_profile,
        e.raw_json->'domain_profile'->>'profile_type',
        e.raw_json->'domain_profile'->>'type'
    ) = %(domain)s::TEXT
)
ORDER BY idx.embedding <=> %(query_embedding)s::vector ASC
LIMIT %(limit)s;
