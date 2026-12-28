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
    idx.domain_profile,
    1.0 - (idx.embedding <=> %(query_embedding)s::vector) AS similarity,
    le.parent_leaf_index,
    le.relationship,
    le.confidence,
    le.rubric_version,
    (
        SELECT COUNT(*)::BIGINT
        FROM lineage_edges c
        WHERE c.parent_leaf_index = idx.leaf_index
    ) AS children_count
FROM index_v1_bge_m3 idx
JOIN log_entries e ON e.leaf_index = idx.leaf_index
LEFT JOIN lineage_edges le ON le.child_leaf_index = idx.leaf_index
WHERE (%(domain)s::TEXT IS NULL OR idx.domain_profile = %(domain)s::TEXT)
ORDER BY idx.embedding <=> %(query_embedding)s::vector ASC
LIMIT %(limit)s;
