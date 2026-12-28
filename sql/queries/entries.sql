-- name: get_sync_state
SELECT last_indexed_leaf, last_checkpoint_size, last_checkpoint_root, updated_at
FROM sync_state
WHERE id = 1;

-- name: update_sync_state
UPDATE sync_state
SET last_indexed_leaf = %(last_indexed_leaf)s,
    last_checkpoint_size = %(last_checkpoint_size)s,
    last_checkpoint_root = COALESCE(%(last_checkpoint_root)s, last_checkpoint_root),
    updated_at = NOW()
WHERE id = 1;

-- name: insert_log_entry
INSERT INTO log_entries (leaf_index, event_type, raw_json)
VALUES (%(leaf_index)s, %(event_type)s, %(raw_json)s::jsonb)
ON CONFLICT (leaf_index) DO NOTHING
RETURNING leaf_index;

-- name: get_log_entry
SELECT leaf_index, event_type, raw_json, ingested_at
FROM log_entries
WHERE leaf_index = %(leaf_index)s;

-- name: upsert_embedding_v1
INSERT INTO index_v1_bge_m3 (leaf_index, embedding, indexed_text, domain_profile)
VALUES (%(leaf_index)s, %(embedding)s::vector, %(indexed_text)s, %(domain_profile)s)
ON CONFLICT (leaf_index) DO UPDATE
SET embedding = EXCLUDED.embedding,
    indexed_text = EXCLUDED.indexed_text,
    domain_profile = EXCLUDED.domain_profile,
    created_at = NOW();

-- name: upsert_verified_url
INSERT INTO verified_urls (leaf_index, url, is_verified, verification_method, last_checked_at)
VALUES (%(leaf_index)s, %(url)s, %(is_verified)s, %(verification_method)s, NOW())
ON CONFLICT (leaf_index, url) DO UPDATE
SET is_verified = EXCLUDED.is_verified,
    verification_method = EXCLUDED.verification_method,
    last_checked_at = NOW();

-- name: get_verified_urls_for_leaf
SELECT leaf_index, url, is_verified, verification_method, last_checked_at
FROM verified_urls
WHERE leaf_index = %(leaf_index)s
ORDER BY url ASC;

-- name: get_verified_urls_for_leaves
SELECT leaf_index, url, is_verified, verification_method, last_checked_at
FROM verified_urls
WHERE leaf_index = ANY(%(leaf_indices)s)
ORDER BY leaf_index ASC, url ASC;

-- name: get_entry_detail
SELECT
    e.leaf_index,
    e.event_type,
    e.raw_json,
    e.ingested_at,
    le.parent_leaf_index,
    le.relationship,
    le.confidence,
    le.rationale,
    le.rubric_version,
    le.verdict_leaf_index,
    (
        SELECT COUNT(*)::BIGINT
        FROM lineage_edges c
        WHERE c.parent_leaf_index = e.leaf_index
    ) AS children_count
FROM log_entries e
LEFT JOIN lineage_edges le ON le.child_leaf_index = e.leaf_index
WHERE e.leaf_index = %(leaf_index)s;
