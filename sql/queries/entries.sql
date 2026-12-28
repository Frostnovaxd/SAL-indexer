-- name: get_sync_state
SELECT last_indexed_leaf, last_checkpoint_size, last_checkpoint_root, last_checkpoint_origin, updated_at
FROM sync_state
WHERE id = 1;

-- name: update_sync_state
UPDATE sync_state
SET last_indexed_leaf = %(last_indexed_leaf)s,
    last_checkpoint_size = %(last_checkpoint_size)s,
    last_checkpoint_root = COALESCE(%(last_checkpoint_root)s, last_checkpoint_root),
    last_checkpoint_origin = COALESCE(%(last_checkpoint_origin)s, last_checkpoint_origin),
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
    COALESCE(
        idx.domain_profile,
        e.raw_json->'domain_profile'->>'profile_type',
        e.raw_json->'domain_profile'->>'type'
    ) AS domain_profile,
    le.parent_leaf_index,
    le.relationship,
    le.confidence,
    le.rationale,
    le.rubric_version,
    le.verdict_leaf_index,
    mo.latest_update_leaf_index AS metadata_update_leaf_index,
    mo.updated_project,
    mo.updated_identity_proofs,
    (
        SELECT COUNT(*)::BIGINT
        FROM lineage_edges c
        WHERE c.parent_leaf_index = e.leaf_index
    ) AS children_count
FROM log_entries e
LEFT JOIN index_v1_bge_m3 idx ON idx.leaf_index = e.leaf_index
LEFT JOIN lineage_edges le ON le.child_leaf_index = e.leaf_index
LEFT JOIN metadata_overlays mo ON mo.target_leaf_index = e.leaf_index
WHERE e.leaf_index = %(leaf_index)s;

-- name: upsert_metadata_overlay
INSERT INTO metadata_overlays (
    target_leaf_index,
    latest_update_leaf_index,
    updated_project,
    updated_identity_proofs,
    applied_at
)
VALUES (
    %(target_leaf_index)s,
    %(latest_update_leaf_index)s,
    %(updated_project)s::jsonb,
    %(updated_identity_proofs)s::jsonb,
    NOW()
)
ON CONFLICT (target_leaf_index) DO UPDATE
SET latest_update_leaf_index = GREATEST(metadata_overlays.latest_update_leaf_index, EXCLUDED.latest_update_leaf_index),
    updated_project = metadata_overlays.updated_project || EXCLUDED.updated_project,
    updated_identity_proofs = COALESCE(EXCLUDED.updated_identity_proofs, metadata_overlays.updated_identity_proofs),
    applied_at = NOW();

-- name: get_metadata_overlay
SELECT target_leaf_index, latest_update_leaf_index, updated_project, updated_identity_proofs, applied_at
FROM metadata_overlays
WHERE target_leaf_index = %(target_leaf_index)s;

-- name: get_submissions_missing_verified_urls
SELECT
    e.leaf_index,
    e.raw_json,
    mo.updated_project,
    mo.updated_identity_proofs
FROM log_entries e
LEFT JOIN metadata_overlays mo ON mo.target_leaf_index = e.leaf_index
WHERE e.event_type = 'SUBMISSION'
  AND NOT EXISTS (
      SELECT 1
      FROM verified_urls vu
      WHERE vu.leaf_index = e.leaf_index
  )
ORDER BY e.leaf_index ASC
LIMIT %(limit)s;

-- name: get_submissions_missing_verdicts
SELECT
    e.leaf_index,
    e.raw_json,
    idx.embedding::text AS embedding_text
FROM log_entries e
LEFT JOIN index_v1_bge_m3 idx ON idx.leaf_index = e.leaf_index
WHERE e.event_type = 'SUBMISSION'
  AND NOT EXISTS (
      SELECT 1
      FROM lineage_edges le
      WHERE le.child_leaf_index = e.leaf_index
  )
ORDER BY e.leaf_index ASC
LIMIT %(limit)s;

-- name: upsert_pending_verdict
INSERT INTO pending_verdicts (submission_leaf_index, signed_payload, attempts, last_error, updated_at)
VALUES (%(submission_leaf_index)s, %(signed_payload)s::jsonb, %(attempts)s, %(last_error)s, NOW())
ON CONFLICT (submission_leaf_index) DO UPDATE
SET signed_payload = EXCLUDED.signed_payload,
    attempts = pending_verdicts.attempts + 1,
    last_error = EXCLUDED.last_error,
    updated_at = NOW();

-- name: get_pending_verdicts
SELECT submission_leaf_index, signed_payload, attempts, last_error, updated_at
FROM pending_verdicts
ORDER BY submission_leaf_index ASC
LIMIT %(limit)s;

-- name: get_unlogged_verdicts
SELECT
    le.child_leaf_index AS submission_leaf_index,
    le.parent_leaf_index,
    le.relationship,
    le.confidence,
    le.rationale,
    le.rubric_version,
    pv.signed_payload
FROM lineage_edges le
LEFT JOIN pending_verdicts pv ON pv.submission_leaf_index = le.child_leaf_index
WHERE le.verdict_leaf_index IS NULL
ORDER BY le.child_leaf_index ASC
LIMIT %(limit)s;

-- name: set_verdict_leaf_index
UPDATE lineage_edges
SET verdict_leaf_index = %(verdict_leaf_index)s,
    updated_at = NOW()
WHERE child_leaf_index = %(child_leaf_index)s;

-- name: delete_pending_verdict
DELETE FROM pending_verdicts
WHERE submission_leaf_index = %(submission_leaf_index)s;
