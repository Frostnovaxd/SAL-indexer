-- name: browse_entries_count
WITH enriched AS (
    SELECT
        e.leaf_index,
        COALESCE(
            idx.domain_profile,
            e.raw_json->'domain_profile'->>'profile_type',
            e.raw_json->'domain_profile'->>'type'
        ) AS domain_profile,
        CASE
            WHEN le.parent_leaf_index IS NULL THEN 'Root'
            WHEN EXISTS (SELECT 1 FROM lineage_edges c WHERE c.parent_leaf_index = e.leaf_index) THEN 'Branch'
            ELSE 'Leaf'
        END AS node_type,
        EXISTS (
            SELECT 1 FROM verified_urls vu
            WHERE vu.leaf_index = e.leaf_index AND vu.is_verified = TRUE
        ) AS has_verified_url
    FROM log_entries e
    LEFT JOIN index_v1_bge_m3 idx ON idx.leaf_index = e.leaf_index
    LEFT JOIN lineage_edges le ON le.child_leaf_index = e.leaf_index
    WHERE e.event_type = 'SUBMISSION'
)
SELECT COUNT(*)::BIGINT AS total
FROM enriched
WHERE (%(domain)s::TEXT IS NULL OR domain_profile = %(domain)s::TEXT)
  AND (%(node_type)s::TEXT IS NULL OR node_type = %(node_type)s::TEXT)
  AND (%(verified)s::BOOLEAN IS NULL OR has_verified_url = %(verified)s::BOOLEAN);

-- name: browse_entries_newest
WITH enriched AS (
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
        le.rubric_version,
        mo.latest_update_leaf_index AS metadata_update_leaf_index,
        mo.updated_project,
        mo.updated_identity_proofs,
        (
            SELECT COUNT(*)::BIGINT
            FROM lineage_edges c
            WHERE c.parent_leaf_index = e.leaf_index
        ) AS children_count,
        EXISTS (
            SELECT 1 FROM verified_urls vu
            WHERE vu.leaf_index = e.leaf_index AND vu.is_verified = TRUE
        ) AS has_verified_url
    FROM log_entries e
    LEFT JOIN index_v1_bge_m3 idx ON idx.leaf_index = e.leaf_index
    LEFT JOIN lineage_edges le ON le.child_leaf_index = e.leaf_index
    LEFT JOIN metadata_overlays mo ON mo.target_leaf_index = e.leaf_index
    WHERE e.event_type = 'SUBMISSION'
)
SELECT
    leaf_index,
    event_type,
    raw_json,
    ingested_at,
    domain_profile,
    parent_leaf_index,
    relationship,
    confidence,
    rubric_version,
    metadata_update_leaf_index,
    updated_project,
    updated_identity_proofs,
    children_count
FROM enriched
WHERE (%(domain)s::TEXT IS NULL OR domain_profile = %(domain)s::TEXT)
  AND (
      %(node_type)s::TEXT IS NULL
      OR (
          CASE
              WHEN parent_leaf_index IS NULL THEN 'Root'
              WHEN children_count > 0 THEN 'Branch'
              ELSE 'Leaf'
          END
      ) = %(node_type)s::TEXT
  )
  AND (%(verified)s::BOOLEAN IS NULL OR has_verified_url = %(verified)s::BOOLEAN)
ORDER BY leaf_index DESC
LIMIT %(limit)s OFFSET %(offset)s;

-- name: browse_entries_oldest
WITH enriched AS (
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
        le.rubric_version,
        mo.latest_update_leaf_index AS metadata_update_leaf_index,
        mo.updated_project,
        mo.updated_identity_proofs,
        (
            SELECT COUNT(*)::BIGINT
            FROM lineage_edges c
            WHERE c.parent_leaf_index = e.leaf_index
        ) AS children_count,
        EXISTS (
            SELECT 1 FROM verified_urls vu
            WHERE vu.leaf_index = e.leaf_index AND vu.is_verified = TRUE
        ) AS has_verified_url
    FROM log_entries e
    LEFT JOIN index_v1_bge_m3 idx ON idx.leaf_index = e.leaf_index
    LEFT JOIN lineage_edges le ON le.child_leaf_index = e.leaf_index
    LEFT JOIN metadata_overlays mo ON mo.target_leaf_index = e.leaf_index
    WHERE e.event_type = 'SUBMISSION'
)
SELECT
    leaf_index,
    event_type,
    raw_json,
    ingested_at,
    domain_profile,
    parent_leaf_index,
    relationship,
    confidence,
    rubric_version,
    metadata_update_leaf_index,
    updated_project,
    updated_identity_proofs,
    children_count
FROM enriched
WHERE (%(domain)s::TEXT IS NULL OR domain_profile = %(domain)s::TEXT)
  AND (
      %(node_type)s::TEXT IS NULL
      OR (
          CASE
              WHEN parent_leaf_index IS NULL THEN 'Root'
              WHEN children_count > 0 THEN 'Branch'
              ELSE 'Leaf'
          END
      ) = %(node_type)s::TEXT
  )
  AND (%(verified)s::BOOLEAN IS NULL OR has_verified_url = %(verified)s::BOOLEAN)
ORDER BY leaf_index ASC
LIMIT %(limit)s OFFSET %(offset)s;

-- name: browse_entries_most_children
WITH enriched AS (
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
        le.rubric_version,
        mo.latest_update_leaf_index AS metadata_update_leaf_index,
        mo.updated_project,
        mo.updated_identity_proofs,
        (
            SELECT COUNT(*)::BIGINT
            FROM lineage_edges c
            WHERE c.parent_leaf_index = e.leaf_index
        ) AS children_count,
        EXISTS (
            SELECT 1 FROM verified_urls vu
            WHERE vu.leaf_index = e.leaf_index AND vu.is_verified = TRUE
        ) AS has_verified_url
    FROM log_entries e
    LEFT JOIN index_v1_bge_m3 idx ON idx.leaf_index = e.leaf_index
    LEFT JOIN lineage_edges le ON le.child_leaf_index = e.leaf_index
    LEFT JOIN metadata_overlays mo ON mo.target_leaf_index = e.leaf_index
    WHERE e.event_type = 'SUBMISSION'
)
SELECT
    leaf_index,
    event_type,
    raw_json,
    ingested_at,
    domain_profile,
    parent_leaf_index,
    relationship,
    confidence,
    rubric_version,
    metadata_update_leaf_index,
    updated_project,
    updated_identity_proofs,
    children_count
FROM enriched
WHERE (%(domain)s::TEXT IS NULL OR domain_profile = %(domain)s::TEXT)
  AND (
      %(node_type)s::TEXT IS NULL
      OR (
          CASE
              WHEN parent_leaf_index IS NULL THEN 'Root'
              WHEN children_count > 0 THEN 'Branch'
              ELSE 'Leaf'
          END
      ) = %(node_type)s::TEXT
  )
  AND (%(verified)s::BOOLEAN IS NULL OR has_verified_url = %(verified)s::BOOLEAN)
ORDER BY children_count DESC, leaf_index DESC
LIMIT %(limit)s OFFSET %(offset)s;

-- name: get_index_stats
WITH submissions AS (
    SELECT
        e.leaf_index,
        le.child_leaf_index AS has_edge,
        le.parent_leaf_index,
        EXISTS (
            SELECT 1 FROM lineage_edges c WHERE c.parent_leaf_index = e.leaf_index
        ) AS has_children,
        EXISTS (
            SELECT 1 FROM verified_urls vu
            WHERE vu.leaf_index = e.leaf_index AND vu.is_verified = TRUE
        ) AS has_verified_url,
        EXISTS (
            SELECT 1 FROM pending_verdicts pv WHERE pv.submission_leaf_index = e.leaf_index
        ) AS is_pending_post
    FROM log_entries e
    LEFT JOIN lineage_edges le ON le.child_leaf_index = e.leaf_index
    WHERE e.event_type = 'SUBMISSION'
)
SELECT
    COUNT(*)::BIGINT AS total_submissions,
    COUNT(*) FILTER (WHERE has_edge IS NOT NULL AND parent_leaf_index IS NULL)::BIGINT AS roots,
    COUNT(*) FILTER (WHERE has_edge IS NOT NULL AND parent_leaf_index IS NOT NULL AND has_children)::BIGINT AS branches,
    COUNT(*) FILTER (WHERE has_edge IS NOT NULL AND parent_leaf_index IS NOT NULL AND NOT has_children)::BIGINT AS leaves,
    COUNT(*) FILTER (WHERE has_verified_url)::BIGINT AS verified_projects,
    COUNT(*) FILTER (WHERE has_edge IS NULL OR is_pending_post)::BIGINT AS pending_verdicts
FROM submissions;
