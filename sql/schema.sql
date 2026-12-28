-- SAL-indexer Database Schema (PostgreSQL 17 + pgvector)

CREATE EXTENSION IF NOT EXISTS vector;

-- Tracks tlog-tiles synchronization progress
CREATE TABLE IF NOT EXISTS sync_state (
    id SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    last_indexed_leaf BIGINT NOT NULL DEFAULT -1,
    last_checkpoint_size BIGINT NOT NULL DEFAULT 0,
    last_checkpoint_root TEXT,
    last_checkpoint_origin TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE sync_state ADD COLUMN IF NOT EXISTS last_checkpoint_origin TEXT;

INSERT INTO sync_state (id, last_indexed_leaf, last_checkpoint_size)
VALUES (1, -1, 0)
ON CONFLICT (id) DO NOTHING;

-- Immutable raw log entries ingested from SAL-log (tlog-tiles)
CREATE TABLE IF NOT EXISTS log_entries (
    leaf_index BIGINT PRIMARY KEY,
    event_type TEXT NOT NULL,
    raw_json JSONB NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_log_entries_event_type
    ON log_entries (event_type);

-- Versioned embedding table for BAAI/bge-m3 (1024-dim normalized vectors)
-- Keeping the model version in the table name allows zero-downtime re-indexing.
CREATE TABLE IF NOT EXISTS index_v1_bge_m3 (
    leaf_index BIGINT PRIMARY KEY REFERENCES log_entries(leaf_index) ON DELETE CASCADE,
    embedding vector(1024) NOT NULL,
    indexed_text TEXT NOT NULL,
    domain_profile TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_index_v1_bge_m3_hnsw_cosine
    ON index_v1_bge_m3
    USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_index_v1_bge_m3_domain_profile
    ON index_v1_bge_m3 (domain_profile);

-- Lineage graph edges representing current resolved ancestry
CREATE TABLE IF NOT EXISTS lineage_edges (
    child_leaf_index BIGINT PRIMARY KEY REFERENCES log_entries(leaf_index) ON DELETE CASCADE,
    parent_leaf_index BIGINT REFERENCES log_entries(leaf_index) ON DELETE SET NULL,
    relationship TEXT NOT NULL CHECK (relationship IN ('ROOT', 'EVOLUTION', 'PORT_OR_REBUILD')),
    confidence DOUBLE PRECISION,
    rationale TEXT,
    rubric_version TEXT,
    verdict_leaf_index BIGINT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Allow recording verdict_leaf_index immediately upon POST /v1/submit before the tailer ingests the leaf
ALTER TABLE lineage_edges DROP CONSTRAINT IF EXISTS lineage_edges_verdict_leaf_index_fkey;

CREATE INDEX IF NOT EXISTS idx_lineage_edges_parent
    ON lineage_edges (parent_leaf_index);

-- Bidirectional backlink / well-known verification records per canonical URL
CREATE TABLE IF NOT EXISTS verified_urls (
    leaf_index BIGINT NOT NULL REFERENCES log_entries(leaf_index) ON DELETE CASCADE,
    url TEXT NOT NULL,
    is_verified BOOLEAN NOT NULL DEFAULT FALSE,
    verification_method TEXT CHECK (verification_method IN ('backlink', 'well_known')),
    last_checked_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (leaf_index, url)
);

CREATE INDEX IF NOT EXISTS idx_verified_urls_leaf_index
    ON verified_urls (leaf_index);

-- Append-only METADATA_UPDATE overlays (never mutates log_entries.raw_json)
CREATE TABLE IF NOT EXISTS metadata_overlays (
    target_leaf_index BIGINT PRIMARY KEY REFERENCES log_entries(leaf_index) ON DELETE CASCADE,
    latest_update_leaf_index BIGINT NOT NULL REFERENCES log_entries(leaf_index) ON DELETE CASCADE,
    updated_project JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_identity_proofs JSONB,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Queued live VERDICT payloads awaiting successful POST to SAL-log (prevents re-invoking LLM on log failure)
CREATE TABLE IF NOT EXISTS pending_verdicts (
    submission_leaf_index BIGINT PRIMARY KEY REFERENCES log_entries(leaf_index) ON DELETE CASCADE,
    signed_payload JSONB NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
