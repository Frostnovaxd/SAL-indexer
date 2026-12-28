# SAL-indexer

Open-source semantic indexing, lineage graph, AI judging, and bidirectional backlink verification engine for **SAL (Software Authenticity Ledger)**.

## Architecture

`SAL-indexer` runs alongside any C2SP `tlog-tiles` compliant **`SAL-log`** server and maintains a PostgreSQL 17 + `pgvector` read model:

1. **tlog-tiles Tailer (`tailer.py`)** — Polls `/checkpoint` and fetches new entry bundles (`/tile/entries/...`), storing immutable raw `SUBMISSION`, `VERDICT`, `DISPUTE`, and `DISPUTE_RESOLUTION` events in `log_entries`.
2. **Semantic Embedder (`embedder.py`)** — Generates 1,024-dimensional unit-normalized dense embeddings with **`BAAI/bge-m3`** strictly over each submission's descriptive fields (`claims.target_user`, `claims.problem_statement`, `claims.functional_claims`, and `domain_profile`), indexed in `index_v1_bge_m3` with an HNSW cosine index.
3. **Async AI Judge (`judge.py`)** — For each new `SUBMISSION`, retrieves the top-K (`k=5`) semantically closest *prior* submissions (`leaf_index < current_leaf_index`), evaluates them against `rubrics/rubric-v0.1.md` via any OpenAI-compatible `/v1/chat/completions` endpoint, and emits a `ROOT`, `EVOLUTION`, or `PORT_OR_REBUILD` verdict.
4. **Bidirectional Backlink Verifier (`backlink.py`)** — Asynchronously inspects `project.canonical_urls` (and `project.url`) for either an inline backlink to the entry's SAL URL or a matching `/.well-known/sal.txt` declaration, recording verification status in `verified_urls`.
5. **Dynamic Lineage Graph (`graph.py`)** — Resolves node types dynamically (`Root` when `parent_leaf_index IS NULL`, `Branch` when it has a parent and at least one child, `Leaf` when terminal) and cleanly re-parents entries in `lineage_edges` when an `UPHELD` `DISPUTE_RESOLUTION` arrives—without ever mutating `log_entries`.
6. **FastAPI Read API (`api.py`)** — Exposes semantic search, entry lookup, and recursive ancestry/descendant graph endpoints for `SAL-mcp` and web portals.

All SQL lives in plain static files under [`sql/schema.sql`](sql/schema.sql) and [`sql/queries/`](sql/queries/), executed directly via `psycopg` (v3).

---

## Quick Start (Local Development)

Copy the example environment file and configure your upstream `SAL-log` URL:

```bash
cp .env.example .env
```

Start PostgreSQL (`pgvector/pgvector:pg17`), the Read API, and the background worker:

```bash
docker compose up --build
```

With `docker-compose.override.yml` applied automatically on local machines:
- **Read API:** `http://localhost:8082`
- **PostgreSQL:** `localhost:5432`

### Pointing at Any Live `SAL-log` Instance

Set `SAL_LOG_URL` in `.env` (or your container environment) to the base URL of any live `SAL-log` instance that serves `/checkpoint` and `/tile/entries/...`. Public reference endpoints:

- **Transparency Log (`SAL-log`):** `https://sal-log.arflabs.dev`
- **Read API (`SAL-indexer`):** `https://sal-api.arflabs.dev`
- **Web Explorer:** `https://sal.arflabs.dev`

```bash
SAL_LOG_URL=https://sal-log.arflabs.dev
SAL_SITE_URL=https://sal.arflabs.dev
SAL_CORS_ORIGINS=https://sal.arflabs.dev,http://localhost:5173
```

The worker tracks its progress in the `sync_state` table (`last_indexed_leaf`, `last_checkpoint_size`, `last_checkpoint_origin`) and resumes cleanly across restarts. If `SAL_LOG_ORIGIN` is set (or if a previously synced origin changes or the remote `tree_size` shrinks), the worker logs an explicit error instead of silently skipping or corrupting local state.

---

## AI Judge Modes: `dry-run` vs. `live`

Configure the judge via environment variables:

| Variable | Description | Default |
|---|---|---|
| `SAL_JUDGE_ENABLED` | Enable or disable AI judging on new submissions | `true` |
| `SAL_JUDGE_MODE` | `dry-run` or `live` | `dry-run` |
| `SAL_JUDGE_API_URL` | OpenAI-compatible base URL or full `/chat/completions` URL | `https://api.openai.com/v1/chat/completions` |
| `SAL_JUDGE_API_KEY` | Bearer API key for the LLM endpoint | *(empty)* |
| `SAL_JUDGE_MODEL` | Primary model identifier (e.g., `gpt-4o-mini`, `gemini-3.5-flash-lite`, `gemini-helium`) | `gpt-4o-mini` |
| `SAL_JUDGE_FALLBACK_MODELS` | Optional comma-separated fallback models tried in order on timeout, `429`, or `5xx` | *(empty)* |
| `SAL_JUDGE_REASONING_EFFORT` | Optional reasoning effort (`minimal`, `low`, `medium`, `high`) | *(unset)* |
| `SAL_JUDGE_MIN_SIMILARITY` | Minimum top BGE-M3 cosine similarity required before calling the LLM | `0.55` |
| `SAL_JUDGE_TIMEOUT_SECONDS` | Per-attempt HTTP read timeout in seconds for the judge LLM endpoint | `45` |
| `SAL_JUDGE_PRIVATE_KEY_B64` | Base64-encoded 32-byte Ed25519 private key seed (`live` mode only) | *(empty)* |

- **Google Gemini (OpenAI-Compatible Endpoint):** Point `SAL_JUDGE_API_URL` at `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions` (or the base URL `https://generativelanguage.googleapis.com/v1beta/openai` — `/chat/completions` is normalized automatically) and set `SAL_JUDGE_MODEL` to `gemini-3.5-flash-lite` or `gemini-helium`, with your Gemini API key in `SAL_JUDGE_API_KEY`.
- **BGE-M3 Similarity Pre-Filter:** When no prior submissions exist or the highest `pgvector` cosine similarity is below `SAL_JUDGE_MIN_SIMILARITY` (default `0.55`), the worker skips the external LLM call and records a local `ROOT` verdict (`judge_model="bge-m3-prefilter"`).
- **Dry-Run Mode (`SAL_JUDGE_MODE=dry-run`):** Evaluates new `SUBMISSION` entries and stores the resulting verdict directly in local `lineage_edges` without writing back to `SAL-log`. Ideal for local development, rubric tuning, and read-only mirrors.
- **Live Mode (`SAL_JUDGE_MODE=live`):** Signs each produced `VERDICT` payload with the judge's Ed25519 private key (`SAL_JUDGE_PRIVATE_KEY_B64`) and `POST`s it to `{SAL_LOG_URL}{SAL_LOG_SUBMIT_PATH}` (default `/v1/submit`, optionally passing `Authorization: Bearer <SAL_LOG_AUTH_TOKEN>`). Completed verdicts are also cached locally in `pending_verdicts` if the log POST fails so retries never re-invoke the LLM. Once accepted by `SAL-log`, the tailer ingests the canonical `VERDICT` leaf and updates `lineage_edges`.

---

## Production Deployment

`docker-compose.yml` is designed to run behind any reverse proxy or container orchestrator (Traefik, Caddy, Nginx, Docker Swarm, PaaS platforms, etc.):
- Uses `expose: ["8000"]` on `indexer` with no hardcoded host `ports:`.
- Sets `restart: unless-stopped` and capped JSON log rotation (`max-size: 10m`, `max-file: 3`) on all services.
- Enforces configurable memory limits (`SAL_INDEXER_MEM_LIMIT=4g`, `SAL_WORKER_MEM_LIMIT=4g` by default, sized for `BAAI/bge-m3` on CPU).
- Enforces API request guardrails (`max_body_size=65536` bytes returning HTTP `413`, `q` max length `1000`, `limit` capped at `50`) and streaming response caps (`SAL_BACKLINK_MAX_RESPONSE_BYTES=524288`) on outbound backlink checks.
- Persists PostgreSQL data in the `sal_indexer_pgdata` volume.
- Mounts `sal_hf_cache:/root/.cache/huggingface` on both `indexer` and `worker` so `BAAI/bge-m3` weights are cached across redeploys. Both services preload the model from local cache first (`local_files_only=True`) and fall back to downloading only if missing; once cached, you can optionally set `HF_HUB_OFFLINE=1` to disable all outbound Hugging Face network checks.
- Supports append-only `METADATA_UPDATE` overlays (verified against the original `SUBMISSION` signer's Ed25519 public key) and automatically backfills any submissions missing `verified_urls` or `lineage_edges` on worker startup and periodically thereafter.
- Automatically constructs `SAL_DATABASE_URL` from `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB` unless `SAL_DATABASE_URL` is explicitly set.
- Deploy with `docker compose -f docker-compose.yml up -d` (excluding `docker-compose.override.yml`) and route external traffic to the `indexer` service on port `8000`.

### Optional Resend Alerts

To receive throttled email alerts (at most once per error class every 30 minutes) if the background worker repeatedly fails or stalls, set all three environment variables:

```bash
RESEND_API_KEY=re_...
SAL_ALERT_FROM=alerts@yourdomain.com
SAL_ALERT_TO=ops@yourdomain.com
```

Alerts are disabled automatically if any of these three variables is unset.

### Resetting After an Upstream Merkle Tree Wipe

If the upstream `SAL-log` tree is wiped or re-initialized with a new origin or smaller `tree_size`, reset the indexer database before restarting so it re-indexes from leaf `0`:

```bash
# Option A: Truncate tables in-place (keeps Postgres volume & extensions)
docker compose exec db psql -U sal -d sal_indexer -c "
  TRUNCATE log_entries, index_v1_bge_m3, lineage_edges, verified_urls, metadata_overlays, pending_verdicts CASCADE;
  UPDATE sync_state SET last_indexed_leaf = -1, last_checkpoint_size = 0, last_checkpoint_root = NULL, last_checkpoint_origin = NULL WHERE id = 1;
"

# Option B: Wipe the Postgres volume completely
docker compose down
docker volume rm <project>_sal_indexer_pgdata
docker compose up -d
```

---

## Read API Reference

### `GET /healthz`
Returns database connectivity, sync progress, and the active embedding model.

```bash
curl http://localhost:8082/healthz
```

### `GET /v1/stats`
Returns aggregate ledger and index counts (`total_submissions`, `roots`, `branches`, `leaves`, `verified_projects`, `pending_verdicts`, `last_indexed_leaf`, `log_tree_size`, `embedding_model`). `log_tree_size` is cached briefly to avoid hammering `SAL-log`.

```bash
curl http://localhost:8082/v1/stats
```

### `GET /v1/entries`
Paginated browse over indexed `SUBMISSION` entries without invoking `BAAI/bge-m3`.
Supports `limit` (`1`–`100`, default `20`), `offset` (`>= 0`, default `0`), `sort` (`newest` | `oldest` | `most_children`), `domain`, `node_type` (`Root` | `Branch` | `Leaf`), and `verified` (`true` | `false`).

```bash
curl "http://localhost:8082/v1/entries?limit=20&offset=0&sort=newest&verified=true"
```

### `GET /v1/search`
Embeds `q` (max 1,000 chars) with `BAAI/bge-m3` and returns the closest matching submissions (max `limit=50`) with cosine similarity scores, dynamic node types (`Root` / `Branch` / `Leaf`), effective overlaid `project` metadata, and verified canonical URLs.

```bash
curl "http://localhost:8082/v1/search?q=tamper-evident+software+authenticity+ledger&limit=10"

# Filter by domain_profile
curl "http://localhost:8082/v1/search?q=transparency+log&domain=general_software&limit=5"
```

### `GET /v1/entry/{leaf_index}`
Returns the effective manifest (with active `METADATA_UPDATE` overlays applied), current verdict, dynamic node type, parent leaf index, children count, `metadata_update_leaf_index`, and `verified_urls`.

```bash
curl http://localhost:8082/v1/entry/0
```

### `GET /v1/entry/{leaf_index}/lineage`
Returns `{ entry, ancestors, children }` for a `SUBMISSION` leaf (`404` for missing or non-`SUBMISSION` leaves), with cycle-safe upstream `ancestors` in `Root -> Parent` order and direct `children`.

```bash
curl http://localhost:8082/v1/entry/1/lineage
```

### `GET /v1/lineage/{leaf_index}`
Returns the full upstream ancestry chain to `Root` and the nested downstream descendants tree.

```bash
curl http://localhost:8082/v1/lineage/1
```

### `GET /v1/badge/{leaf_index}.svg`
Returns a Shields-style `flat` SVG badge reflecting judge and indexing state (`Root · Indexed`, `Branch · #<parent>`, `Leaf · #<parent>`, `Pending`, or `Not Found` with HTTP `404`), with strict SVG security headers (`X-Content-Type-Options: nosniff`, `Content-Security-Policy: default-src 'none'; ...`) and inline rendering.

```bash
curl -i http://localhost:8082/v1/badge/0.svg
```

---

## Local Python Development & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

All public SAL repositories (`SAL-spec`, `SAL-log`, `SAL-indexer`, `SAL-cli`, `SAL-mcp`, `SAL-web`) are licensed under the **Apache License, Version 2.0** (`Apache-2.0`). See [LICENSE](LICENSE).
