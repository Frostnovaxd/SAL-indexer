"""Environment-based configuration for SAL-indexer."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "sql" / "schema.sql").is_file():
        return cwd
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / "sql" / "schema.sql").is_file():
        return source_root
    return cwd


class Settings(BaseSettings):
    """Application settings loaded from environment variables (prefixed with SAL_)."""

    model_config = SettingsConfigDict(
        env_prefix="SAL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = Field(
        default="postgresql://sal:sal@localhost:5432/sal_indexer",
        description="PostgreSQL connection string (psycopg3 format).",
    )
    sql_dir: Path = Field(
        default_factory=lambda: _default_project_root() / "sql",
        description="Directory containing schema.sql and queries/*.sql.",
    )

    # Upstream SAL-log (tlog-tiles)
    log_url: str = Field(
        default="https://sal-log.arflabs.dev",
        description="Base URL of the upstream SAL-log tlog-tiles server.",
    )
    log_origin: str = Field(
        default="",
        description="Optional expected C2SP checkpoint origin string (SAL_LOG_ORIGIN). If set, origin mismatches fail loudly.",
    )
    log_submit_path: str = Field(
        default="/v1/submit",
        description="Submission endpoint path on SAL-log for live VERDICT events (SAL_LOG_SUBMIT_PATH).",
    )
    log_auth_token: str = Field(
        default="",
        description="Optional Bearer token sent in Authorization header when POSTing to SAL-log (SAL_LOG_AUTH_TOKEN).",
    )
    site_url: str = Field(
        default="https://sal.arflabs.dev",
        description="Public web explorer URL used in docs and metadata links (SAL_SITE_URL).",
    )
    poll_interval_seconds: float = Field(
        default=10.0,
        ge=0.5,
        description="Seconds between /checkpoint polls in the background worker.",
    )

    # Embeddings (BAAI/bge-m3)
    embedding_model: str = Field(
        default="BAAI/bge-m3",
        description="SentenceTransformer model identifier.",
    )
    embedding_device: str = Field(
        default="cpu",
        description="Torch device for embeddings (e.g., cpu, cuda, mps).",
    )
    embedding_mock: bool = Field(
        default=False,
        description="Use deterministic mock 1024-dim vectors instead of loading BGE-M3.",
    )

    # AI Judge
    judge_enabled: bool = Field(
        default=True,
        description="Whether to run the AI judge on newly ingested SUBMISSION entries.",
    )
    judge_mode: Literal["dry-run", "live"] = Field(
        default="dry-run",
        description="dry-run stores verdicts locally; live signs with Ed25519 and POSTs to SAL-log.",
    )
    judge_api_url: str = Field(
        default="https://api.openai.com/v1/chat/completions",
        description="OpenAI-compatible /v1/chat/completions endpoint URL.",
    )
    judge_api_key: str = Field(
        default="",
        description="Bearer API key for the judge LLM endpoint.",
    )
    judge_model: str = Field(
        default="gpt-4o-mini",
        description="Primary model name passed to the judge LLM endpoint.",
    )
    judge_fallback_models: str = Field(
        default="",
        description="Comma-separated fallback judge model names tried in order on timeout/429/503 (SAL_JUDGE_FALLBACK_MODELS).",
    )
    judge_reasoning_effort: str = Field(
        default="",
        description="Optional reasoning_effort passed to OpenAI-compatible endpoints (e.g., minimal, low, medium, high).",
    )
    judge_min_similarity: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Minimum top BGE-M3 cosine similarity required before invoking the external LLM judge.",
    )
    judge_max_retries: int = Field(
        default=1,
        ge=0,
        le=10,
        description="Maximum retries per model with jittered exponential backoff (default 1 = 2 attempts per model).",
    )
    judge_top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of closest prior-art entries supplied to the judge.",
    )
    judge_rubric_version: str = Field(
        default="rubric-v0.1",
        description="Version tag recorded on produced verdicts.",
    )
    judge_rubric_path: Path = Field(
        default_factory=lambda: _default_project_root() / "rubrics" / "rubric-v0.1.md",
        description="Filesystem path to the runtime judging rubric markdown.",
    )
    judge_private_key_b64: str = Field(
        default="",
        description="Base64-encoded 32-byte raw Ed25519 private key seed for live verdict signing.",
    )
    judge_id: str = Field(
        default="sal-judge-default",
        description="Identifier embedded in signed VERDICT payloads.",
    )
    judge_timeout_seconds: float = Field(
        default=45.0,
        ge=5.0,
        description="Per-attempt HTTP read timeout in seconds for judge LLM requests (SAL_JUDGE_TIMEOUT_SECONDS).",
    )

    # Backlink Verifier
    backlink_enabled: bool = Field(
        default=True,
        description="Whether to verify canonical_urls / project.url backlinks.",
    )
    backlink_timeout_seconds: float = Field(
        default=10.0,
        ge=1.0,
        description="HTTP timeout for fetching canonical URLs and well-known files.",
    )
    backlink_max_response_bytes: int = Field(
        default=524_288,
        ge=1024,
        description="Maximum response bytes streamed per backlink/well-known HTTP fetch (default 512 KiB).",
    )
    backlink_skip_well_known_hosts: str = Field(
        default=(
            "github.com,gitlab.com,bitbucket.org,codeberg.org,crates.io,"
            "pypi.org,npmjs.com,www.npmjs.com,pkg.go.dev,hub.docker.com,sourceforge.net"
        ),
        description="Comma-separated shared multi-tenant hosts where /.well-known/sal.txt probes are skipped.",
    )
    public_entry_base_url: str = Field(
        default="https://sal.arflabs.dev/entry",
        description="Public base URL prefix expected in backlinks and /.well-known/sal.txt.",
    )

    # Worker Resilience & Optional Resend Alerts
    worker_max_backoff_seconds: float = Field(
        default=300.0,
        ge=5.0,
        description="Maximum exponential backoff delay in seconds after repeated worker errors.",
    )
    worker_backfill_interval_seconds: float = Field(
        default=300.0,
        ge=10.0,
        description="Seconds between periodic worker backfill passes for missing verdicts/verified URLs.",
    )
    worker_alert_failure_threshold: int = Field(
        default=3,
        ge=1,
        description="Consecutive sync failures before triggering an optional Resend alert.",
    )
    resend_api_key: str = Field(
        default="",
        validation_alias="RESEND_API_KEY",
        description="Optional Resend API key (alerts disabled when unset).",
    )
    alert_from: str = Field(
        default="",
        description="Sender email address for Resend alerts (SAL_ALERT_FROM).",
    )
    alert_to: str = Field(
        default="",
        description="Recipient email address(es), comma-separated, for Resend alerts (SAL_ALERT_TO).",
    )
    alert_cooldown_seconds: int = Field(
        default=1800,
        ge=60,
        description="Minimum seconds between alerts for the same error class (default 30 min).",
    )

    # API Server
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_max_body_size: int = Field(
        default=65_536,
        ge=1024,
        description="Maximum allowed HTTP request body size in bytes (HTTP 413 if exceeded).",
    )
    cors_origins: str = Field(
        default="https://sal.arflabs.dev,http://localhost:5173",
        description="Comma-separated list of allowed CORS origins (SAL_CORS_ORIGINS).",
    )
    log_level: str = Field(default="INFO")

    @field_validator("log_url", "site_url", "public_entry_base_url", mode="before")
    @classmethod
    def _ensure_http_scheme(cls, value: str) -> str:
        if isinstance(value, str):
            trimmed = value.strip()
            if trimmed and not trimmed.startswith(("http://", "https://")):
                return f"https://{trimmed}"
            return trimmed
        return value


def get_settings() -> Settings:
    """Return a fresh Settings instance populated from environment."""
    return Settings()
