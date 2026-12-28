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
        default="https://sal.arflabs.dev",
        description="Base URL of the upstream SAL-log tlog-tiles server.",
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
        description="Model name passed to the judge LLM endpoint.",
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
        default=60.0,
        ge=5.0,
        description="HTTP timeout for judge LLM requests.",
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
    public_entry_base_url: str = Field(
        default="https://sal.arflabs.dev/entry",
        description="Public base URL prefix expected in backlinks and /.well-known/sal.txt.",
    )

    # API Server
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    @field_validator("log_url", "public_entry_base_url", mode="before")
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
