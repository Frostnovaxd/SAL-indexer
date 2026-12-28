"""Helpers for SAL METADATA_UPDATE overlays, signer verification, and domain_profile fallbacks."""

from __future__ import annotations

from typing import Any

ALLOWED_PROJECT_UPDATE_FIELDS = frozenset(
    {"version", "homepage_url", "repository_url", "canonical_urls", "license"}
)


def normalize_public_key(public_key: Any) -> str | None:
    """Normalize an Ed25519 public key string by stripping whitespace and optional 'ed25519:' prefix."""
    if not isinstance(public_key, str):
        return None
    cleaned = public_key.strip()
    if not cleaned:
        return None
    if cleaned.lower().startswith("ed25519:"):
        cleaned = cleaned[len("ed25519:") :].strip()
    return cleaned or None


def extract_signer_public_key(event: dict[str, Any]) -> str | None:
    """Extract and normalize `signer.public_key` from a SAL event."""
    signer = event.get("signer")
    if not isinstance(signer, dict):
        return None
    return normalize_public_key(signer.get("public_key"))


def extract_allowed_project_updates(updated_project: Any) -> dict[str, Any]:
    """Return only spec-permitted mutable project fields from `updated_project`."""
    if not isinstance(updated_project, dict):
        return {}
    return {
        k: v
        for k, v in updated_project.items()
        if k in ALLOWED_PROJECT_UPDATE_FIELDS and v is not None
    }


def merge_manifest_overlay(
    raw_json: dict[str, Any],
    updated_project: dict[str, Any] | None = None,
    updated_identity_proofs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a shallow-merged copy of `raw_json` with active METADATA_UPDATE overlays applied.

    Never mutates `raw_json` in place.
    """
    merged = dict(raw_json)
    allowed_project = extract_allowed_project_updates(updated_project)
    if allowed_project:
        base_project = merged.get("project")
        effective_project = dict(base_project) if isinstance(base_project, dict) else {}
        effective_project.update(allowed_project)
        merged["project"] = effective_project

    if isinstance(updated_identity_proofs, list) and updated_identity_proofs:
        base_signer = merged.get("signer")
        effective_signer = dict(base_signer) if isinstance(base_signer, dict) else {}
        effective_signer["identity_proofs"] = list(updated_identity_proofs)
        merged["signer"] = effective_signer

    return merged


def resolve_domain_profile(
    raw_json: dict[str, Any] | None,
    stored_domain_profile: str | None = None,
) -> str | None:
    """Resolve a manifest's domain_profile string with v0.1 / v0.1.1+ fallbacks."""
    if isinstance(stored_domain_profile, str) and stored_domain_profile.strip():
        return stored_domain_profile.strip()
    if not isinstance(raw_json, dict):
        return None
    dp = raw_json.get("domain_profile")
    if isinstance(dp, str) and dp.strip():
        return dp.strip()
    if isinstance(dp, dict):
        val = dp.get("profile_type") or dp.get("type") or dp.get("primary") or dp.get("category")
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None
