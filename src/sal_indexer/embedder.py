"""BGE-M3 embedding wrapper (1,024-dim normalized dense vectors) and manifest text extractor."""

from __future__ import annotations

import hashlib
import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 1024


def extract_indexable_text(manifest: dict[str, Any]) -> tuple[str, str | None]:
    """Extract strictly the descriptive fields for semantic indexing.

    Indexed fields:
        - claims.target_user
        - claims.problem_statement
        - claims.functional_claims
        - domain_profile

    Returns:
        (indexed_text, normalized_domain_profile)
    """
    claims = manifest.get("claims")
    if not isinstance(claims, dict):
        claims = {}

    parts: list[str] = []

    domain_profile_raw = manifest.get("domain_profile")
    domain_profile: str | None = None
    if isinstance(domain_profile_raw, str) and domain_profile_raw.strip():
        domain_profile = domain_profile_raw.strip()
        parts.append(f"Domain Profile: {domain_profile}")
    elif isinstance(domain_profile_raw, dict):
        primary = (
            domain_profile_raw.get("profile_type")
            or domain_profile_raw.get("primary")
            or domain_profile_raw.get("category")
        )
        if isinstance(primary, str) and primary.strip():
            domain_profile = primary.strip()
        flat_vals: list[str] = []
        for k, v in domain_profile_raw.items():
            if not v:
                continue
            if isinstance(v, list):
                joined = ", ".join(str(item).strip() for item in v if str(item).strip())
                if joined:
                    flat_vals.append(f"{k}: {joined}")
            else:
                flat_vals.append(f"{k}: {v}")
        if flat_vals:
            parts.append("Domain Profile: " + "; ".join(flat_vals))
    elif isinstance(domain_profile_raw, list):
        cleaned = [str(item).strip() for item in domain_profile_raw if str(item).strip()]
        if cleaned:
            domain_profile = cleaned[0]
            parts.append("Domain Profile: " + ", ".join(cleaned))

    taxonomy = manifest.get("taxonomy")
    if isinstance(taxonomy, dict):
        tax_domain = taxonomy.get("domain")
        if isinstance(tax_domain, str) and tax_domain.strip():
            if domain_profile is None:
                domain_profile = tax_domain.strip()
            parts.append(f"Taxonomy Domain: {tax_domain.strip()}")

    target_user = claims.get("target_user")
    if isinstance(target_user, str) and target_user.strip():
        parts.append(f"Target User: {target_user.strip()}")

    problem_statement = claims.get("problem_statement")
    if isinstance(problem_statement, str) and problem_statement.strip():
        parts.append(f"Problem Statement: {problem_statement.strip()}")

    functional_claims = claims.get("functional_claims")
    if isinstance(functional_claims, list):
        cleaned_claims = [str(c).strip() for c in functional_claims if str(c).strip()]
        if cleaned_claims:
            parts.append("Functional Claims:\n- " + "\n- ".join(cleaned_claims))
    elif isinstance(functional_claims, str) and functional_claims.strip():
        parts.append(f"Functional Claims: {functional_claims.strip()}")

    return "\n".join(parts).strip(), domain_profile


def _mock_embed(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """Generate a deterministic, unit-normalized 1024-dim vector without loading model weights."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values: list[float] = []
    # Expand deterministically across 1024 dimensions
    block = digest
    counter = 0
    while len(values) < dim:
        for b in block:
            values.append((b / 127.5) - 1.0)
            if len(values) == dim:
                break
        counter += 1
        block = hashlib.sha256(digest + counter.to_bytes(4, "big")).digest()

    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


class BGEM3Embedder:
    """Lazy-loading wrapper around sentence-transformers `BAAI/bge-m3`."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        mock: bool = False,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.mock = mock
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                )
                logger.info("Loaded %s from local Hugging Face cache.", self.model_name)
            except Exception as exc:
                logger.info(
                    "Model %s not found in local cache (%s); downloading from Hugging Face.",
                    self.model_name,
                    type(exc).__name__,
                )
                self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def preload(self) -> None:
        """Eagerly load the embedding model during startup (no-op in mock mode)."""
        if not self.mock:
            self._get_model()

    def embed_text(self, text: str) -> list[float]:
        """Embed a single text string into a normalized 1,024-dim float vector."""
        if self.mock:
            return _mock_embed(text, EMBEDDING_DIM)

        model = self._get_model()
        vec = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        result = [float(x) for x in vec.tolist()]
        if len(result) != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM}-dim embedding from {self.model_name}, got {len(result)}"
            )
        return result

    def embed_manifest(self, manifest: dict[str, Any]) -> tuple[list[float], str, str | None]:
        """Extract descriptive fields from a SUBMISSION manifest and return (vector, text, domain)."""
        indexed_text, domain_profile = extract_indexable_text(manifest)
        if not indexed_text:
            raise ValueError("Manifest contains no indexable descriptive claims.")
        return self.embed_text(indexed_text), indexed_text, domain_profile
