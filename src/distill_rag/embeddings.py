"""Milestone 3a: turn text into vectors.

The pipeline talks to an `Embedder` interface, not to a provider, so swapping the
Voyage API for a local model later is a config change plus one class.

Providers:
- "voyage": Voyage AI's API (default model voyage-4-lite). No model download;
  needs VOYAGE_API_KEY. Text is sent to Voyage to be embedded.
- "hash": a crude bag-of-words hash. No network, no key, poor quality. For tests
  and for trying the pipeline offline, not for real use.
"""

from __future__ import annotations

import hashlib
import os
import re
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

from .config import EmbeddingConfig


class EmbeddingError(RuntimeError):
    """The embedding provider can't be used (missing key, bad model, API failure)."""


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale rows to unit length, so a dot product is cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class Embedder(ABC):
    def __init__(self, cfg: EmbeddingConfig) -> None:
        self.cfg = cfg
        self.tokens_used = 0

    @property
    def signature(self) -> dict:
        """Identifies the vector space; vectors from different signatures can't be mixed."""
        return {"provider": self.cfg.provider, "model": self.cfg.model, "dimensions": self.cfg.dimensions}

    @abstractmethod
    def embed_documents(self, texts: list[str], progress: Callable[[int], None] | None = None) -> np.ndarray:
        """Unit-length float32 vectors, one row per text."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """One unit-length float32 vector."""


class VoyageEmbedder(Embedder):
    MAX_TEXTS_PER_REQUEST = 1000  # Voyage's documented limit
    TOKENS_PER_REQUEST = 100_000  # stay well under the per-request token limit (1M for -lite models)

    def __init__(self, cfg: EmbeddingConfig) -> None:
        super().__init__(cfg)
        if not os.environ.get("VOYAGE_API_KEY"):
            raise EmbeddingError(
                "VOYAGE_API_KEY is not set. Create a key at https://dashboard.voyageai.com "
                "and run: export VOYAGE_API_KEY=..."
            )
        import voyageai  # imported lazily so tests and other providers don't need it

        self._errors = voyageai.error
        # The client retries rate-limit (429) and server errors with backoff.
        self._client = voyageai.Client(max_retries=6, timeout=120)

    def _embed(self, texts: list[str], input_type: str) -> np.ndarray:
        try:
            result = self._client.embed(
                texts,
                model=self.cfg.model,
                input_type=input_type,  # Voyage adds a query/document prompt; recommended for retrieval
                output_dimension=self.cfg.dimensions,
            )
        except self._errors.AuthenticationError as exc:
            raise EmbeddingError("Voyage rejected the API key (check VOYAGE_API_KEY)") from exc
        except self._errors.InvalidRequestError as exc:
            raise EmbeddingError(f"Voyage rejected the request: {exc}") from exc
        except self._errors.VoyageError as exc:
            raise EmbeddingError(f"Voyage API error after retries: {exc}") from exc
        self.tokens_used += result.total_tokens
        return normalize(np.asarray(result.embeddings, dtype=np.float32))

    def _batches(self, texts: list[str]):
        batch: list[str] = []
        tokens = 0
        for text in texts:
            estimate = int(len(text.split()) * 1.4) + 8  # rough words -> tokens
            if batch and (len(batch) >= self.cfg.batch_size or tokens + estimate > self.TOKENS_PER_REQUEST):
                yield batch
                batch, tokens = [], 0
            batch.append(text)
            tokens += estimate
        if batch:
            yield batch

    def embed_documents(self, texts, progress=None):
        if not texts:
            return np.zeros((0, self.cfg.dimensions), dtype=np.float32)
        parts, done = [], 0
        for batch in self._batches(texts):
            parts.append(self._embed(batch, "document"))
            done += len(batch)
            if progress:
                progress(done)
        return np.vstack(parts)

    def embed_query(self, text):
        return self._embed([text], "query")[0]


class HashEmbedder(Embedder):
    """Deterministic bag-of-words hashing. Offline and free, but much worse than a real model."""

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.cfg.dimensions, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "little")
            vec[h % self.cfg.dimensions] += 1.0 if (h >> 63) else -1.0
        return vec

    def embed_documents(self, texts, progress=None):
        if not texts:
            return np.zeros((0, self.cfg.dimensions), dtype=np.float32)
        out = normalize(np.vstack([self._vector(t) for t in texts]))
        if progress:
            progress(len(texts))
        return out

    def embed_query(self, text):
        return normalize(self._vector(text)[None, :])[0]


PROVIDERS: dict[str, type[Embedder]] = {"voyage": VoyageEmbedder, "hash": HashEmbedder}


def make_embedder(cfg: EmbeddingConfig) -> Embedder:
    return PROVIDERS[cfg.provider](cfg)
