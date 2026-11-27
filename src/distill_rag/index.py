"""Milestone 3b: build and load the search index.

Files, under data/<kb>/index/:
    vectors.npy   one row per chunk, float16 (half the size of float32, no
                  noticeable loss for cosine search)
    meta.json     which embedder made the vectors, and the chunk id + content
                  hash for each row

Re-indexing after more videos arrive only embeds chunks whose text is new:
vectors are reused by content hash, so you never pay twice for the same text.
Changing the embedding model or dimensions invalidates the cache.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .chunking import Chunk, read_chunks
from .embeddings import Embedder, normalize
from .store import atomic_write_json

INDEX_SCHEMA_VERSION = 1


class IndexNotReady(RuntimeError):
    """The index is missing or out of date."""


def embedding_text(chunk: Chunk) -> str:
    # The title gives each chunk context ("...resume review..."), which helps retrieval.
    return f"{chunk.title}\n\n{chunk.text}"


def content_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def index_dir(root: Path) -> Path:
    return Path(root) / "index"


@dataclass
class BuildReport:
    chunks: int
    embedded: int
    reused: int
    tokens: int


def _load_cache(root: Path, signature: dict) -> dict[str, np.ndarray]:
    folder = index_dir(root)
    meta_path, vec_path = folder / "meta.json", folder / "vectors.npy"
    if not (meta_path.is_file() and vec_path.is_file()):
        return {}
    meta = json.loads(meta_path.read_text())
    if meta.get("embedder") != signature or meta.get("schema_version") != INDEX_SCHEMA_VERSION:
        return {}
    vectors = np.load(vec_path)
    return {h: vectors[i] for i, h in enumerate(meta["hashes"])}


def build_index(
    root: Path,
    chunks: list[Chunk],
    embedder: Embedder,
    log: Callable[[str], None] = print,
) -> BuildReport:
    texts = [embedding_text(c) for c in chunks]
    hashes = [content_hash(t) for t in texts]
    cache = _load_cache(root, embedder.signature)

    missing = [i for i, h in enumerate(hashes) if h not in cache]
    if missing:
        log(f"Embedding {len(missing):,} new chunks with {embedder.cfg.provider}/{embedder.cfg.model} ...")
        new = embedder.embed_documents(
            [texts[i] for i in missing],
            progress=lambda done: log(f"  {done:,}/{len(missing):,}"),
        )
        for row, i in enumerate(missing):
            cache[hashes[i]] = new[row]

    dims = embedder.cfg.dimensions
    vectors = np.vstack([cache[h] for h in hashes]).astype(np.float16) if chunks else np.zeros((0, dims), np.float16)

    folder = index_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / ".vectors.npy.tmp"
    with tmp.open("wb") as f:
        np.save(f, vectors)
    tmp.replace(folder / "vectors.npy")
    atomic_write_json(
        folder / "meta.json",
        {
            "schema_version": INDEX_SCHEMA_VERSION,
            "embedder": embedder.signature,
            "chunk_ids": [c.id for c in chunks],
            "hashes": hashes,
        },
    )
    return BuildReport(chunks=len(chunks), embedded=len(missing), reused=len(chunks) - len(missing),
                       tokens=embedder.tokens_used)


@dataclass
class Index:
    chunks: list[Chunk]
    vectors: np.ndarray  # float32, unit-length rows aligned with `chunks`
    embedder_signature: dict

    @classmethod
    def load(cls, root: Path) -> Index:
        folder = index_dir(root)
        meta_path, vec_path = folder / "meta.json", folder / "vectors.npy"
        if not (meta_path.is_file() and vec_path.is_file()):
            raise IndexNotReady("no index yet: run `distill index` first")
        meta = json.loads(meta_path.read_text())
        chunks = list(read_chunks(root))
        if [c.id for c in chunks] != meta["chunk_ids"] or \
                [content_hash(embedding_text(c)) for c in chunks] != meta["hashes"]:
            raise IndexNotReady("chunks changed since the index was built: run `distill index` again")
        vectors = normalize(np.load(vec_path).astype(np.float32))
        return cls(chunks=chunks, vectors=vectors, embedder_signature=meta["embedder"])
