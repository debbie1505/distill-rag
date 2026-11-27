"""Load and validate a knowledge-base config (one YAML file per knowledge base)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """The config file is missing, malformed or names something unsupported."""


@dataclass(frozen=True)
class SourceConfig:
    type: str
    options: dict[str, Any] = field(default_factory=dict)  # adapter-specific keys (url, query, ...)


@dataclass(frozen=True)
class IngestConfig:
    delay_seconds: float = 1.5
    max_retries: int = 2


@dataclass(frozen=True)
class ChunkConfig:
    target_words: int = 200  # ~75-90 seconds of speech
    overlap_words: int = 40  # repeated at the start of the next chunk, so ideas split at a boundary survive
    span_words: int = 30  # citable sub-pieces inside a chunk (~10-15 s of speech)

    def __post_init__(self) -> None:
        if min(self.target_words, self.span_words) < 1 or self.overlap_words < 0:
            raise ValueError("chunking sizes must be positive")
        if self.overlap_words >= self.target_words:
            raise ValueError("overlap_words must be smaller than target_words")


EMBEDDING_PROVIDERS = ("voyage", "hash")  # kept in sync with embeddings.PROVIDERS


@dataclass(frozen=True)
class EmbeddingConfig:
    provider: str = "voyage"
    model: str = "voyage-4-lite"
    dimensions: int = 1024  # voyage-4 models support 256, 512, 1024, 2048
    batch_size: int = 128  # texts per API request

    def __post_init__(self) -> None:
        if self.provider not in EMBEDDING_PROVIDERS:
            raise ValueError(f"unknown provider '{self.provider}' (supported: {', '.join(EMBEDDING_PROVIDERS)})")
        if self.dimensions < 1 or self.batch_size < 1:
            raise ValueError("dimensions and batch_size must be positive")


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 8  # results returned
    candidates: int = 50  # taken from each retriever (vector, keyword) before fusing
    max_per_document: int = 2  # stop one long video from filling every slot

    def __post_init__(self) -> None:
        if min(self.top_k, self.candidates, self.max_per_document) < 1:
            raise ValueError("retrieval settings must be positive")


@dataclass(frozen=True)
class Config:
    name: str
    slug: str  # folder name under the data dir
    topic: str
    sources: list[SourceConfig]
    ingest: IngestConfig
    path: Path
    chunking: ChunkConfig = field(default_factory=ChunkConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")

    def require(mapping: dict, key: str, where: str) -> Any:
        value = mapping.get(key)
        if value in (None, "", []):
            raise ConfigError(f"{path}: missing required key '{key}' in {where}")
        return value

    name = str(require(raw, "name", "the config"))
    raw_sources = require(raw, "sources", "the config")
    if not isinstance(raw_sources, list):
        raise ConfigError(f"{path}: 'sources' must be a list")

    # Imported here so the config module stays importable without adapters.
    from .sources import ADAPTERS

    sources = []
    for i, src in enumerate(raw_sources):
        where = f"sources[{i}]"
        if not isinstance(src, dict):
            raise ConfigError(f"{path}: {where} must be a mapping")
        src_type = str(require(src, "type", where))
        if src_type not in ADAPTERS:
            known = ", ".join(sorted(ADAPTERS))
            raise ConfigError(f"{path}: {where}: unknown type '{src_type}' (supported: {known})")
        options = {k: v for k, v in src.items() if k != "type"}
        try:
            ADAPTERS[src_type].validate_options(options)
        except ValueError as exc:
            raise ConfigError(f"{path}: {where} ({src_type}): {exc}") from exc
        sources.append(SourceConfig(type=src_type, options=options))

    raw_ingest = raw.get("ingest") or {}
    try:
        ingest = IngestConfig(
            delay_seconds=float(raw_ingest.get("delay_seconds", IngestConfig.delay_seconds)),
            max_retries=int(raw_ingest.get("max_retries", IngestConfig.max_retries)),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path}: invalid 'ingest' settings: {exc}") from exc

    def section(key: str, cls, convert: dict):
        values = raw.get(key) or {}
        if not isinstance(values, dict):
            raise ConfigError(f"{path}: '{key}' must be a mapping")
        unknown = set(values) - set(convert)
        if unknown:
            raise ConfigError(f"{path}: unknown '{key}' option(s): {', '.join(sorted(unknown))}")
        try:
            return cls(**{k: convert[k](v) for k, v in values.items()})
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"{path}: invalid '{key}' settings: {exc}") from exc

    chunking = section("chunking", ChunkConfig, {"target_words": int, "overlap_words": int, "span_words": int})
    embedding = section("embedding", EmbeddingConfig,
                        {"provider": str, "model": str, "dimensions": int, "batch_size": int})
    retrieval = section("retrieval", RetrievalConfig,
                        {"top_k": int, "candidates": int, "max_per_document": int})

    return Config(
        name=name,
        slug=_slugify(str(raw.get("slug") or path.stem)),
        topic=" ".join(str(raw.get("topic", "")).split()),
        sources=sources,
        ingest=ingest,
        path=path,
        chunking=chunking,
        embedding=embedding,
        retrieval=retrieval,
    )
