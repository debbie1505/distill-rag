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
    proxy: str = "none"  # none | webshare | url (credentials come from env vars, see proxy.py)
    proxy_locations: tuple[str, ...] = ()  # webshare only: country codes for exit IPs, e.g. ("us",)

    def __post_init__(self) -> None:
        if self.proxy not in ("none", "webshare", "url"):
            raise ValueError(f"proxy must be none, webshare or url, not {self.proxy!r}")
        if self.delay_seconds < 0 or self.max_retries < 0:
            raise ValueError("delay_seconds and max_retries can't be negative")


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


@dataclass(frozen=True)
class BoilerplateConfig:
    enabled: bool = True
    shingle_words: int = 8  # phrase length used to spot repeated text
    min_doc_fraction: float = 0.2  # "common" = appears in at least 20% of documents...
    min_docs: int = 3  # ...and in at least 3 of them
    min_run_words: int = 25  # only remove repeated stretches this long (~10 s of speech)

    def __post_init__(self) -> None:
        if self.shingle_words < 3 or self.min_docs < 2 or self.min_run_words < self.shingle_words:
            raise ValueError("need shingle_words >= 3, min_docs >= 2, min_run_words >= shingle_words")
        if not 0 < self.min_doc_fraction <= 1:
            raise ValueError("min_doc_fraction must be between 0 and 1")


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


EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class AnswerConfig:
    model: str = "claude-opus-5-5"
    effort: str = "medium"  # thinking depth: low | medium | high | xhigh | max
    top_k: int = 10  # chunks sent to the model (~10 x 200 words)
    max_tokens: int = 16000
    rewrites: int = 3  # extra search phrasings written by the model before searching; 0 = off

    def __post_init__(self) -> None:
        if self.effort not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}")
        if self.rewrites < 0:
            raise ValueError("rewrites can't be negative")
        if min(self.top_k, self.max_tokens) < 1:
            raise ValueError("top_k and max_tokens must be positive")


@dataclass(frozen=True)
class ReviewConfig:
    effort: str = "high"  # a review is one careful pass over many clips: worth more thinking
    topics: int = 12  # review topics planned from the resume
    clips_per_topic: int = 4
    max_clips: int = 40  # evidence sent with the resume (~40 x 270 tokens)
    max_tokens: int = 32000

    def __post_init__(self) -> None:
        if self.effort not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}")
        if min(self.topics, self.clips_per_topic, self.max_clips, self.max_tokens) < 1:
            raise ValueError("review settings must be positive")


@dataclass(frozen=True)
class Config:
    name: str
    slug: str  # folder name under the data dir
    topic: str
    sources: list[SourceConfig]
    ingest: IngestConfig
    path: Path
    chunking: ChunkConfig = field(default_factory=ChunkConfig)
    boilerplate: BoilerplateConfig = field(default_factory=BoilerplateConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    answer: AnswerConfig = field(default_factory=AnswerConfig)
    review: ReviewConfig = field(default_factory=ReviewConfig)


class _StrictLoader(yaml.SafeLoader):
    """A safe YAML loader that rejects duplicate keys.

    Plain YAML silently keeps the last value of a repeated key, so a config with
    `proxy: webshare` and, further down, `proxy: none` quietly runs with no proxy.
    """


def _construct_mapping(loader, node, deep=False):
    seen = {}
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ConfigError(
                f"duplicate key '{key}' (lines {seen[key] + 1} and {key_node.start_mark.line + 1}); "
                "YAML would silently use the last one, so keep only the one you mean"
            )
        seen[key] = key_node.start_mark.line
    return loader.construct_mapping(node, deep=deep)


_StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.load(path.read_text(), Loader=_StrictLoader)
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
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
    if not isinstance(raw_ingest, dict):
        raise ConfigError(f"{path}: 'ingest' must be a mapping")
    if {k for k in raw_ingest if "user" in k or "pass" in k or k.endswith("_url")}:
        raise ConfigError(f"{path}: don't put proxy credentials in the config (it's committed to git); "
                          "use environment variables, see the comments in the example config")
    unknown = set(raw_ingest) - {"delay_seconds", "max_retries", "proxy", "proxy_locations"}
    if unknown:
        raise ConfigError(f"{path}: unknown 'ingest' option(s): {', '.join(sorted(unknown))}")
    try:
        locations = raw_ingest.get("proxy_locations") or []
        if not (isinstance(locations, list) and all(isinstance(x, str) for x in locations)):
            raise ValueError("proxy_locations must be a list of country codes, e.g. [us]")
        ingest = IngestConfig(
            delay_seconds=float(raw_ingest.get("delay_seconds", IngestConfig.delay_seconds)),
            max_retries=int(raw_ingest.get("max_retries", IngestConfig.max_retries)),
            proxy=str(raw_ingest.get("proxy") or "none"),
            proxy_locations=tuple(x.lower() for x in locations),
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
    def as_bool(v):
        if isinstance(v, bool):
            return v
        raise ValueError(f"expected true or false, got {v!r}")

    boilerplate = section("boilerplate", BoilerplateConfig,
                          {"enabled": as_bool, "shingle_words": int, "min_doc_fraction": float,
                           "min_docs": int, "min_run_words": int})
    embedding = section("embedding", EmbeddingConfig,
                        {"provider": str, "model": str, "dimensions": int, "batch_size": int})
    retrieval = section("retrieval", RetrievalConfig,
                        {"top_k": int, "candidates": int, "max_per_document": int})
    answer = section("answer", AnswerConfig,
                     {"model": str, "effort": str, "top_k": int, "max_tokens": int, "rewrites": int})
    review = section("review", ReviewConfig,
                     {"effort": str, "topics": int, "clips_per_topic": int, "max_clips": int, "max_tokens": int})

    return Config(
        name=name,
        slug=_slugify(str(raw.get("slug") or path.stem)),
        topic=" ".join(str(raw.get("topic", "")).split()),
        sources=sources,
        ingest=ingest,
        path=path,
        chunking=chunking,
        boilerplate=boilerplate,
        embedding=embedding,
        retrieval=retrieval,
        answer=answer,
        review=review,
    )
