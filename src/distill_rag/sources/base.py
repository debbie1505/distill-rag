"""The interface every source adapter implements.

An adapter does two separate jobs:
  1. list_items: cheaply list what exists at a source (one request).
  2. fetch: slowly turn one item into a Document (one request per item,
     often rate-limited).
Keeping them apart is what makes ingestion resumable: list everything, subtract
what is already on disk, fetch only the rest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..config import SourceConfig
from ..models import Document


@dataclass(frozen=True)
class Item:
    """One fetchable thing found by list_items (not yet downloaded)."""

    source_type: str
    key: str  # source-native ID; must be stable and filename-safe
    title: str
    url: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.source_type}:{self.key}"


@dataclass
class Listing:
    """What list_items found: fetchable items, plus counts of what it skipped and why."""

    items: list[Item]
    skipped: dict[str, int] = field(default_factory=dict)  # reason -> count


class SourceError(Exception):
    """Base class for adapter errors the ingest loop knows how to handle."""


class PermanentError(SourceError):
    """This item will never work (no captions, deleted, private). Record and skip."""


class TransientError(SourceError):
    """Probably temporary (network hiccup). Retry, then record as failed."""


class BlockedError(SourceError):
    """The source is refusing us (rate limit, IP block). Stop the whole run."""


class SourceAdapter(ABC):
    type: str

    def __init__(self, proxy: Any = None) -> None:
        """`proxy` is a youtube_transcript_api ProxyConfig (or None); adapters that don't use one ignore it."""
        self.proxy = proxy

    @staticmethod
    def validate_options(options: dict[str, Any]) -> None:
        """Raise ValueError for unknown or invalid adapter options."""
        if options:
            raise ValueError(f"unknown option(s): {', '.join(sorted(options))}")

    @staticmethod
    def describe(source: SourceConfig) -> str:
        """A short human description of a source, for logs."""
        return str(source.options.get("url") or source.options)

    @abstractmethod
    def list_items(self, source: SourceConfig) -> Listing: ...

    @abstractmethod
    def fetch(self, item: Item, source: SourceConfig) -> Document: ...
