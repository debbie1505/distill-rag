"""Source adapters, keyed by the `type` used in config files."""

from .base import SourceAdapter
from .youtube import YouTubeAdapter, YouTubeSearchAdapter

ADAPTERS: dict[str, type[SourceAdapter]] = {
    YouTubeAdapter.type: YouTubeAdapter,
    YouTubeSearchAdapter.type: YouTubeSearchAdapter,
}

__all__ = ["ADAPTERS", "SourceAdapter"]
