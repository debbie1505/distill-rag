"""YouTube adapters.

- `youtube`: everything from a channel tab, playlist or single video URL.
- `youtube_search`: the top results for one or more search queries across all
  creators, filtered on metadata *before* any transcript is downloaded, and capped.

Both produce documents with source_type "youtube", so a video found by both a
channel source and a search source is stored (and downloaded) only once.

This is the only module that knows a YouTube location is a number of seconds.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable, Protocol

import requests
import yt_dlp
from youtube_transcript_api import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    InvalidVideoId,
    IpBlocked,
    NoTranscriptFound,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeTranscriptApi,
)

from ..config import SourceConfig
from ..models import Document, Segment, build_label, build_link, make_id
from .base import BlockedError, Item, Listing, PermanentError, SourceAdapter, TransientError

TYPE = "youtube"
LABEL_STYLE = "timestamp"

# The video will never yield a transcript, so retrying is pointless.
_PERMANENT = (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    VideoUnplayable,
    AgeRestricted,
    InvalidVideoId,
    PoTokenRequired,
)

# yt-dlp `availability` values we can't fetch without signing in or paying.
_UNAVAILABLE = {
    "subscriber_only": "members-only",
    "premium_only": "YouTube Premium only",
    "needs_auth": "requires sign-in",
}

_FLAT_OPTS = {"extract_flat": "in_playlist", "quiet": True, "no_warnings": True, "skip_download": True}


# (connect, read) seconds. The transcript library sets no timeout, so a proxy
# connection that goes silent would otherwise hang the whole run forever
# (this happened: 52 minutes stuck on one request).
REQUEST_TIMEOUT = (15, 60)


class TimeoutSession(requests.Session):
    """A requests Session that applies a default timeout to every request."""

    def __init__(self, timeout=REQUEST_TIMEOUT) -> None:
        super().__init__()
        self.timeout = timeout

    def request(self, *args, **kwargs):
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = self.timeout
        return super().request(*args, **kwargs)


class Snippet(Protocol):
    text: str
    start: float


def video_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def link_template(video_id: str) -> str:
    return video_url(video_id) + "&t={position}s"


def to_document(
    item: Item,
    snippets: Iterable[Snippet],
    *,
    language: str,
    is_generated: bool,
) -> Document:
    """Convert raw caption snippets into the shared format (pure: no network)."""
    template = link_template(item.key)
    segments = []
    for snip in snippets:
        text = " ".join(snip.text.split())  # captions contain newlines and runs of spaces
        if not text:
            continue
        position = round(float(snip.start), 2)
        segments.append(
            Segment(
                text=text,
                link=build_link(template, position),
                label=build_label(LABEL_STYLE, position),
                position=position,
            )
        )
    return Document(
        id=make_id(TYPE, item.key),
        source_type=TYPE,
        url=video_url(item.key),
        title=item.title,
        author=item.metadata.get("channel") or "",
        segments=segments,
        metadata={
            **item.metadata,
            "language": language,
            "auto_generated_captions": is_generated,
        },
        link_template=template,
        label_style=LABEL_STYLE,
    )


def _extract(url: str) -> dict[str, Any]:
    try:
        with yt_dlp.YoutubeDL(_FLAT_OPTS) as ydl:
            return ydl.extract_info(url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        raise TransientError(f"could not list {url}: {exc}") from exc


def _unavailable_reason(entry: dict[str, Any]) -> str | None:
    if entry.get("live_status") in ("is_upcoming", "is_live"):
        return "live or upcoming"
    return _UNAVAILABLE.get(entry.get("availability") or "")


def _to_item(entry: dict[str, Any], default_channel: str = "") -> Item:
    video_id = entry["id"]
    return Item(
        source_type=TYPE,
        key=video_id,
        title=entry.get("title") or video_id,
        url=video_url(video_id),
        metadata={
            "channel": entry.get("channel") or entry.get("uploader") or default_channel,
            "channel_id": entry.get("channel_id"),
            "duration_seconds": entry.get("duration"),
            "view_count": entry.get("view_count"),
            "published": _published(entry),
        },
    )


def _published(entry: dict[str, Any]) -> str | None:
    ts = entry.get("timestamp") or entry.get("release_timestamp")
    if ts:
        return datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()
    raw = entry.get("upload_date")  # YYYYMMDD
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}" if raw else None


def _check_languages(options: dict[str, Any]) -> None:
    langs = options.get("languages", ["en"])
    if not (isinstance(langs, list) and langs and all(isinstance(x, str) for x in langs)):
        raise ValueError("'languages' must be a non-empty list of language codes, e.g. [en]")


def _check_positive(options: dict[str, Any], key: str, kind=int, maximum=None) -> None:
    value = options.get(key)
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float) if kind is float else int) or value <= 0:
        raise ValueError(f"'{key}' must be a positive {'number' if kind is float else 'integer'}")
    if maximum is not None and value > maximum:
        raise ValueError(f"'{key}' must be at most {maximum}")


def _check_unknown(options: dict[str, Any], allowed: set[str], type_name: str) -> None:
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"unknown option(s) for {type_name}: {', '.join(sorted(unknown))}")


class YouTubeAdapter(SourceAdapter):
    """Every video at a channel tab, playlist or single-video URL."""

    type = TYPE

    def __init__(self, proxy=None) -> None:
        super().__init__(proxy)
        # One client reuses its HTTP session across fetches. With a proxy, only these
        # transcript requests go through it; listing stays on the normal connection.
        self._api = YouTubeTranscriptApi(proxy_config=proxy, http_client=TimeoutSession())

    @staticmethod
    def validate_options(options: dict[str, Any]) -> None:
        _check_unknown(options, {"url", "languages", "limit"}, TYPE)
        if not isinstance(options.get("url"), str) or not options["url"]:
            raise ValueError("missing required key 'url'")
        _check_languages(options)
        _check_positive(options, "limit")

    @staticmethod
    def describe(source: SourceConfig) -> str:
        return source.options["url"]

    def list_items(self, source: SourceConfig) -> Listing:
        url = source.options["url"]
        info = _extract(url)
        channel = info.get("channel") or info.get("uploader") or ""
        if info.get("_type") != "playlist":  # a single video URL
            entries = [info]
        else:
            entries = list(info.get("entries") or [])
            # A bare channel URL lists its tabs (Videos, Shorts, Live) as nested playlists.
            if entries and all(e.get("_type") == "playlist" for e in entries):
                raise ValueError(
                    f"{url} lists channel tabs, not videos; point the config at a tab such as .../videos"
                )

        items: list[Item] = []
        skipped: dict[str, int] = {}
        for entry in entries:
            if not entry.get("id"):
                continue
            reason = _unavailable_reason(entry)
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            items.append(_to_item(entry, channel))
        limit = source.options.get("limit")
        return Listing(items=items[:limit] if limit else items, skipped=skipped)

    def fetch(self, item: Item, source: SourceConfig) -> Document:
        languages = source.options.get("languages", ["en"])
        try:
            transcript = self._api.fetch(item.key, languages=languages)
        except (IpBlocked, RequestBlocked) as exc:
            raise BlockedError("YouTube is blocking transcript requests from this IP") from exc
        except _PERMANENT as exc:
            raise PermanentError(type(exc).__name__) from exc
        except CouldNotRetrieveTranscript as exc:
            raise TransientError(type(exc).__name__) from exc
        except OSError as exc:  # requests' ConnectionError/Timeout subclass OSError
            raise TransientError(f"network error: {exc}") from exc

        return to_document(
            item,
            transcript.snippets,
            language=transcript.language_code,
            is_generated=transcript.is_generated,
        )


class YouTubeSearchAdapter(YouTubeAdapter):
    """Top search results across all creators, filtered on metadata, then capped.

    Filtering happens on the search listing (titles, durations, views, channels),
    which costs one request per query, so transcripts are downloaded only for the
    videos that survive. That keeps a broad topic from turning into thousands of
    transcript requests.
    """

    type = "youtube_search"
    MAX_RESULTS_LIMIT = 500
    OPTIONS = {
        "query", "max_results", "min_duration_minutes", "max_duration_minutes",
        "min_views", "channels", "exclude_channels", "languages",
    }

    @staticmethod
    def validate_options(options: dict[str, Any]) -> None:
        cls = YouTubeSearchAdapter
        _check_unknown(options, cls.OPTIONS, cls.type)
        queries = options.get("query")
        if isinstance(queries, str):
            queries = [queries]
        if not (isinstance(queries, list) and queries and all(isinstance(q, str) and q.strip() for q in queries)):
            raise ValueError("missing required key 'query' (a search string or a list of them)")
        _check_languages(options)
        _check_positive(options, "max_results", maximum=cls.MAX_RESULTS_LIMIT)
        _check_positive(options, "min_duration_minutes", kind=float)
        _check_positive(options, "max_duration_minutes", kind=float)
        _check_positive(options, "min_views")
        for key in ("channels", "exclude_channels"):
            value = options.get(key)
            if value is not None and not (isinstance(value, list) and all(isinstance(c, str) for c in value)):
                raise ValueError(f"'{key}' must be a list of channel names, @handles or channel IDs")

    @staticmethod
    def describe(source: SourceConfig) -> str:
        q = source.options["query"]
        return "search: " + (" | ".join(q) if isinstance(q, list) else q)

    def list_items(self, source: SourceConfig) -> Listing:
        opts = source.options
        queries = opts["query"] if isinstance(opts["query"], list) else [opts["query"]]
        max_results = opts.get("max_results", 25)
        # Ask for extra candidates, since filters usually drop a good share of them.
        candidates = min(max_results * 3, self.MAX_RESULTS_LIMIT)

        seen: set[str] = set()
        entries: list[dict[str, Any]] = []
        for query in queries:
            info = _extract(f"ytsearch{candidates}:{query}")
            for entry in info.get("entries") or []:
                if entry.get("id") and entry["id"] not in seen:
                    seen.add(entry["id"])
                    entries.append(entry)

        items: list[Item] = []
        skipped: dict[str, int] = {}
        for entry in entries:  # in search-relevance order
            reason = _unavailable_reason(entry) or self._filter_reason(entry, opts)
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
                continue
            if len(items) >= max_results:
                skipped["over max_results"] = skipped.get("over max_results", 0) + 1
                continue
            items.append(_to_item(entry))
        return Listing(items=items, skipped=skipped)

    @staticmethod
    def _filter_reason(entry: dict[str, Any], opts: dict[str, Any]) -> str | None:
        """Why a search result is filtered out, or None to keep it."""
        if entry.get("_type") not in (None, "url", "video"):
            return "not a video (channel or playlist result)"
        duration = entry.get("duration")
        min_minutes = opts.get("min_duration_minutes", 3)  # default skips Shorts
        if duration is not None and duration < min_minutes * 60:
            return "too short"
        if duration is not None and opts.get("max_duration_minutes") and duration > opts["max_duration_minutes"] * 60:
            return "too long"
        views = entry.get("view_count")
        if opts.get("min_views") and views is not None and views < opts["min_views"]:
            return "too few views"

        names = {
            (entry.get(k) or "").lower().lstrip("@")
            for k in ("channel", "uploader", "uploader_id", "channel_id")
        } - {""}
        if opts.get("channels") and not names & {c.lower().lstrip("@") for c in opts["channels"]}:
            return "channel not in allow-list"
        if opts.get("exclude_channels") and names & {c.lower().lstrip("@") for c in opts["exclude_channels"]}:
            return "excluded channel"
        # No date filter: YouTube's search listing doesn't report upload dates, and
        # looking them up would cost one extra request per video.
        return None
