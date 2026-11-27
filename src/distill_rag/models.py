"""The shared format every source adapter produces.

Everything after ingestion (chunking, indexing, retrieval, citations, review)
reads only these types. No stage downstream should know whether a segment came
from a video, a web page or a PDF.

Design choice: in memory, a segment carries a ready-made `link` and a human
`label`, so downstream code never branches on source type. On disk, storing a
full URL on every 4-second caption snippet would roughly double the file size,
so each document stores a `link_template` and a `label_style` once and each
segment stores only `[position, text]`. A segment whose link or label doesn't
follow the template (say, a web page section with its own #anchor) is stored
in full, so the compact form never loses information.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

SCHEMA_VERSION = 2


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


# How to turn a segment's position into a human label, per kind of source.
LABEL_STYLES: dict[str, Callable[[float], str]] = {
    "timestamp": format_timestamp,  # video/audio: seconds -> "5:12"
    "page": lambda p: f"p. {int(p)}",  # PDF: page number
    "index": lambda p: f"#{int(p)}",  # anything else: running index
    "none": lambda p: "",
}


def build_link(template: str, position: float) -> str:
    """Fill a link template such as 'https://youtu.be/ID?t={position}'."""
    return template.replace("{position}", str(int(position))) if template else ""


def build_label(style: str, position: float) -> str:
    return LABEL_STYLES[style](position)


@dataclass(frozen=True)
class Segment:
    """The smallest citable piece of a document."""

    text: str
    link: str  # deep link to this exact spot, e.g. a YouTube URL with &t=312s
    label: str  # human-readable location, e.g. "5:12" or "p. 4"
    position: float  # sort key within the document; unit depends on the source


def pack_segments(segments: list[Segment], template: str, style: str) -> list[list]:
    rows = []
    for s in segments:
        if s.link == build_link(template, s.position) and s.label == build_label(style, s.position):
            rows.append([s.position, s.text])
        else:
            rows.append([s.position, s.text, s.link, s.label])
    return rows


def unpack_segments(rows: list[list], template: str, style: str) -> list[Segment]:
    segments = []
    for row in rows:
        position, text = row[0], row[1]
        if len(row) == 4:
            link, label = row[2], row[3]
        else:
            link, label = build_link(template, position), build_label(style, position)
        segments.append(Segment(text=text, link=link, label=label, position=position))
    return segments


@dataclass
class Document:
    """One source item (a video, an article, a PDF) as ordered segments."""

    id: str  # globally unique and stable: "<source_type>:<key>"
    source_type: str  # e.g. "youtube"
    url: str
    title: str
    author: str
    segments: list[Segment]
    metadata: dict[str, Any] = field(default_factory=dict)
    link_template: str = ""  # contains "{position}"; empty if segments carry their own links
    label_style: str = "none"  # a key of LABEL_STYLES

    def __post_init__(self) -> None:
        if self.label_style not in LABEL_STYLES:
            raise ValueError(f"unknown label_style {self.label_style!r}")

    @property
    def key(self) -> str:
        """The source-native ID, e.g. the YouTube video ID."""
        return self.id.split(":", 1)[1]

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "source_type": self.source_type,
            "url": self.url,
            "title": self.title,
            "author": self.author,
            "link_template": self.link_template,
            "label_style": self.label_style,
            "metadata": self.metadata,
            "segments": pack_segments(self.segments, self.link_template, self.label_style),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Document:
        version = data.get("schema_version")
        common = dict(
            id=data["id"],
            source_type=data["source_type"],
            url=data["url"],
            title=data["title"],
            author=data["author"],
            metadata=data.get("metadata", {}),
        )
        if version == 1:  # first format: every segment stored as a full object
            return cls(**common, segments=[Segment(**s) for s in data["segments"]])
        if version != SCHEMA_VERSION:
            raise ValueError(f"unsupported document schema_version {version!r}")
        template, style = data.get("link_template", ""), data.get("label_style", "none")
        return cls(
            **common,
            segments=unpack_segments(data["segments"], template, style),
            link_template=template,
            label_style=style,
        )


def make_id(source_type: str, key: str) -> str:
    return f"{source_type}:{key}"
