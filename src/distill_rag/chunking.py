"""Milestone 2: group a document's tiny segments into retrievable chunks.

Caption snippets are ~4 seconds each: too small to mean anything on their own,
so they're useless as search results. Whole videos are too big: a 20-minute
transcript buries the one relevant minute. Chunks sit in between.

Source-agnostic by design: chunk size is measured in words, not seconds, so the
same code works for videos, articles and PDFs.

Each chunk is made of *spans* (~30 words each), and every span keeps its own
link. Spans become the citable units later: when an answer cites a claim, it can
link to the exact ~10-second moment instead of the start of a 90-second chunk.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from .config import ChunkConfig
from .models import Document, Segment, pack_segments, unpack_segments
from .store import atomic_write_json

CHUNK_SCHEMA_VERSION = 1
_SENTENCE_END = (".", "?", "!")


@dataclass(frozen=True)
class Chunk:
    id: str  # "<document id>#<n>"
    doc_id: str
    title: str
    author: str
    url: str
    spans: list[Segment]
    link_template: str = ""
    label_style: str = "none"

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.spans)

    @property
    def link(self) -> str:
        return self.spans[0].link

    @property
    def label(self) -> str:
        return self.spans[0].label

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "title": self.title,
            "author": self.author,
            "url": self.url,
            "link_template": self.link_template,
            "label_style": self.label_style,
            "spans": pack_segments(self.spans, self.link_template, self.label_style),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        template, style = data["link_template"], data["label_style"]
        return cls(
            id=data["id"],
            doc_id=data["doc_id"],
            title=data["title"],
            author=data["author"],
            url=data["url"],
            spans=unpack_segments(data["spans"], template, style),
            link_template=template,
            label_style=style,
        )


def _words(segment: Segment) -> int:
    return len(segment.text.split())


def _ends_sentence(segment: Segment) -> bool:
    return segment.text.rstrip().endswith(_SENTENCE_END)


def _window_end(segs: list[Segment], start: int, target: int) -> int:
    """Index one past the last segment of the chunk that begins at `start`."""
    words, end = 0, start
    while end < len(segs) and words < target:
        words += _words(segs[end])
        end += 1
    if end >= len(segs):
        return end

    # Prefer to stop at the end of a sentence: look up to 30% past the target.
    if not _ends_sentence(segs[end - 1]):
        extra_words, probe = words, end
        while probe < len(segs) and extra_words < target * 1.3:
            extra_words += _words(segs[probe])
            probe += 1
            if _ends_sentence(segs[probe - 1]):
                end = probe
                break

    # Don't leave a tiny tail chunk: absorb a remainder under a quarter of the target.
    remaining = sum(_words(s) for s in segs[end:])
    if remaining < target * 0.25:
        return len(segs)
    return end


def _next_start(segs: list[Segment], start: int, end: int, overlap: int) -> int:
    """Step back from `end` by about `overlap` words, always moving forward."""
    words, nxt = 0, end
    while nxt - 1 > start and words < overlap:
        nxt -= 1
        words += _words(segs[nxt])
    return max(nxt, start + 1)


def _merge_spans(segs: list[Segment], span_words: int) -> list[Segment]:
    """Merge consecutive segments into spans of about `span_words` words."""
    spans: list[list[Segment]] = []
    current: list[Segment] = []
    count = 0
    for seg in segs:
        current.append(seg)
        count += _words(seg)
        if count >= span_words:
            spans.append(current)
            current, count = [], 0
    if current:
        if spans and count < span_words / 3:
            spans[-1].extend(current)  # fold a scrap into the previous span
        else:
            spans.append(current)

    # A span takes the first segment's location, so a citation links to where it starts.
    return [
        Segment(
            text=" ".join(s.text for s in group),
            link=group[0].link,
            label=group[0].label,
            position=group[0].position,
        )
        for group in spans
    ]


def chunk_document(doc: Document, cfg: ChunkConfig) -> list[Chunk]:
    segs = doc.segments
    chunks: list[Chunk] = []
    start = 0
    while start < len(segs):
        end = _window_end(segs, start, cfg.target_words)
        chunks.append(
            Chunk(
                id=f"{doc.id}#{len(chunks)}",
                doc_id=doc.id,
                title=doc.title,
                author=doc.author,
                url=doc.url,
                spans=_merge_spans(segs[start:end], cfg.span_words),
                link_template=doc.link_template,
                label_style=doc.label_style,
            )
        )
        if end >= len(segs):
            break
        start = _next_start(segs, start, end, cfg.overlap_words)
    return chunks


# --- storage: one JSON line per chunk, rebuilt from the documents each time ---


def chunks_path(root: Path) -> Path:
    return Path(root) / "chunks.jsonl"


def write_chunks(root: Path, chunks: Iterable[Chunk], cfg: ChunkConfig) -> int:
    """Write all chunks atomically (temp file + rename), plus the settings used."""
    path = chunks_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    count = 0
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    atomic_write_json(
        path.with_name("chunks.meta.json"),
        {"schema_version": CHUNK_SCHEMA_VERSION, "settings": vars(cfg), "count": count},
    )
    return count


def read_chunks(root: Path) -> Iterator[Chunk]:
    path = chunks_path(root)
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Chunk.from_dict(json.loads(line))
