"""Compact storage, the search adapter's filters, and chunking."""

import json
from dataclasses import dataclass

import pytest

from distill_rag.chunking import Chunk, chunk_document, read_chunks, write_chunks
from distill_rag.config import ChunkConfig, SourceConfig
from distill_rag.models import Document, Segment
from distill_rag.sources.base import Item
from distill_rag.sources.youtube import YouTubeSearchAdapter, to_document
from distill_rag.store import DocumentStore


@dataclass
class Snip:
    text: str
    start: float


def youtube_doc(texts, step=4.0, key="VID") -> Document:
    item = Item("youtube", key, "A video", f"https://www.youtube.com/watch?v={key}", {"channel": "Chan"})
    return to_document(item, [Snip(t, i * step) for i, t in enumerate(texts)], language="en", is_generated=True)


# --- compact format ----------------------------------------------------------

def test_youtube_segments_are_stored_as_position_and_text_only(tmp_path):
    doc = youtube_doc(["hello there", "general kenobi."])
    store = DocumentStore(tmp_path)
    path = store.save(doc)
    raw = json.loads(path.read_text())
    assert raw["schema_version"] == 2
    assert raw["segments"] == [[0.0, "hello there"], [4.0, "general kenobi."]]
    assert store.load(doc.id) == doc  # links and labels rebuilt exactly
    assert store.load(doc.id).segments[1].link.endswith("&t=4s")


def test_segments_that_break_the_template_are_stored_in_full():
    seg = Segment(text="x", link="https://example.com/page#intro", label="Intro", position=0)
    doc = Document("web:a", "web", "https://example.com/page", "T", "A", [seg])
    assert doc.to_dict()["segments"] == [[0, "x", "https://example.com/page#intro", "Intro"]]
    assert Document.from_dict(doc.to_dict()) == doc


def test_version_1_documents_still_load():
    v1 = {"schema_version": 1, "id": "youtube:VID", "source_type": "youtube", "url": "u", "title": "T",
          "author": "A", "metadata": {},
          "segments": [{"text": "hi", "link": "u&t=0s", "label": "0:00", "position": 0.0}]}
    doc = Document.from_dict(v1)
    assert doc.segments[0].label == "0:00"


# --- search adapter filters (no network) ---------------------------------------

def entry(**kw):
    base = {"id": "x", "title": "t", "duration": 600, "view_count": 5000, "channel": "Some Channel",
            "uploader_id": "@somechannel", "channel_id": "UC123"}
    return base | kw


@pytest.mark.parametrize("e, opts, reason", [
    (entry(), {}, None),
    (entry(duration=45), {}, "too short"),  # Shorts skipped by default
    (entry(duration=45), {"min_duration_minutes": 0.5}, None),
    (entry(duration=4000), {"max_duration_minutes": 60}, "too long"),
    (entry(view_count=10), {"min_views": 1000}, "too few views"),
    (entry(), {"channels": ["@SomeChannel"]}, None),  # handle match, case-insensitive
    (entry(), {"channels": ["Other"]}, "channel not in allow-list"),
    (entry(), {"exclude_channels": ["some channel"]}, "excluded channel"),
    (entry(_type="playlist"), {}, "not a video (channel or playlist result)"),
])
def test_search_filter_reasons(e, opts, reason):
    assert YouTubeSearchAdapter._filter_reason(e, opts) == reason


def test_search_caps_results_and_dedupes_across_queries(monkeypatch):
    from distill_rag.sources import youtube

    results = {
        "ytsearch6:a": [entry(id="1"), entry(id="2", duration=30), entry(id="3")],
        "ytsearch6:b": [entry(id="3"), entry(id="4"), entry(id="5")],
    }
    monkeypatch.setattr(youtube, "_extract", lambda url: {"entries": results[url]})
    listing = YouTubeSearchAdapter().list_items(SourceConfig("youtube_search", {"query": ["a", "b"], "max_results": 2}))
    assert [i.key for i in listing.items] == ["1", "3"]
    assert all(i.source_type == "youtube" for i in listing.items)  # same ids as channel sources
    assert listing.skipped == {"too short": 1, "over max_results": 2}


@pytest.mark.parametrize("opts", [{}, {"query": ""}, {"query": "x", "max_results": 0},
                                  {"query": "x", "max_results": 9999}, {"query": "x", "uploaded_after": "soon"},
                                  {"query": "x", "url": "u"}])
def test_search_rejects_bad_options(opts):
    with pytest.raises(ValueError):
        YouTubeSearchAdapter.validate_options(opts)


# --- chunking ----------------------------------------------------------------

def words_doc(n_segments, words_each=10, sentence_every=3):
    texts = []
    for i in range(n_segments):
        text = " ".join(f"w{i}_{j}" for j in range(words_each))
        texts.append(text + ("." if i % sentence_every == sentence_every - 1 else ""))
    return youtube_doc(texts)


def test_chunks_cover_every_segment_in_order_with_overlap():
    doc = words_doc(100)  # 1,000 words
    chunks = chunk_document(doc, ChunkConfig(target_words=100, overlap_words=20, span_words=30))
    covered = [w for c in chunks for w in c.text.split()]
    assert set(covered) == set(doc.text.split())  # nothing lost
    # consecutive chunks share some words (overlap) but each one moves forward
    for a, b in zip(chunks, chunks[1:]):
        assert set(a.text.split()) & set(b.text.split())
        assert b.spans[0].position > a.spans[0].position


def test_chunks_prefer_sentence_ends_and_stay_near_target():
    chunks = chunk_document(words_doc(100), ChunkConfig(target_words=100, overlap_words=20, span_words=30))
    for c in chunks[:-1]:
        assert c.text.endswith(".")
        assert 100 <= c.word_count <= 130


def test_no_tiny_tail_chunk():
    chunks = chunk_document(words_doc(21, sentence_every=100), ChunkConfig(target_words=100, overlap_words=0))
    assert [c.word_count for c in chunks] == [100, 110]  # last 10 words absorbed, not left alone


def test_spans_keep_their_own_links():
    chunk = chunk_document(words_doc(12), ChunkConfig(target_words=1000, span_words=30))[0]
    assert [s.label for s in chunk.spans] == ["0:00", "0:12", "0:24", "0:36"]
    assert chunk.spans[1].link.endswith("&t=12s")
    assert chunk.link == chunk.spans[0].link


def test_empty_document_has_no_chunks():
    assert chunk_document(youtube_doc([]), ChunkConfig()) == []


def test_chunks_round_trip_through_jsonl(tmp_path):
    chunks = chunk_document(words_doc(50), ChunkConfig(target_words=100, overlap_words=20))
    assert write_chunks(tmp_path, chunks, ChunkConfig()) == len(chunks)
    assert list(read_chunks(tmp_path)) == chunks
    assert json.loads((tmp_path / "chunks.meta.json").read_text())["count"] == len(chunks)


def test_bad_chunk_settings_rejected():
    with pytest.raises(ValueError):
        ChunkConfig(target_words=50, overlap_words=50)
