from dataclasses import dataclass
from pathlib import Path

import pytest

from distill_rag import ingest as ingest_mod
from distill_rag.config import Config, ConfigError, IngestConfig, SourceConfig, load_config
from distill_rag.models import Document, Segment
from distill_rag.sources.base import (
    BlockedError,
    Item,
    Listing,
    PermanentError,
    SourceAdapter,
    TransientError,
)
from distill_rag.models import format_timestamp
from distill_rag.sources.youtube import YouTubeSearchAdapter, to_document
from distill_rag.store import DocumentStore

ROOT = Path(__file__).resolve().parents[1]


# --- shared format ---------------------------------------------------------

def make_doc(key="abc", n=2) -> Document:
    return Document(
        id=f"fake:{key}",
        source_type="fake",
        url=f"https://example.com/{key}",
        title=f"Title {key}",
        author="Someone",
        segments=[Segment(text=f"seg {i}", link=f"https://example.com/{key}#{i}", label=str(i), position=i)
                  for i in range(n)],
        metadata={"x": 1},
    )


def test_document_round_trips_through_dict():
    doc = make_doc()
    assert Document.from_dict(doc.to_dict()) == doc
    assert doc.key == "abc"


def test_document_rejects_unknown_schema_version():
    data = make_doc().to_dict() | {"schema_version": 99}
    with pytest.raises(ValueError):
        Document.from_dict(data)


# --- youtube conversion (no network) ----------------------------------------

@dataclass
class Snip:
    text: str
    start: float


def test_youtube_snippets_become_linked_segments():
    item = Item("youtube", "VID123", "A video", "https://www.youtube.com/watch?v=VID123",
                {"channel": "Chan", "duration_seconds": 4000})
    snips = [Snip("hello\nworld", 0.16), Snip("   ", 3.0), Snip("an  hour in", 3725.9)]
    doc = to_document(item, snips, language="en", is_generated=True)

    assert doc.id == "youtube:VID123"
    assert doc.author == "Chan"
    assert [s.text for s in doc.segments] == ["hello world", "an hour in"]  # blank dropped, spaces normalized
    assert doc.segments[1].link == "https://www.youtube.com/watch?v=VID123&t=3725s"
    assert doc.segments[1].label == "1:02:05"
    assert doc.metadata["auto_generated_captions"] is True


def test_format_timestamp():
    assert format_timestamp(0) == "0:00"
    assert format_timestamp(312.7) == "5:12"
    assert format_timestamp(3600) == "1:00:00"


# --- store -----------------------------------------------------------------

def test_store_save_load_and_failures(tmp_path):
    store = DocumentStore(tmp_path)
    doc = make_doc()
    store.save(doc)
    assert store.has(doc.id) and store.load(doc.id) == doc
    assert list(store) == [doc]
    assert not list(tmp_path.rglob("*.tmp"))  # no temp files left behind

    store.record_failure("fake:zzz", "Gone", "VideoUnavailable")
    assert store.failures()["fake:zzz"]["reason"] == "VideoUnavailable"
    store.clear_failure("fake:zzz")
    assert store.failures() == {}


def test_store_rejects_unsafe_ids(tmp_path):
    with pytest.raises(ValueError):
        DocumentStore(tmp_path).has("fake:../../etc")


# --- config ----------------------------------------------------------------

def test_example_config_loads():
    cfg = load_config(ROOT / "configs" / "headless-headhunter.yaml")
    assert cfg.slug == "headless-headhunter"
    assert cfg.sources[0].type == "youtube"
    assert cfg.sources[0].options["languages"] == ["en"]


@pytest.mark.parametrize("body, message", [
    ("sources: []\n", "missing required key 'name'"),
    ("name: X\nsources:\n  - type: podcast\n    url: u\n", "unknown type 'podcast'"),
    ("name: X\nsources:\n  - type: youtube\n", "missing required key 'url'"),
    ("name: X\nsources:\n  - type: youtube\n    url: u\n    langs: [en]\n", "unknown option"),
])
def test_bad_configs_fail_clearly(tmp_path, body, message):
    path = tmp_path / "kb.yaml"
    path.write_text(body)
    with pytest.raises(ConfigError, match=message):
        load_config(path)


# --- ingest loop, against a fake source -------------------------------------

class FakeAdapter(SourceAdapter):
    """Items behave by key: 'dead' fails forever, 'flaky' fails once, 'block' blocks."""
    type = "fake"

    def __init__(self, proxy=None):
        super().__init__(proxy)
        self.calls = []

    def list_items(self, source):
        return Listing([Item("fake", k, f"Title {k}", f"https://example.com/{k}") for k in source.options["keys"]])

    def fetch(self, item, source):
        self.calls.append(item.key)
        if item.key == "dead":
            raise PermanentError("TranscriptsDisabled")
        if item.key == "flaky" and self.calls.count("flaky") == 1:
            raise TransientError("timeout")
        if item.key == "block":
            raise BlockedError("blocked")
        return make_doc(item.key)


@pytest.fixture
def fake(monkeypatch):
    adapter = FakeAdapter()
    monkeypatch.setitem(ingest_mod.ADAPTERS, "fake", lambda proxy=None: adapter)
    return adapter


def config_with(keys) -> Config:
    return Config(name="T", slug="t", topic="", path=Path("t.yaml"),
                  sources=[SourceConfig("fake", {"keys": keys})],
                  ingest=IngestConfig(delay_seconds=0, max_retries=2))


def run(cfg, store, **kw):
    return ingest_mod.ingest(cfg, store, log=lambda _: None, sleep=lambda _: None, **kw)


def test_ingest_fetches_retries_records_and_resumes(tmp_path, fake):
    store = DocumentStore(tmp_path)
    cfg = config_with(["a", "flaky", "dead", "b"])

    report = run(cfg, store)
    assert report.fetched == 3  # a, flaky (after one retry), b
    assert [t for t, _ in report.failed] == ["Title dead"]
    assert "fake:dead" in store.failures()

    # Second run: nothing new to do, and the dead item is not retried.
    fake.calls.clear()
    report = run(cfg, store)
    assert fake.calls == [] and report.already_stored == 3 and report.skipped_failed == 1

    # Unless asked to.
    report = run(cfg, store, retry_failed=True)
    assert fake.calls == ["dead"]


def test_ingest_respects_limit(tmp_path, fake):
    store = DocumentStore(tmp_path)
    report = run(config_with(["a", "b", "c"]), store, limit=2)
    assert report.fetched == 2 and len(list(store)) == 2


def test_ingest_stops_when_blocked_and_keeps_progress(tmp_path, fake):
    store = DocumentStore(tmp_path)
    report = run(config_with(["a", "block", "b"]), store)
    assert report.blocked
    assert [d.key for d in store] == ["a"]
    assert "b" not in fake.calls  # stopped instead of hammering the source


def test_ingest_ctrl_c_keeps_progress_and_leaves_no_partial_files(tmp_path, monkeypatch):
    class InterruptingAdapter(FakeAdapter):
        def fetch(self, item, source):
            if item.key == "b":
                raise KeyboardInterrupt
            return super().fetch(item, source)

    monkeypatch.setitem(ingest_mod.ADAPTERS, "fake", InterruptingAdapter)
    store = DocumentStore(tmp_path)
    report = run(config_with(["a", "b", "c"]), store)
    assert report.interrupted
    assert [d.key for d in store] == ["a"]
    assert not list(tmp_path.rglob("*.tmp"))


def test_duplicate_config_keys_are_rejected(tmp_path):
    path = tmp_path / "kb.yaml"
    path.write_text("name: X\nsources:\n  - type: youtube\n    url: u\ningest:\n  proxy: webshare\n  delay_seconds: 2\n  proxy: none\n")
    with pytest.raises(ConfigError, match=r"duplicate key 'proxy' \(lines 6 and 8\)"):
        load_config(path)


def test_transient_failures_are_retried_on_the_next_run(tmp_path, monkeypatch):
    class AlwaysTimesOut(FakeAdapter):
        def fetch(self, item, source):
            self.calls.append(item.key)
            raise TransientError("timeout")

    adapter = AlwaysTimesOut()
    monkeypatch.setitem(ingest_mod.ADAPTERS, "fake", lambda proxy=None: adapter)
    store = DocumentStore(tmp_path)
    run(config_with(["slow"]), store)
    assert store.failures()["fake:slow"]["permanent"] is False
    adapter.calls.clear()
    run(config_with(["slow"]), store)  # no --retry-failed needed
    assert adapter.calls == ["slow"] * 3  # retried again (1 try + 2 retries)


def test_transcript_requests_always_have_a_timeout(monkeypatch):
    from distill_rag.sources.youtube import TimeoutSession
    import requests

    seen = {}
    monkeypatch.setattr(requests.Session, "request", lambda self, *a, **kw: seen.update(kw))
    TimeoutSession().get("https://example.com")
    assert seen["timeout"] == (15, 60)
    TimeoutSession().get("https://example.com", timeout=5)
    assert seen["timeout"] == 5
