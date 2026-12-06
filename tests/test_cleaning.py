"""Boilerplate de-duplication and best-span previews."""

import pytest

from distill_rag.boilerplate import strip_boilerplate
from distill_rag.chunking import chunk_document
from distill_rag.config import BoilerplateConfig, ChunkConfig
from distill_rag.search import best_span
from test_formats import youtube_doc

INTRO = ("corporate recruiter here to show you what goes on behind the scenes when you get rejected "
         "for a job by reviewing these user submitted resumes and telling you why they are bad")
CATCHPHRASE = "show that you can take direction and criticism"  # 8 words, repeated but short


def video(key, unique, intro=True):
    parts = ([INTRO] if intro else []) + [f"{unique} {CATCHPHRASE}", f"more about {unique} only here"]
    return youtube_doc(parts, key=key)


def words(doc):
    return doc.text.split()


def test_repeated_long_stretch_keeps_first_copy_only():
    docs = [video(f"V{i}", f"topic{i} alpha beta gamma") for i in range(5)]
    cleaned, report = strip_boilerplate(docs, BoilerplateConfig())
    texts = [d.text for d in cleaned]
    assert sum(INTRO in t for t in texts) == 1  # one copy survives
    assert INTRO in texts[0]  # in the first document
    assert report.affected_documents == 4 and report.removed_words == 4 * len(INTRO.split())


def test_short_repeated_catchphrases_are_kept():
    docs = [video(f"V{i}", f"topic{i}") for i in range(5)]
    cleaned, _ = strip_boilerplate(docs, BoilerplateConfig())
    assert all(CATCHPHRASE in d.text for d in cleaned)


def test_unique_content_is_never_removed():
    docs = [video(f"V{i}", f"topic{i} alpha") for i in range(5)]
    cleaned, _ = strip_boilerplate(docs, BoilerplateConfig())
    for i, d in enumerate(cleaned):
        assert f"more about topic{i} alpha only here" in d.text


def test_text_in_too_few_documents_is_left_alone():
    docs = [video("V0", "a"), video("V1", "b")] + [video(f"V{i}", f"c{i}", intro=False) for i in range(2, 12)]
    # the intro is in 2 of 12 documents: below both min_docs=3 and 20%
    cleaned, report = strip_boilerplate(docs, BoilerplateConfig())
    assert report.removed_words == 0 and cleaned == docs


def test_disabled_does_nothing():
    docs = [video(f"V{i}", f"t{i}") for i in range(5)]
    cleaned, report = strip_boilerplate(docs, BoilerplateConfig(enabled=False))
    assert cleaned == docs and report.removed_words == 0


@pytest.mark.parametrize("kwargs", [{"shingle_words": 2}, {"min_docs": 1}, {"min_run_words": 4},
                                    {"min_doc_fraction": 0}, {"min_doc_fraction": 1.5}])
def test_bad_boilerplate_settings(kwargs):
    with pytest.raises(ValueError):
        BoilerplateConfig(**kwargs)


def test_best_span_finds_the_answer_after_an_ad_read():
    doc = youtube_doc([
        "become a member to support the channel and get videos early",
        "and now the next resume this one is a software engineer",
        "they asked should I include my GPA and the rule is above a 3.5 include it",
        "otherwise leave the GPA off until they ask for it on the resume",
    ])
    chunk = chunk_document(doc, ChunkConfig(target_words=1000, span_words=5))[0]
    i = best_span(chunk, "should I put my GPA on my resume")
    assert chunk.spans[i].label == "0:08"


def test_best_span_falls_back_to_the_first_span():
    chunk = chunk_document(youtube_doc(["alpha beta gamma delta"] * 4), ChunkConfig(target_words=1000, span_words=4))[0]
    assert best_span(chunk, "completely unrelated words") == 0
