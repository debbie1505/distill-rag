"""Indexing (with vector reuse) and hybrid search, using the offline hash embedder."""

import pytest

from distill_rag.chunking import chunk_document, write_chunks
from distill_rag.config import ChunkConfig, EmbeddingConfig, RetrievalConfig
from distill_rag.embeddings import HashEmbedder, VoyageEmbedder, EmbeddingError
from distill_rag.index import Index, IndexNotReady, build_index
from distill_rag.search import Retriever, reciprocal_rank_fusion, tokenize
from test_formats import youtube_doc

HASH = EmbeddingConfig(provider="hash", model="hash", dimensions=256)

TOPICS = {
    "gpa": "Leave your GPA off unless it is above a three point five.",
    "keywords": "Recruiters scan for keywords like Java Python SQL and APIs before anything else.",
    "impact": "Every bullet needs the impact, the why, the result you achieved for the business.",
    "length": "Keep the resume to one page when you are an intern or new grad.",
}


def build(tmp_path, docs, embedder=None):
    chunks = [c for d in docs for c in chunk_document(d, ChunkConfig(target_words=12, overlap_words=0, span_words=6))]
    write_chunks(tmp_path, chunks, ChunkConfig())
    embedder = embedder or HashEmbedder(HASH)
    report = build_index(tmp_path, chunks, embedder, log=lambda _: None)
    return chunks, embedder, report


def topic_docs():
    return [youtube_doc([text], key=f"V{name}") for name, text in TOPICS.items()]


def test_index_reuses_vectors_and_only_embeds_new_chunks(tmp_path):
    docs = topic_docs()
    _, _, first = build(tmp_path, docs[:3])
    assert (first.embedded, first.reused) == (first.chunks, 0)
    _, _, second = build(tmp_path, docs)  # one new video
    assert second.reused == first.chunks and second.embedded == second.chunks - first.chunks


def test_changing_the_model_invalidates_the_cache(tmp_path):
    build(tmp_path, topic_docs())
    other = HashEmbedder(EmbeddingConfig(provider="hash", model="hash", dimensions=128))
    _, _, report = build(tmp_path, topic_docs(), embedder=other)
    assert report.reused == 0


def test_stale_index_is_detected(tmp_path):
    build(tmp_path, topic_docs())
    chunks = [c for d in topic_docs()[:2] for c in chunk_document(d, ChunkConfig())]
    write_chunks(tmp_path, chunks, ChunkConfig())  # chunks changed, index not rebuilt
    with pytest.raises(IndexNotReady, match="run `distill index` again"):
        Index.load(tmp_path)


def test_missing_index(tmp_path):
    with pytest.raises(IndexNotReady, match="no index yet"):
        Index.load(tmp_path)


def test_embedder_mismatch_is_detected(tmp_path):
    build(tmp_path, topic_docs())
    other = HashEmbedder(EmbeddingConfig(provider="hash", model="hash", dimensions=64))
    with pytest.raises(IndexNotReady):
        Retriever(Index.load(tmp_path), other, RetrievalConfig())


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
def test_each_mode_finds_the_matching_video(tmp_path, mode):
    _, embedder, _ = build(tmp_path, topic_docs())
    retriever = Retriever(Index.load(tmp_path), embedder, RetrievalConfig(top_k=3))
    hits = retriever.search("should I put my GPA on it", mode=mode)
    assert hits[0].chunk.doc_id == "youtube:Vgpa"
    assert set(hits[0].ranks) == ({"keyword", "vector"} if mode == "hybrid" else {mode})


def test_keyword_search_ignores_chunks_without_query_terms(tmp_path):
    _, embedder, _ = build(tmp_path, topic_docs())
    hits = Retriever(Index.load(tmp_path), embedder, RetrievalConfig()).search("GPA", mode="keyword")
    assert {h.chunk.doc_id for h in hits} == {"youtube:Vgpa"}


def test_max_per_document_keeps_results_diverse(tmp_path):
    long_doc = youtube_doc([TOPICS["gpa"]] * 6, key="Vlong")
    _, embedder, _ = build(tmp_path, [long_doc] + topic_docs())
    retriever = Retriever(Index.load(tmp_path), embedder, RetrievalConfig(top_k=5, max_per_document=2))
    hits = retriever.search("GPA three point five")
    assert sum(h.chunk.doc_id == "youtube:Vlong" for h in hits) == 2


def test_rrf_rewards_agreement_between_retrievers():
    fused = reciprocal_rank_fusion({"vector": [1, 2, 3], "keyword": [3, 4]})
    assert fused[0][0] == 3  # ranked by both beats rank 1 in only one list
    assert fused[0][2] == {"vector": 3, "keyword": 1}


def test_tokenize_keeps_tech_terms_and_drops_filler():
    assert tokenize("Uh, I know C++ and C# and the CI/CD stuff") == ["know", "c++", "c#", "ci", "cd", "stuff"]


def test_voyage_needs_a_key(monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    with pytest.raises(EmbeddingError, match="VOYAGE_API_KEY"):
        VoyageEmbedder(EmbeddingConfig())


def test_voyage_batches_respect_count_and_token_limits(monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "test")
    embedder = VoyageEmbedder(EmbeddingConfig(batch_size=3))
    batches = list(embedder._batches(["word " * 10] * 7))
    assert [len(b) for b in batches] == [3, 3, 1]
    embedder.TOKENS_PER_REQUEST = 30
    assert all(len(b) == 1 for b in embedder._batches(["word " * 15] * 3))


def test_several_phrasings_find_what_one_misses(tmp_path):
    docs = topic_docs()
    chunks, embedder, _ = build(tmp_path, docs)
    retriever = Retriever(Index.load(tmp_path), embedder, RetrievalConfig(top_k=2, candidates=10, max_per_document=1))
    alone = retriever.search("how long should it be", k=2, mode="keyword")
    assert not any(h.chunk.doc_id.endswith("Vlength") for h in alone)  # "long" never appears in the clip
    both = retriever.search(["how long should it be", "one page"], k=2, mode="keyword")
    assert both[0].chunk.doc_id.endswith("Vlength")
    assert "keyword q2" in both[0].ranks
