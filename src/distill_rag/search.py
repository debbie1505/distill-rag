"""Milestone 3c: hybrid retrieval.

Two retrievers, each good at what the other misses:
- Vector search matches meaning ("get past the screener" ~ "pass the recruiter
  screen") but can miss exact terms.
- Keyword search (BM25) matches exact terms ("XYZ formula", "CI/CD", "GPA") but
  not paraphrases.

Their rankings are combined with Reciprocal Rank Fusion: each chunk scores
sum(1 / (60 + rank)) over the lists it appears in. RRF uses ranks, not raw
scores, so it needs no tuning to make cosine and BM25 scores comparable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .config import RetrievalConfig
from .embeddings import Embedder
from .index import Index, IndexNotReady

RRF_K = 60
MODES = ("hybrid", "vector", "keyword")

_STOPWORDS = set("""
a an and are as at be but by for from has have he her his i if in into is it its
me my of on or our she so that the their them then there these they this to uh um
was we were what when where which who will with you your just like yeah okay
""".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+(?:[+#][a-z0-9+#]*)?", text.lower()) if w not in _STOPWORDS]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # retriever name -> 1-based rank

    @property
    def found_by(self) -> str:
        return ", ".join(f"{name} #{rank}" for name, rank in sorted(self.ranks.items()))


def best_span(chunk: Chunk, query: str) -> int:
    """Index of the span that best matches the query, for previews and deep links.

    Chunks are ~90 s long, so the relevant moment is often not at the start (a
    chunk can open with an ad read and get to the answer 30 s later). This picks
    the span that best covers the query's terms, where a term found in fewer of
    the chunk's spans counts for more ("GPA" beats "resume"). Ties go to the
    earlier span. With no overlap at all (a pure meaning match), it falls back
    to the first span.
    """
    terms = set(tokenize(query))
    if not terms:
        return 0
    span_terms = [set(tokenize(span.text)) for span in chunk.spans]
    spread = {t: sum(t in st for st in span_terms) for t in terms}
    scores = [sum(1 / spread[t] for t in terms & st) for st in span_terms]
    best = max(range(len(scores)), key=lambda i: (scores[i], -i))
    return best if scores[best] > 0 else 0


def reciprocal_rank_fusion(rankings: dict[str, list[int]], k: int = RRF_K) -> list[tuple[int, float, dict]]:
    """Fuse ranked lists of row indexes. Returns (row, score, ranks) best first."""
    scores: dict[int, float] = {}
    ranks: dict[int, dict[str, int]] = {}
    for name, rows in rankings.items():
        for rank, row in enumerate(rows, start=1):
            scores[row] = scores.get(row, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(row, {})[name] = rank
    order = sorted(scores, key=lambda r: (-scores[r], r))
    return [(r, scores[r], ranks[r]) for r in order]


class Retriever:
    def __init__(self, index: Index, embedder: Embedder, cfg: RetrievalConfig) -> None:
        if embedder.signature != index.embedder_signature:
            raise IndexNotReady(
                f"index was built with {index.embedder_signature}, but the config now says "
                f"{embedder.signature}: run `distill index` again"
            )
        self.index = index
        self.embedder = embedder
        self.cfg = cfg
        self._bm25 = BM25Okapi([tokenize(f"{c.title} {c.text}") for c in index.chunks]) if index.chunks else None

    def _vector_ranking(self, query: str) -> list[int]:
        q = self.embedder.embed_query(query)
        sims = self.index.vectors @ q
        top = np.argsort(-sims)[: self.cfg.candidates]
        return [int(i) for i in top]

    def _keyword_ranking(self, query: str) -> list[int]:
        tokens = tokenize(query)
        if not tokens or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokens)
        top = np.argsort(-scores)[: self.cfg.candidates]
        return [int(i) for i in top if scores[i] > 0]  # zero = no query term at all

    def search(self, query: str | list[str], k: int | None = None, mode: str = "hybrid") -> list[Hit]:
        """Search with one query, or several phrasings of the same question.

        With several, every phrasing gets its own vector and keyword ranking and
        they're all fused together: a chunk found by many phrasings rises, and a
        chunk only one phrasing finds (the right word, e.g. "pages" for a
        question about length) still gets in.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not self.index.chunks:
            return []
        queries = [query] if isinstance(query, str) else list(dict.fromkeys(query))
        rankings = {}
        for n, q in enumerate(queries):
            suffix = f" q{n + 1}" if len(queries) > 1 else ""
            if mode in ("hybrid", "vector"):
                rankings["vector" + suffix] = self._vector_ranking(q)
            if mode in ("hybrid", "keyword"):
                rankings["keyword" + suffix] = self._keyword_ranking(q)

        k = k or self.cfg.top_k
        hits: list[Hit] = []
        per_doc: dict[str, int] = {}
        for row, score, ranks in reciprocal_rank_fusion(rankings):
            chunk = self.index.chunks[row]
            if per_doc.get(chunk.doc_id, 0) >= self.cfg.max_per_document:
                continue  # keep results diverse across videos
            per_doc[chunk.doc_id] = per_doc.get(chunk.doc_id, 0) + 1
            hits.append(Hit(chunk=chunk, score=score, ranks=ranks))
            if len(hits) >= k:
                break
        return hits
