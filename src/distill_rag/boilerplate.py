"""De-duplicate boilerplate: long stretches of text that repeat across many documents.

Creators repeat themselves: the same intro ("Corporate recruiter here to show
you..."), the same membership plug, the same outro. That text matches every
question a little, so it crowds out real answers and dilutes the embeddings of
the chunks it sits in.

Detection is source-agnostic, with no hardcoded phrases:
1. Split every document into overlapping 8-word shingles.
2. A shingle is *common* if it appears in at least `min_doc_fraction` of the
   documents (and in at least `min_docs` of them).
3. Only a *long* run of common words (>= `min_run_words`, ~10 s of speech)
   counts as boilerplate. A creator's short catchphrases ("take direction and
   criticism") repeat across videos too, but they are real advice and much
   shorter than an intro or an ad read, so they survive.
4. Keep the first copy, drop the repeats. Repeated text isn't always noise:
   this creator re-explains "Bob" (his name for the resume screener) in many
   videos, and that's real advice. Deleting every copy would erase it from the
   knowledge base; keeping one copy (in the first document that has it, in
   stable id order) keeps the advice and still stops 15 near-identical copies
   from crowding out other results. A segment mostly inside a dropped repeat
   is removed.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .config import BoilerplateConfig
from .models import Document

_WORD = re.compile(r"[a-z0-9']+")


@dataclass
class BoilerplateReport:
    documents: int = 0
    total_words: int = 0
    removed_words: int = 0
    removed_segments: int = 0
    affected_documents: int = 0
    examples: list[tuple[str, str, str]] = field(default_factory=list)  # (title, label, text)

    @property
    def removed_fraction(self) -> float:
        return self.removed_words / self.total_words if self.total_words else 0.0


def _tokens(doc: Document) -> tuple[list[str], list[int]]:
    """Normalized words of a document, and the segment index each word came from."""
    words, owners = [], []
    for i, seg in enumerate(doc.segments):
        for w in _WORD.findall(seg.text.lower()):
            words.append(w)
            owners.append(i)
    return words, owners


def _shingles(words: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def strip_boilerplate(docs: list[Document], cfg: BoilerplateConfig, max_examples: int = 5) -> tuple[list[Document], BoilerplateReport]:
    """Return copies of `docs` without boilerplate segments, plus what was removed."""
    report = BoilerplateReport(documents=len(docs))
    tokenized = [_tokens(d) for d in docs]
    report.total_words = sum(len(w) for w, _ in tokenized)

    threshold = max(cfg.min_docs, math.ceil(cfg.min_doc_fraction * len(docs)))
    if not cfg.enabled or len(docs) < threshold:
        return docs, report  # too few documents to tell repetition from coincidence

    n = cfg.shingle_words
    doc_freq: Counter = Counter()
    owner: dict[tuple[str, ...], int] = {}  # shingle -> first document (by index) that contains it
    for d, (words, _) in enumerate(tokenized):
        shingles = set(_shingles(words, n))
        doc_freq.update(shingles)
        for sh in shingles:
            owner.setdefault(sh, d)

    cleaned: list[Document] = []
    for d, (doc, (words, owners)) in enumerate(zip(docs, tokenized)):
        shingles = _shingles(words, n)
        # Mark words covered by a common shingle that an *earlier* document already has.
        # The first document with a given stretch keeps it; later copies are repeats.
        covered = [False] * len(words)
        for i, sh in enumerate(shingles):
            if doc_freq[sh] >= threshold and owner[sh] != d:
                covered[i : i + n] = [True] * n

        removed = [False] * len(words)  # words inside a long enough repeated run
        i = 0
        while i < len(words):
            if not covered[i]:
                i += 1
                continue
            j = i
            while j < len(words) and covered[j]:
                j += 1
            if j - i >= cfg.min_run_words:
                removed[i:j] = [True] * (j - i)
            i = j

        if not any(removed):
            cleaned.append(doc)
            continue

        per_segment_total: Counter = Counter(owners)
        per_segment_removed: Counter = Counter(o for o, r in zip(owners, removed) if r)
        drop = {s for s, k in per_segment_removed.items() if k / per_segment_total[s] >= 0.5}
        kept = [seg for s, seg in enumerate(doc.segments) if s not in drop]

        report.affected_documents += 1
        report.removed_segments += len(drop)
        report.removed_words += sum(per_segment_total[s] for s in drop)
        if len(report.examples) < max_examples and drop:
            first = min(drop)
            run = [doc.segments[s].text for s in sorted(drop)][:6]
            report.examples.append((doc.title, doc.segments[first].label, " ".join(run)))
        cleaned.append(dataclasses.replace(doc, segments=kept))
    return cleaned, report
