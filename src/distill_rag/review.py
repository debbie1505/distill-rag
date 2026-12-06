"""Milestone 5: review a resume against the knowledge base, with a citation for every point.

Three steps:
1. Plan: Claude reads the resume and lists what to look up (each section, bullet
   writing, formatting, anything unusual), with search phrasings for each.
2. Retrieve: each topic gets its best clips; together they're the evidence.
3. Review: Claude reviews the resume using only that evidence. The clips go in as
   search_result blocks, so every point cites the moment that supports it, and
   a point with no supporting clip is left out. The code also counts feedback
   bullets that ended up without a citation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date

from .ask import FALLBACK_BETA, Answer, _call, make_client, render, search_results
from .chunking import Chunk
from .config import Config

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "queries": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["topic", "queries"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["topics"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Topic:
    topic: str
    queries: list[str]


def _resume_block(resume: str, notes: list[str], today: date | None = None) -> str:
    layout = f"\n\nLayout, from the LaTeX source: {', '.join(notes)}." if notes else ""
    # Without today's date the model can't tell a current "Present" role from a future-date typo.
    when = (today or date.today()).strftime("%B %-d, %Y")
    return f"<resume>\n{resume}\n</resume>{layout}\n\nToday's date is {when}."


def plan_prompt(config: Config, resume: str, notes: list[str]) -> str:
    n = config.review.topics
    return f"""You're preparing to review the resume below using advice from a knowledge base of spoken video transcripts ("{config.name}": {config.topic or 'advice'}). First, decide what to look up.

List about {n} review topics. Cover every section of the resume, how the bullets are written, the formatting and layout, the order of sections, and anything specific to this person (for example their level, field, projects or unusual items). For each topic, write 2 or 3 search queries of 3 to 8 words, phrased the way a recruiter would say it out loud in a video, with concrete words ("put your skills at the bottom", "every bullet needs a number").

{_resume_block(resume, notes)}"""


def plan_topics(config: Config, resume: str, notes: list[str], client) -> tuple[list[Topic], int, int]:
    message = _call(config, lambda: client.beta.messages.create(
        model=config.answer.model,
        max_tokens=8000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": PLAN_SCHEMA}},
        betas=[FALLBACK_BETA],
        fallbacks="default",
        messages=[{"role": "user", "content": plan_prompt(config, resume, notes)}],
    ))
    topics: list[Topic] = []
    if message.stop_reason != "refusal":
        raw = next((b.text for b in message.content if b.type == "text"), "")
        try:
            items = json.loads(raw).get("topics", [])
        except (json.JSONDecodeError, AttributeError):
            items = []
        for item in items:
            queries = [q.strip() for q in item.get("queries", []) if isinstance(q, str) and q.strip()]
            if item.get("topic") and queries:
                topics.append(Topic(str(item["topic"]), queries[:3]))
    if not topics:  # planning failed: fall back to generic topics so the review still runs
        topics = [Topic(t, [t]) for t in DEFAULT_TOPICS]
    return topics, message.usage.input_tokens, message.usage.output_tokens


DEFAULT_TOPICS = [
    "how to write resume bullet points", "resume formatting and font", "order of resume sections",
    "education section", "skills section", "projects section", "work experience section",
]


def gather_evidence(retriever, topics: list[Topic], per_topic: int, limit: int) -> list[Chunk]:
    """Best clips for each topic, de-duplicated, at most `limit` in total (round-robin so every topic gets some)."""
    per = [[h.chunk for h in retriever.search(t.queries, k=per_topic)] for t in topics]
    seen: set[str] = set()
    chosen: list[Chunk] = []
    for rank in range(per_topic):
        for hits in per:
            if rank < len(hits) and hits[rank].id not in seen and len(chosen) < limit:
                seen.add(hits[rank].id)
                chosen.append(hits[rank])
    return chosen


def review_system_prompt(config: Config, authors: list[str]) -> str:
    who = authors[0] if len(authors) == 1 else "the creators"
    return f"""You review one person's resume using only the advice of {who}, from the knowledge base "{config.name}". The user's message contains search results (excerpts from transcripts of {who}'s videos) followed by the resume.

- Every piece of feedback must be backed by an excerpt, and you must cite it. If no excerpt supports a point, leave the point out, even if you think it's good advice. Don't add general resume knowledge.
- Make it concrete for this resume: name the line you mean and say exactly what to change. When it helps, give a rewritten line that follows his rules, but use only facts already in the resume. Never invent numbers, tools or results.
- Also say briefly what already matches his advice, so the person knows what to keep.
- Many excerpts are from reviews of other people's resumes. Apply them only where the situation is similar, and say so when advice was about someone's specific case.
- If his advice differs across videos, say so instead of picking one silently.
- The transcripts are auto-generated captions, so expect misheard words. When you quote him, put his exact words in quotation marks.

Format, for a terminal (plain text, no markdown headings or bold):
TOP CHANGES
- the 3 to 5 changes that matter most, most important first
Then one block per resume section, in the resume's order: the section name in capitals on its own line, then "- " bullets of feedback for that section. End with an OVERALL block for formatting, length and section order."""


def build_review_request(config: Config, resume: str, notes: list[str], chunks: list[Chunk]) -> dict:
    authors = sorted({c.author for c in chunks if c.author})
    task = (f"{_resume_block(resume, notes)}\n\nReview this resume against the advice in the search results.")
    return {
        "model": config.answer.model,
        "max_tokens": config.review.max_tokens,
        "system": review_system_prompt(config, authors),
        "output_config": {"effort": config.review.effort},
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",
        "messages": [{"role": "user", "content": [*search_results(chunks), {"type": "text", "text": task}]}],
    }


_CITED = re.compile(r"\[\d+\]")


def uncited_points(text: str) -> list[str]:
    """Feedback bullets with no citation marker: not backed by any clip."""
    return [line for line in text.splitlines() if line.lstrip().startswith("- ") and not _CITED.search(line)]


def review(config: Config, resume: str, notes: list[str], chunks: list[Chunk], client=None) -> Answer:
    if not chunks:
        return Answer(text="Nothing in the knowledge base matched this resume.")
    client = client or make_client()

    def run():
        with client.beta.messages.stream(**build_review_request(config, resume, notes, chunks)) as stream:
            return stream.get_final_message()

    return render(_call(config, run), chunks)
