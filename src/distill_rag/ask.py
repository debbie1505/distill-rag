"""Milestone 4: grounded answers with citations.

Retrieval finds the clips; Claude writes the answer from those clips only.

Each retrieved chunk is sent as a `search_result` content block, and each of its
~30-word spans is one text block inside it. Citations on search results point at
a range of text blocks (`start_block_index`), so every citation maps back to a
span, and every span has its own timestamp link. That's how an answer sentence
links to the exact moment in the video, not just the video.

"Not covered" is handled two ways:
- the system prompt tells Claude to say so instead of filling the gap with
  general knowledge, and
- the code checks: an answer with no citations isn't grounded in anything, so
  it's flagged, whatever it says.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .chunking import Chunk
from .config import AnswerConfig, Config

# Per million tokens (input, output), for the cost line. Unknown models show tokens only.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnswerError(RuntimeError):
    """The model couldn't be reached or refused; the message says what to do."""


@dataclass(frozen=True)
class Source:
    number: int
    title: str
    label: str  # e.g. "16:09"
    link: str  # deep link to that moment
    quote: str  # the transcript text Claude cited
    chunk_id: str = ""  # which retrieved chunk it came from


@dataclass
class Answer:
    text: str  # answer with [n] markers after cited sentences
    sources: list[Source] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    fallback_model: str | None = None  # set if a fallback model served the answer
    stop_reason: str = ""

    @property
    def grounded(self) -> bool:
        return bool(self.sources)

    @property
    def cost(self) -> float | None:
        price = PRICES.get(self.model)
        if price is None:
            return None
        return (self.input_tokens * price[0] + self.output_tokens * price[1]) / 1e6


def system_prompt(config: Config, authors: list[str]) -> str:
    who = authors[0] if len(authors) == 1 else "the creators"
    topic = f" The topic is {config.topic}." if config.topic else ""
    return f"""You answer questions for one person using a knowledge base called "{config.name}".{topic}

The user's message contains search results: excerpts from transcripts of what {who} said. Answer only from those excerpts.

- Base every statement on the search results and cite them. Don't add your own advice or general knowledge, even when you're confident it's right: the point of this tool is to know what {who} said, not what is generally true.
- If the excerpts don't answer the question, say plainly that {who} doesn't cover it in the clips that were found. If something in them is closely related, mention it in one sentence, then stop. Never guess.
- If {who} says different things in different videos, give both and say they differ.
- Many videos review a specific viewer's resume. When advice is about that person's situation, say so; prefer the general rules {who} states.
- The transcripts are auto-generated captions of speech, so expect misheard words and filler. Report the meaning, not the typos.
- When you use his exact words, put them in quotation marks; otherwise paraphrase.
- Lead with the direct answer in a sentence or two, then the supporting points. Keep it short.
- The answer is shown in a terminal: write plain text. Simple "- " bullets are fine, but no headings, bold or other markdown."""


def search_results(chunks: list[Chunk]) -> list[dict]:
    """One search_result block per chunk, one text block per span (the citable unit)."""
    return [
        {
            "type": "search_result",
            "source": chunk.url,
            "title": chunk.title,
            "content": [{"type": "text", "text": span.text} for span in chunk.spans],
            "citations": {"enabled": True},
        }
        for chunk in chunks
    ]


def build_request(config: Config, question: str, chunks: list[Chunk]) -> dict:
    cfg: AnswerConfig = config.answer
    authors = sorted({c.author for c in chunks if c.author})
    return {
        "model": cfg.model,
        "max_tokens": cfg.max_tokens,
        "system": system_prompt(config, authors),
        "output_config": {"effort": cfg.effort},
        "betas": [FALLBACK_BETA],
        "fallbacks": "default",  # if the model declines, the API retries on its default fallback model
        "messages": [
            {
                "role": "user",
                # Search results first, the question last.
                "content": [*search_results(chunks), {"type": "text", "text": question}],
            }
        ],
    }


def render(message, chunks: list[Chunk]) -> Answer:
    """Turn the response into answer text with [n] markers and a numbered source list."""
    if message.stop_reason == "refusal":
        raise AnswerError("the model declined to answer this question")

    numbers: dict[tuple[int, int], int] = {}
    sources: list[Source] = []
    parts: list[str] = []
    for block in message.content:
        if block.type != "text":
            continue  # thinking and fallback blocks aren't part of the answer
        marks = []
        for cite in getattr(block, "citations", None) or []:
            if getattr(cite, "type", "") != "search_result_location":
                continue
            key = (cite.search_result_index, cite.start_block_index)
            if key not in numbers:
                chunk = chunks[cite.search_result_index]
                span = chunk.spans[cite.start_block_index]
                numbers[key] = len(sources) + 1
                sources.append(Source(numbers[key], chunk.title, span.label, span.link, cite.cited_text.strip(), chunk.id))
            if numbers[key] not in marks:
                marks.append(numbers[key])
        # Put the markers right after the cited words, before any trailing line break.
        body = block.text.rstrip()
        trailing = block.text[len(body):]
        parts.append(body + "".join(f"[{n}]" for n in marks) + trailing if marks else block.text)

    usage = message.usage
    fallback = None
    if any(getattr(it, "type", "") == "fallback_message" for it in (getattr(usage, "iterations", None) or [])):
        fallback = message.model
    return Answer(
        text="".join(parts).strip(),
        sources=sources,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        model=message.model,
        fallback_model=fallback,
        stop_reason=message.stop_reason or "",
    )


def make_client():
    import anthropic

    return anthropic.Anthropic()


def _call(config: Config, fn):
    """Run one API call, turning SDK errors into an AnswerError that says what to do."""
    import anthropic

    try:
        return fn()
    except anthropic.AuthenticationError as exc:
        raise AnswerError("the Anthropic API key was rejected; check ANTHROPIC_API_KEY") from exc
    except anthropic.PermissionDeniedError as exc:
        raise AnswerError(f"the API key can't use {config.answer.model}: {exc.message}") from exc
    except anthropic.NotFoundError as exc:
        raise AnswerError(f"unknown model {config.answer.model!r}; check `answer.model` in the config") from exc
    except anthropic.RateLimitError as exc:
        raise AnswerError("still rate limited after retries; wait a minute and try again") from exc
    except anthropic.BadRequestError as exc:
        raise AnswerError(f"the API rejected the request: {exc.message}") from exc
    except anthropic.APIStatusError as exc:
        raise AnswerError(f"API error {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise AnswerError("couldn't reach the Anthropic API; check your connection") from exc
    except (anthropic.AnthropicError, TypeError) as exc:
        # With no credentials at all, the SDK raises TypeError("Could not resolve authentication method...").
        if isinstance(exc, TypeError) and "authentication" not in str(exc):
            raise
        raise AnswerError(
            "no Anthropic credentials found: add `export ANTHROPIC_API_KEY=...` to ~/.zshrc "
            "and open a new terminal"
        ) from exc


# --- query rewriting ----------------------------------------------------------
#
# People ask "how long should my resume be?"; the creator says "two pages, three
# pages, it doesn't matter". Keyword search needs his words, and even vector
# search ranks a clip higher when the query is phrased like the clip. So before
# searching, Claude writes a few search phrasings in the way the creator would
# say it out loud. The original question is always searched too.

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


def rewrite_prompt(config: Config, question: str, n: int) -> str:
    topic = f" about {config.topic}" if config.topic else ""
    return f"""A search index holds transcripts of spoken videos{topic} (knowledge base: "{config.name}").
Write {n} short search queries that would find the parts of the transcripts that answer the question below.

- Phrase them the way someone would say it out loud in a video, with the concrete words they'd likely use, not the abstract words of the question. For "what should my LinkedIn headline say", good queries are "your headline should say", "put your job title in the headline" and "LinkedIn headline example".
- Cover different angles or wordings; don't repeat the question.
- Each query is 3 to 8 words.

Question: {question}"""


def rewrite_queries(config: Config, question: str, client=None) -> tuple[list[str], int, int]:
    """Search phrasings for `question` (the question itself first), plus tokens used."""
    n = config.answer.rewrites
    if n <= 0:
        return [question], 0, 0
    client = client or make_client()
    message = _call(config, lambda: client.beta.messages.create(
        model=config.answer.model,
        max_tokens=4000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": REWRITE_SCHEMA}},
        betas=[FALLBACK_BETA],
        fallbacks="default",
        messages=[{"role": "user", "content": rewrite_prompt(config, question, n)}],
    ))
    queries = [question]
    if message.stop_reason != "refusal":
        raw = next((b.text for b in message.content if b.type == "text"), "")
        try:
            extra = json.loads(raw).get("queries", [])
        except (json.JSONDecodeError, AttributeError):
            extra = []  # fall back to the plain question rather than failing the whole answer
        queries += [q.strip() for q in extra if isinstance(q, str) and q.strip()][:n]
    return list(dict.fromkeys(queries)), message.usage.input_tokens, message.usage.output_tokens


# --- answering -----------------------------------------------------------------

def ask(config: Config, question: str, chunks: list[Chunk], client=None) -> Answer:
    """Ask Claude to answer `question` from `chunks` only."""
    if not chunks:
        return Answer(text="Nothing in the knowledge base matched this question.")

    client = client or make_client()

    def run():
        with client.beta.messages.stream(**build_request(config, question, chunks)) as stream:
            return stream.get_final_message()

    return render(_call(config, run), chunks)


@dataclass
class QA:
    """Everything one `distill ask` produced: what was searched, what was found, the answer."""
    question: str
    queries: list[str]
    chunks: list[Chunk]
    answer: Answer


def answer_question(config: Config, retriever, question: str, client=None, k: int | None = None,
                    log=lambda _msg: None) -> QA:
    """The whole `distill ask` pipeline: rewrite, search, answer. The eval calls this too."""
    client = client or make_client()
    queries, rw_in, rw_out = rewrite_queries(config, question, client)
    if len(queries) > 1:
        log("Searching for: " + "; ".join(f'"{q}"' for q in queries))
    hits = retriever.search(queries, k=k or config.answer.top_k)
    log(f"{len(hits)} clips found in {config.name}, asking {config.answer.model}...\n")
    chunks = [h.chunk for h in hits]
    answer = ask(config, question, chunks, client=client)
    answer.input_tokens += rw_in
    answer.output_tokens += rw_out
    return QA(question, queries, chunks, answer)
