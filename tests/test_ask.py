"""Grounded answers: request shape, citation rendering, not-covered and refusals (no network)."""

from types import SimpleNamespace as NS

import pytest

from distill_rag.ask import AnswerError, ask, build_request, render, rewrite_queries
from distill_rag.chunking import chunk_document
from distill_rag.config import ChunkConfig, load_config
from test_formats import youtube_doc

CONFIG_YAML = """
name: Test KB
topic: resume advice
sources:
  - type: youtube
    url: https://www.youtube.com/@Example/videos
answer:
  effort: high
  top_k: 4
"""


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "kb.yaml"
    path.write_text(CONFIG_YAML)
    return load_config(path)


@pytest.fixture
def chunks():
    docs = [
        youtube_doc(["Leave your GPA off unless it is above a three point five.", "That's the rule."], key="Vgpa"),
        youtube_doc(["Keep the resume to one page as a new grad.", "Two pages is too long."], key="Vlen"),
    ]
    cfg = ChunkConfig(target_words=40, overlap_words=0, span_words=6)
    return [c for d in docs for c in chunk_document(d, cfg)]


def text(t, citations=None):
    return NS(type="text", text=t, citations=citations)


def cite(result, block, quote="quoted"):
    return NS(type="search_result_location", search_result_index=result, start_block_index=block,
              end_block_index=block + 1, cited_text=quote)


def message(content, stop_reason="end_turn", iterations=None):
    return NS(content=content, stop_reason=stop_reason, model="claude-opus-5-5",
              usage=NS(input_tokens=3000, output_tokens=200, iterations=iterations))


def test_request_sends_each_chunk_as_a_citable_search_result(config, chunks):
    req = build_request(config, "Should I list my GPA?", chunks)
    blocks = req["messages"][0]["content"]
    results = [b for b in blocks if b["type"] == "search_result"]
    assert len(results) == len(chunks)
    first = results[0]
    assert first["citations"] == {"enabled": True}
    assert first["source"] == chunks[0].url
    assert [b["text"] for b in first["content"]] == [s.text for s in chunks[0].spans]  # one block per span
    assert blocks[-1] == {"type": "text", "text": "Should I list my GPA?"}  # question last, no citations field
    assert req["model"] == "claude-opus-5-5" and req["output_config"] == {"effort": "high"}
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in req and "thinking" not in req
    assert "only from those excerpts" in req["system"]


def test_citations_link_to_the_exact_span(config, chunks):
    msg = message([
        NS(type="thinking", thinking=""),
        text("Only list it above a 3.5.", [cite(0, 0, "Leave your GPA off")]),
        text(" Keep it to one page.", [cite(1, 0), cite(0, 0)]),
    ])
    answer = render(msg, chunks)
    assert answer.text == "Only list it above a 3.5.[1] Keep it to one page.[2][1]"
    assert [s.number for s in answer.sources] == [1, 2]
    assert answer.sources[0].link == chunks[0].spans[0].link
    assert answer.sources[0].quote == "Leave your GPA off"
    assert answer.grounded
    assert answer.cost == pytest.approx((3000 * 4 + 200 * 20) / 1e6)


def test_answer_without_citations_is_not_grounded(config, chunks):
    answer = render(message([text("He doesn't cover salary negotiation in these clips.")]), chunks)
    assert not answer.grounded and answer.sources == []


def test_refusal_raises(chunks):
    with pytest.raises(AnswerError):
        render(message([], stop_reason="refusal"), chunks)


def test_fallback_is_reported(chunks):
    msg = message([text("x", [cite(0, 0)])], iterations=[NS(type="message"), NS(type="fallback_message")])
    assert render(msg, chunks).fallback_model == "claude-opus-5-5"


def test_ask_streams_the_request_and_renders(config, chunks):
    sent = {}

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            return message([text("Above 3.5 only.", [cite(0, 1)])])

    def stream(**kwargs):
        sent.update(kwargs)
        return Stream()

    client = NS(beta=NS(messages=NS(stream=stream)))
    answer = ask(config, "GPA?", chunks, client=client)
    assert sent["messages"][0]["content"][-1]["text"] == "GPA?"
    assert answer.sources[0].link == chunks[0].spans[1].link


def test_no_clips_means_no_api_call(config):
    answer = ask(config, "anything", [], client=object())
    assert not answer.grounded


def test_bad_effort_is_a_config_error(tmp_path):
    from distill_rag.config import ConfigError

    path = tmp_path / "kb.yaml"
    path.write_text(CONFIG_YAML.replace("effort: high", "effort: extreme"))
    with pytest.raises(ConfigError, match="effort"):
        load_config(path)


# --- query rewriting -------------------------------------------------------------

def rewrite_client(reply_text, sent, stop_reason="end_turn"):
    def create(**kwargs):
        sent.update(kwargs)
        return NS(content=[NS(type="thinking", thinking=""), NS(type="text", text=reply_text)],
                  stop_reason=stop_reason, usage=NS(input_tokens=200, output_tokens=40))
    return NS(beta=NS(messages=NS(create=create)))


def test_rewrites_come_after_the_original_question(config):
    sent = {}
    client = rewrite_client('{"queries": ["how many pages resume", "one page or two pages", "how many pages resume"]}', sent)
    queries, tokens_in, tokens_out = rewrite_queries(config, "how long should my resume be?", client)
    assert queries == ["how long should my resume be?", "how many pages resume", "one page or two pages"]
    assert (tokens_in, tokens_out) == (200, 40)
    fmt = sent["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["required"] == ["queries"]
    assert sent["output_config"]["effort"] == "low"
    assert "3 short search queries" in sent["messages"][0]["content"]


def test_bad_rewrite_reply_falls_back_to_the_question(config):
    queries, _, _ = rewrite_queries(config, "q?", rewrite_client("not json", {}))
    assert queries == ["q?"]
    queries, _, _ = rewrite_queries(config, "q?", rewrite_client("", {}, stop_reason="refusal"))
    assert queries == ["q?"]


def test_rewrites_can_be_turned_off(tmp_path):
    path = tmp_path / "kb.yaml"
    path.write_text(CONFIG_YAML + "  rewrites: 0\n")
    queries, tokens_in, _ = rewrite_queries(load_config(path), "q?", client=object())  # no API call
    assert queries == ["q?"] and tokens_in == 0
