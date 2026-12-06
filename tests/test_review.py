"""Resume reading (LaTeX, redaction) and the review pipeline, with no network."""

from types import SimpleNamespace as NS

import pytest

from distill_rag.resume import ResumeError, latex_to_text, layout_notes, load_resume, redact
from distill_rag.review import build_review_request, gather_evidence, plan_topics, uncited_points, Topic
from test_ask import chunks, config, CONFIG_YAML  # noqa: F401  (fixtures)

TEX = r"""
\documentclass[letterpaper,11pt]{article}
\usepackage{newtxtext,newtxmath}
\newcommand{\resumeItem}[1]{\item\small{#1}}
\begin{document}
\begin{center}
  \textbf{\Huge Jane Doe} \\ +1 (555) 123-4567 $|$ \href{mailto:jane@example.com}{\underline{jane@example.com}}
\end{center}
\section{Experience}
  \resumeOneLine{Acme}{Software Engineer Intern}{Jun 2025 -- Aug 2025}
  \begin{itemize}[leftmargin=0.18in]
    \resumeItem{Cut page load time by 40\% with a \textasciitilde5-minute cache, see \href{https://x.dev}{\underline{(live)}}.}
  \end{itemize}\vspace{-5pt}
% a comment that must not appear
\end{document}
"""


def test_latex_becomes_readable_text():
    text = latex_to_text(TEX)
    assert "EXPERIENCE" in text
    assert "Acme | Software Engineer Intern | Jun 2025 – Aug 2025" in text
    assert "- Cut page load time by 40% with a ~5-minute cache, see (live)." in text
    assert "comment" not in text and "5pt" not in text and "leftmargin" not in text


def test_layout_notes_and_redaction(tmp_path):
    assert layout_notes(TEX) == ["base font size 11pt", "font Times"]
    assert redact("call +1 (555) 123-4567 or jane@example.com") == "call [phone] or [email]"
    path = tmp_path / "r.tex"
    path.write_text(TEX.replace("Cut page", "Cut page " + "word " * 60))
    text, notes = load_resume(path)
    assert "[phone]" in text and "[email]" in text and "555" not in text and "jane@" not in text


def test_unsupported_or_empty_resumes_are_rejected(tmp_path):
    (tmp_path / "r.pdf").write_bytes(b"%PDF")
    with pytest.raises(ResumeError, match="isn't supported"):
        load_resume(tmp_path / "r.pdf")
    (tmp_path / "r.txt").write_text("too short")
    with pytest.raises(ResumeError, match="almost no text"):
        load_resume(tmp_path / "r.txt")


def test_plan_parses_topics_and_falls_back(config):
    def client(text):
        return NS(beta=NS(messages=NS(create=lambda **kw: NS(
            content=[NS(type="text", text=text)], stop_reason="end_turn",
            usage=NS(input_tokens=1, output_tokens=1)))))

    topics, _, _ = plan_topics(config, "resume", [], client('{"topics": [{"topic": "Skills", "queries": ["a", "b", "c", "d"]}]}'))
    assert topics == [Topic("Skills", ["a", "b", "c"])]
    topics, _, _ = plan_topics(config, "resume", [], client("garbage"))
    assert len(topics) > 3  # generic topics, so the review still runs


def test_evidence_is_deduplicated_round_robin(chunks):
    a, b = chunks[0], chunks[1]
    by_query = {"t1": [a, b], "t2": [a, b]}
    retriever = NS(search=lambda queries, k: [NS(chunk=c) for c in by_query[queries[0]]][:k])
    got = gather_evidence(retriever, [Topic("x", ["t1"]), Topic("y", ["t2"])], per_topic=2, limit=10)
    assert [c.id for c in got] == [a.id, b.id]
    assert len(gather_evidence(retriever, [Topic("x", ["t1"])], per_topic=2, limit=1)) == 1


def test_review_request_puts_evidence_then_resume(config, chunks):
    req = build_review_request(config, "MY RESUME", ["font Times"], chunks)
    content = req["messages"][0]["content"]
    assert all(b["type"] == "search_result" for b in content[:-1])
    assert "<resume>\nMY RESUME\n</resume>" in content[-1]["text"] and "font Times" in content[-1]["text"]
    assert req["output_config"] == {"effort": "high"} and "temperature" not in req
    assert "leave the point out" in req["system"]


def test_uncited_points_are_found():
    text = "TOP CHANGES\n- Delete skills.[1]\n- Use Arial.\nSKILLS\n- Cut it[2][3]"
    assert uncited_points(text) == ["- Use Arial."]


def test_resume_block_includes_todays_date():
    from datetime import date
    from distill_rag.review import _resume_block

    block = _resume_block("R", [], today=date(2026, 12, 5))
    assert "Today's date is December 5, 2026." in block
