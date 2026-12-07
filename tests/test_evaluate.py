"""The eval's own graders, checked before any paid run: oracle, null and tricky cases."""

from types import SimpleNamespace as NS

import pytest

from distill_rag.ask import Answer, QA, Source
from distill_rag.evaluate import (EvalError, RunDir, first_match_rank, grade_answer, load_cases, says_not_covered,
                                  summarize, wilson)


@pytest.mark.parametrize("text, expected", [
    # real answers from `distill ask`
    ("Headless Headhunter doesn't say how long (for example, how many pages) a new grad resume should be "
     "in the clips that were found.\n\nThe closest related point is...", True),
    ("Headless Headhunter doesn't cover negotiating equity at a startup in the clips that were found.", True),
    ("Generally, include your GPA if it's 3.5 or higher; otherwise, leave it off.", False),
    # "doesn't matter" is an answer, not a refusal
    ("Headless Headhunter says length doesn't matter, for new grads or anyone.", False),
    ("He doesn't talk about mock interviews in these clips.", True),
    ("Cover letters don't matter much to him: he says nobody reads them.[1]", False),
    # only the first sentence counts: a caveat later on isn't a refusal
    ("Use Arial.[1] He doesn't cover other fonts in detail.", False),
    ("", False),
])
def test_not_covered_detector(text, expected):
    assert says_not_covered(text) is expected


def chunk(cid, text):
    return NS(id=cid, title="A video", text=text)


CASES_YAML = """
cases:
  - id: length
    question: How long should my resume be?
    expect: answer
    evidence: "pages?.{0,40}doesn't matter"
    tags: [format]
  - id: wear
    question: What should I wear?
    expect: not_covered
"""


@pytest.fixture
def cases(tmp_path):
    p = tmp_path / "e.yaml"
    p.write_text(CASES_YAML)
    return {c.id: c for c in load_cases(p)}


def qa(text, cited_ids, chunks):
    sources = [Source(i + 1, "t", "0:01", "l", "q", cid) for i, cid in enumerate(cited_ids)]
    return QA("q", ["q"], chunks, Answer(text=text, sources=sources))


def test_oracle_and_null_answers(cases):
    good, other = chunk("a#1", "two pages, it doesn't matter"), chunk("b#1", "use Arial")
    oracle = grade_answer(cases["length"], qa("Length doesn't matter.[1]", ["a#1"], [good, other]))
    assert oracle == {"correct": 1.0, "answered": 1.0, "said_not_covered": 0.0, "right_clip": 1.0}
    wrong_clip = grade_answer(cases["length"], qa("Use Arial.[1]", ["b#1"], [good, other]))
    assert wrong_clip["correct"] == 1.0 and wrong_clip["right_clip"] == 0.0
    null = grade_answer(cases["length"], qa("", [], [good]))
    assert null["correct"] == 0.0 and null["right_clip"] == 0.0
    refused = grade_answer(cases["length"], qa("He doesn't cover resume length.", [], [good]))
    assert refused["correct"] == 0.0


def test_not_covered_cases(cases):
    declined = grade_answer(cases["wear"], qa("He doesn't talk about what to wear.", [], []))
    assert declined["correct"] == 1.0 and declined["right_clip"] is None
    guessed = grade_answer(cases["wear"], qa("Wear a suit.[1]", ["x#1"], [chunk("x#1", "suit")]))
    assert guessed["correct"] == 0.0 and guessed["answered"] == 1.0


def test_first_match_rank(cases):
    chunks = [chunk("a", "use Arial"), chunk("b", "3 pages it doesn't matter")]
    assert first_match_rank(cases["length"], chunks) == 2
    assert first_match_rank(cases["length"], chunks[:1]) is None


def test_case_file_validation(tmp_path):
    p = tmp_path / "e.yaml"
    p.write_text("cases:\n  - id: x\n    question: q\n    expect: answer\n")
    with pytest.raises(EvalError, match="evidence"):
        load_cases(p)
    p.write_text("cases:\n  - id: x\n    question: q\n    expect: maybe\n")
    with pytest.raises(EvalError, match="expect"):
        load_cases(p)


def test_real_eval_file_loads():
    cases = load_cases("evals/headless-headhunter.yaml")
    assert len(cases) == 30 and sum(c.expect == "not_covered" for c in cases) == 8


def test_results_resume_and_summary(tmp_path):
    run = RunDir(tmp_path / "baseline")
    row = {"prompt_id": "a", "prompt": "q", "tags": ["answer"], "status": "ok", "latency_s": 1.0, "cost_usd": 0.05,
           "grade": {"correct": 1.0, "answered": 1.0, "said_not_covered": 0.0, "right_clip": 1.0}}
    run.write(row, [{"role": "user", "content": "q"}])
    assert RunDir(tmp_path / "baseline").done() == {"a"}  # a rerun skips it
    lines = summarize(run.rows(), "answers")
    assert any("overall correct" in l and "100%" in l for l in lines)
    assert RunDir(tmp_path / "baseline", fresh=True).done() == set()


def test_wilson_interval_is_wide_for_small_samples():
    lo, hi = wilson(5, 5)
    assert hi == 1.0 and lo < 0.6
