"""Milestone 6: measure retrieval and answering against a hand-checked question set.

Two parts, graded with plain code (no judge model), so a score never depends on
another model's opinion:

retrieval  For each answerable question: does the top k contain a chunk matching
           the case's evidence regex (hit@k), and how high is the first one
           (reciprocal rank)? Run four ways: vector, keyword, hybrid, and hybrid
           with query rewriting (the real `distill ask` search).
answers    Every question through the real `distill ask` pipeline. Answerable:
           did it answer with citations, and does a citation come from a chunk
           matching the evidence? Not covered: did it say so?

Output goes to <data>/<kb>/evals/<part>/<variant>/ in the layout the eval report
builder reads: results.jsonl (one row per case, written as it finishes),
traces/<id>_rep0.json and errors.jsonl. Rerunning skips cases already in
results.jsonl, so an interrupted run resumes; --fresh starts over.
"""

from __future__ import annotations

import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .ask import PRICES, AnswerError, answer_question, rewrite_queries

EXPECTS = ("answer", "not_covered")
SEARCH_MODES = ("vector", "keyword", "hybrid", "rewrite")  # "rewrite" = hybrid + query rewriting


class EvalError(ValueError):
    pass


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    expect: str
    evidence: re.Pattern | None = None
    tags: list[str] = field(default_factory=list)

    def matches(self, text: str) -> bool:
        return bool(self.evidence and self.evidence.search(text))


def load_cases(path: str | Path) -> list[Case]:
    path = Path(path)
    if not path.is_file():
        raise EvalError(f"eval file not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    cases, seen = [], set()
    for i, c in enumerate(raw.get("cases") or []):
        where = f"{path}: cases[{i}]"
        cid, question, expect = c.get("id"), c.get("question"), c.get("expect")
        if not (cid and question and expect in EXPECTS):
            raise EvalError(f"{where} needs an id, a question and expect: answer | not_covered")
        if cid in seen:
            raise EvalError(f"{where}: duplicate id {cid!r}")
        seen.add(cid)
        evidence = None
        if expect == "answer":
            if not c.get("evidence"):
                raise EvalError(f"{where} ({cid}): an answerable case needs an evidence regex")
            try:
                evidence = re.compile(c["evidence"], re.I)
            except re.error as exc:
                raise EvalError(f"{where} ({cid}): bad evidence regex: {exc}") from exc
        cases.append(Case(cid, str(question), expect, evidence, [str(t) for t in c.get("tags") or []]))
    if not cases:
        raise EvalError(f"{path} has no cases")
    return cases


# --- grading ---------------------------------------------------------------------

# The answer prompt asks for a plain "X doesn't cover this" when the clips don't answer.
_NOT_COVERED = re.compile(
    r"\b(doesn't|does not|didn't|did not|never)\b[^.\n]{0,80}\b(cover|address|say|discuss|mention|talk|give|answer|offer)"
    r"|\bnot covered\b|\bisn't covered\b|\bnothing (in|about)\b",
    re.I,
)


def says_not_covered(text: str) -> bool:
    """True if the answer's first sentence says the topic isn't covered."""
    plain = re.sub(r"\[\d+\]", "", text.strip())  # "Arial.[1] He..." must still split after "Arial."
    first = re.split(r"(?<=[.!?])\s|\n", plain, maxsplit=1)[0]
    return bool(_NOT_COVERED.search(first))


def first_match_rank(case: Case, chunks) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if case.matches(f"{chunk.title} {chunk.text}"):
            return rank
    return None


def grade_answer(case: Case, qa) -> dict:
    answer = qa.answer
    declined = says_not_covered(answer.text)
    answered = answer.grounded and not declined
    if case.expect == "not_covered":
        return {"correct": float(declined), "answered": float(answered), "said_not_covered": float(declined),
                "right_clip": None}
    by_id = {c.id: c for c in qa.chunks}
    cited = [by_id[s.chunk_id] for s in answer.sources if s.chunk_id in by_id]
    right = any(case.matches(f"{c.title} {c.text}") for c in cited)
    return {"correct": float(answered), "answered": float(answered), "said_not_covered": float(declined),
            "right_clip": float(answered and right)}


# --- results on disk -----------------------------------------------------------------

class RunDir:
    def __init__(self, root: Path, fresh: bool = False) -> None:
        self.root = root
        self.results = root / "results.jsonl"
        self.errors = root / "errors.jsonl"
        (root / "traces").mkdir(parents=True, exist_ok=True)
        if fresh:
            for p in (self.results, self.errors):
                p.unlink(missing_ok=True)
            for p in (root / "traces").glob("*.json"):
                p.unlink()

    def done(self) -> set[str]:
        if not self.results.is_file():
            return set()
        return {json.loads(line)["prompt_id"] for line in self.results.read_text().splitlines() if line.strip()}

    def rows(self) -> list[dict]:
        if not self.results.is_file():
            return []
        return [json.loads(line) for line in self.results.read_text().splitlines() if line.strip()]

    def write(self, row: dict, trace: list[dict]) -> None:
        (self.root / "traces" / f"{row['prompt_id']}_rep0.json").write_text(json.dumps(trace, indent=1, ensure_ascii=False))
        with self.results.open("a", encoding="utf-8") as f:  # one row per finished case: a crash keeps the rest
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def error(self, case_id: str, cls: str, message: str) -> None:
        with self.errors.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"prompt_id": case_id, "rep": 0, "class": cls, "error": message[:500],
                                "at": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")


def write_state(flow: Path, part: str) -> None:
    """Metric declarations for the report builder (`_state.json` in the flow dir)."""
    if part == "retrieval":
        metrics = [{"id": f"hit_{m}", "label": f"hit@k {m}"[:14], "kind": "binary"} for m in reversed(SEARCH_MODES)]
        metrics += [{"id": f"rr_{m}", "label": f"MRR {m}"[:14], "kind": "float", "scale": 1} for m in reversed(SEARCH_MODES)]
        perf = [{"id": "latency_s", "label": "time", "unit": "s"}, {"id": "cost_usd", "label": "cost", "unit": "$"}]
    else:
        metrics = [
            {"id": "correct", "label": "correct", "kind": "binary"},
            {"id": "right_clip", "label": "right clip", "kind": "binary"},
            {"id": "answered", "label": "answered", "kind": "binary"},
            {"id": "said_not_covered", "label": "not covered", "kind": "binary"},
        ]
        perf = [{"id": "latency_s", "label": "time", "unit": "s"}, {"id": "cost_usd", "label": "cost", "unit": "$"},
                {"id": "in_tokens", "label": "in"}, {"id": "out_tokens", "label": "out"}]
    prices = {m: {"in": p[0], "out": p[1]} for m, p in PRICES.items()}
    flow.mkdir(parents=True, exist_ok=True)
    (flow / "_state.json").write_text(json.dumps({"metrics": metrics, "perf_fields": perf, "prices": prices}, indent=1))


def _cost(model: str, usage: dict) -> float | None:
    p = PRICES.get(model)
    return None if p is None else (usage.get("input_tokens", 0) * p[0] + usage.get("output_tokens", 0) * p[1]) / 1e6


# --- runners ----------------------------------------------------------------------------

def run_retrieval(config, retriever, cases: list[Case], run: RunDir, client, k: int, log=print) -> None:
    done = run.done()
    for case in cases:
        if case.expect != "answer" or case.id in done:
            continue
        t0 = time.time()
        try:
            queries, rw_in, rw_out = rewrite_queries(config, case.question, client)
        except AnswerError as exc:
            run.error(case.id, "api_error", str(exc))
            log(f"  {case.id:16} ERROR {exc}")
            continue
        results = {
            "vector": retriever.search(case.question, k=k, mode="vector"),
            "keyword": retriever.search(case.question, k=k, mode="keyword"),
            "hybrid": retriever.search(case.question, k=k, mode="hybrid"),
            "rewrite": retriever.search(queries, k=k, mode="hybrid"),
        }
        grade = {}
        for mode, hits in results.items():
            rank = first_match_rank(case, [h.chunk for h in hits])
            grade[f"hit_{mode}"] = 1.0 if rank else 0.0
            grade[f"rr_{mode}"] = 1.0 / rank if rank else 0.0
        usage = {"input_tokens": rw_in, "output_tokens": rw_out}
        row = {
            "prompt_id": case.id, "prompt": case.question, "tags": case.tags, "status": "ok",
            "stop_reason": "end_turn", "grade": grade, "model": config.answer.model, "usage": usage,
            "cost_usd": _cost(config.answer.model, usage), "latency_s": round(time.time() - t0, 2),
            "meta": {"queries": queries, "k": k,
                     "top": {m: [f"{h.chunk.title} [{h.chunk.label}]" for h in hits] for m, hits in results.items()}},
        }
        trace = [
            {"role": "user", "content": case.question},
            {"role": "assistant", "content": "Search phrasings: " + "; ".join(queries) + "\n\n" + "\n\n".join(
                f"{mode} (first match at rank {first_match_rank(case, [h.chunk for h in hits]) or '-'}):\n"
                + "\n".join(f"  {i}. {h.chunk.title} [{h.chunk.label}] {h.chunk.link}" for i, h in enumerate(hits, 1))
                for mode, hits in results.items())},
        ]
        run.write(row, trace)
        marks = " ".join(f"{m}={'Y' if grade[f'hit_{m}'] else '.'}" for m in SEARCH_MODES)
        log(f"  {case.id:16} {marks}")


def run_answers(config, retriever, cases: list[Case], run: RunDir, client, workers: int = 4,
                timeout_s: float = 300, log=print) -> None:
    done = run.done()
    todo = [c for c in cases if c.id not in done]

    def one(case: Case):
        t0 = time.time()
        qa = answer_question(config, retriever, case.question, client=client)
        return qa, time.time() - t0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {case.id: (case, pool.submit(one, case)) for case in todo}
        for cid, (case, fut) in futures.items():
            try:
                qa, seconds = fut.result(timeout=timeout_s)  # wall-clock ceiling per case
            except FutureTimeout:
                run.error(cid, "timeout", f"no answer within {timeout_s:.0f}s")
                log(f"  {cid:16} TIMEOUT")
                continue
            except AnswerError as exc:
                cls = "refusal" if "declined" in str(exc) else "api_error"
                run.error(cid, cls, str(exc))
                log(f"  {cid:16} ERROR ({cls}) {exc}")
                continue
            a = qa.answer
            truncated = a.stop_reason == "max_tokens"
            usage = {"input_tokens": a.input_tokens, "output_tokens": a.output_tokens}
            grade = grade_answer(case, qa)
            row = {
                "prompt_id": cid, "prompt": case.question, "tags": [case.expect, *case.tags],
                "status": "truncated" if truncated else "ok", "stop_reason": a.stop_reason,
                "grade": grade, "model": a.model, "usage": usage, "cost_usd": _cost(a.model, usage),
                "in_tokens": a.input_tokens, "out_tokens": a.output_tokens, "latency_s": round(seconds, 2),
                "meta": {"queries": qa.queries, "citations": len(a.sources), "fallback_model": a.fallback_model},
            }
            sources = "\n".join(f"[{s.number}] {s.title} [{s.label}] {s.link}" for s in a.sources)
            trace = [
                {"role": "user", "content": case.question},
                {"role": "tool_call", "name": "search", "content": json.dumps({"queries": qa.queries}, indent=1)},
                {"role": "tool_result", "content": "\n".join(f"{c.title} [{c.label}] {c.link}" for c in qa.chunks)},
                {"role": "assistant", "content": a.text + ("\n\nSources:\n" + sources if sources else "")},
            ]
            run.write(row, trace)
            verdict = "PASS" if grade["correct"] else "FAIL"
            log(f"  {cid:16} {verdict}  expect={case.expect:11} answered={int(grade['answered'])} "
                f"right_clip={'-' if grade['right_clip'] is None else int(grade['right_clip'])} "
                f"${row['cost_usd'] or 0:.3f} {seconds:.0f}s")


# --- summary --------------------------------------------------------------------------

def wilson(passed: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a pass rate; honest about small samples."""
    if n == 0:
        return (0.0, 0.0)
    p = passed / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarize(rows: list[dict], part: str) -> list[str]:
    rows = [r for r in rows if r.get("status") == "ok"]
    lines = []

    def rate(label: str, values: list[float]) -> None:
        if not values:
            return
        passed = sum(values)
        lo, hi = wilson(passed, len(values))
        lines.append(f"  {label:34} {passed / len(values):6.0%}  ({passed:.0f}/{len(values)}, 95% CI {lo:.0%}-{hi:.0%})")

    if part == "retrieval":
        k = rows[0]["meta"]["k"] if rows else "k"
        lines.append(f"Retrieval: is a clip with the answer in the top {k}?")
        for m in SEARCH_MODES:
            label = "hybrid + rewriting" if m == "rewrite" else m
            rate(f"hit@{k} {label}", [r["grade"][f"hit_{m}"] for r in rows])
        lines.append("  mean reciprocal rank (1.0 = always first): " + ", ".join(
            f"{('hybrid+rewrite' if m == 'rewrite' else m)} {sum(r['grade'][f'rr_{m}'] for r in rows) / max(len(rows), 1):.2f}"
            for m in SEARCH_MODES))
        hard = [r for r in rows if "hard" in r["tags"]]
        if hard:
            rate("hard cases, hybrid + rewriting", [r["grade"]["hit_rewrite"] for r in hard])
            rate("hard cases, hybrid alone", [r["grade"]["hit_hybrid"] for r in hard])
    else:
        ans = [r for r in rows if r["tags"][0] == "answer"]
        nc = [r for r in rows if r["tags"][0] == "not_covered"]
        lines.append("Answers (`distill ask` end to end):")
        rate("overall correct", [r["grade"]["correct"] for r in rows])
        rate("covered: answered with citations", [r["grade"]["answered"] for r in ans])
        rate("covered: cites a clip with the answer", [r["grade"]["right_clip"] for r in ans])
        rate("not covered: said so", [r["grade"]["said_not_covered"] for r in nc])
        rate("not covered: answered anyway", [r["grade"]["answered"] for r in nc])
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    times = [r["latency_s"] for r in rows]
    if rows:
        lines.append(f"  {len(rows)} cases, ${sum(costs):.2f} total (${sum(costs) / max(len(costs), 1):.3f} per case), "
                     f"median {sorted(times)[len(times) // 2]:.1f}s per case")
    return lines
