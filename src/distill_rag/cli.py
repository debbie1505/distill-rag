"""Command-line entry point: `distill <command> --config <file>`."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import dataclasses

from .ask import Answer, AnswerError, answer_question, make_client
from .evaluate import EvalError, RunDir, load_cases, run_answers, run_retrieval, summarize, write_state
from .resume import ResumeError, load_resume
from .review import gather_evidence, plan_topics, review, uncited_points
from .boilerplate import strip_boilerplate
from .chunking import chunk_document, read_chunks, write_chunks
from .config import ConfigError, load_config
from .embeddings import EmbeddingError, make_embedder
from .index import Index, IndexNotReady, build_index
from .proxy import ProxyError
from .search import MODES, Retriever, best_span
from .ingest import ingest
from .store import DocumentStore


def _store_for(config, data_dir: str) -> DocumentStore:
    return DocumentStore(Path(data_dir) / config.slug)


def cmd_ingest(args) -> int:
    config = load_config(args.config)
    store = _store_for(config, args.data_dir)
    report = ingest(config, store, limit=args.limit, retry_failed=args.retry_failed, dry_run=args.dry_run)
    if args.dry_run:
        print("\nDry run: nothing was downloaded.")
        return 0

    print(
        f"\nDone: {report.fetched} fetched, {len(report.failed)} failed, "
        f"{report.already_stored} already stored, {report.skipped_failed} skipped "
        f"(failed before; use --retry-failed)."
    )
    print(f"Data: {store.root}")
    if report.blocked:
        return 2
    if report.interrupted:
        return 130
    return 0


def cmd_status(args) -> int:
    config = load_config(args.config)
    store = _store_for(config, args.data_dir)
    docs = list(store)
    failures = store.failures()
    segments = sum(len(d.segments) for d in docs)
    hours = sum((d.metadata.get("duration_seconds") or 0) for d in docs) / 3600

    print(f"{config.name}  ({store.root})")
    print(f"  documents: {len(docs)}  segments: {segments:,}  media: {hours:.1f} h")
    print(f"  failed:    {len(failures)}")
    for reason, count in Counter(f["reason"] for f in failures.values()).most_common():
        print(f"    {count:>4}  {reason}")
    return 0


def _clean_documents(config, store, show: int = 0):
    """Load all documents and remove repeated boilerplate (intros, ad reads, outros)."""
    docs = list(store)
    cleaned, report = strip_boilerplate(docs, config.boilerplate, max_examples=show)
    if report.removed_words:
        print(f"Boilerplate: removed {report.removed_words:,} repeated words "
              f"({report.removed_fraction:.0%} of {report.total_words:,}) from {report.affected_documents} documents; "
              f"the first copy of each repeated stretch is kept.")
        for title, label, text in report.examples:
            print(f"  - {title[:50]} [{label}]: {text[:160]} ...")
    return docs, cleaned


def cmd_chunk(args) -> int:
    config = load_config(args.config)
    store = _store_for(config, args.data_dir)
    docs, cleaned = _clean_documents(config, store, show=args.show_boilerplate)
    if not docs:
        print("No documents yet. Run `distill ingest` first.")
        return 1

    def all_chunks():
        for doc in cleaned:
            yield from chunk_document(doc, config.chunking)

    count = write_chunks(store.root, all_chunks(), config.chunking)
    chunks = list(read_chunks(store.root))
    words = sorted(c.word_count for c in chunks)
    spans = sum(len(c.spans) for c in chunks)
    print(
        f"{count:,} chunks from {len(docs)} documents "
        f"({count / len(docs):.0f} per document, {spans:,} citable spans)"
    )
    print(f"  words per chunk: min {words[0]}, median {words[len(words) // 2]}, max {words[-1]}")
    print(f"  settings: {vars(config.chunking)}")
    print(f"  wrote {store.root / 'chunks.jsonl'}")

    if args.sample:
        import random

        for chunk in random.Random(args.seed).sample(chunks, min(args.sample, len(chunks))):
            print(f"\n--- {chunk.title} [{chunk.label}]  {chunk.link}")
            for span in chunk.spans:
                print(f"  [{span.label}] {span.text}")
    return 0


def _embedder_for(config, override: str | None):
    cfg = config.embedding
    if override:  # e.g. --embedder hash, to try things without an API key
        cfg = dataclasses.replace(cfg, provider=override, model=override if override == "hash" else cfg.model)
    return make_embedder(cfg)


def cmd_index(args) -> int:
    config = load_config(args.config)
    store = _store_for(config, args.data_dir)
    embedder = _embedder_for(config, args.embedder)
    docs, cleaned = _clean_documents(config, store)
    if not docs:
        print("No documents yet. Run `distill ingest` first.")
        return 1

    # Re-chunk first, so the index always matches the current documents and settings.
    chunks = [c for doc in cleaned for c in chunk_document(doc, config.chunking)]
    write_chunks(store.root, chunks, config.chunking)
    report = build_index(store.root, chunks, embedder)

    print(f"Indexed {report.chunks:,} chunks from {len(docs)} documents: "
          f"{report.embedded:,} embedded, {report.reused:,} reused from the previous index.")
    if report.tokens:
        print(f"  {report.tokens:,} tokens sent to {config.embedding.provider} "
              f"(voyage-4-lite: $0.02 per million after the free 200M)")
    size_mb = (store.root / "index" / "vectors.npy").stat().st_size / 1e6
    print(f"  index size: {size_mb:.1f} MB")
    return 0


def cmd_search(args) -> int:
    config = load_config(args.config)
    store = _store_for(config, args.data_dir)
    retriever = Retriever(Index.load(store.root), _embedder_for(config, args.embedder), config.retrieval)
    hits = retriever.search(args.query, k=args.k, mode=args.mode)
    if not hits:
        print("No results.")
        return 0
    for n, hit in enumerate(hits, start=1):
        c = hit.chunk
        i = best_span(c, args.query)
        span = c.spans[i]
        words = " ".join(" ".join(s.text for s in c.spans[i:]).split()[: args.words])
        print(f"{n}. {c.title}  [{span.label}]  ({hit.found_by})")
        print(f"   {span.link}")
        print(f"   {'... ' if i else ''}{words} ...\n")
    return 0


def cmd_ask(args) -> int:
    config = load_config(args.config)
    store = _store_for(config, args.data_dir)
    retriever = Retriever(Index.load(store.root), _embedder_for(config, None), config.retrieval)
    k = args.k or config.answer.top_k
    if args.no_rewrite:
        config = dataclasses.replace(config, answer=dataclasses.replace(config.answer, rewrites=0))
    qa = answer_question(config, retriever, args.question, k=k, log=lambda m: print(m, file=sys.stderr))
    answer, hits = qa.answer, qa.chunks

    _print_answer(answer, args.quotes)
    if not answer.sources and hits:
        print("\n(No citations: this answer isn't backed by any clip, so treat it as \"not covered\".)")
    if args.show_clips:
        print("\nClips sent to the model:")
        for n, c in enumerate(hits, start=1):
            print(f"  {n}. {c.title}  [{c.label}]  {c.link}")
    _print_cost(answer)
    return 0


def _print_answer(answer: Answer, quotes: bool, out=None) -> None:
    lines = [answer.text]
    if answer.sources:
        lines.append("\nSources:")
        for s in answer.sources:
            lines.append(f"  [{s.number}] {s.title}  [{s.label}]")
            lines.append(f"      {s.link}")
            if quotes:
                lines.append(f'      "{s.quote}"')
    text = "\n".join(lines)
    print(text)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")


def _print_cost(answer: Answer, extra_in: int = 0, extra_out: int = 0) -> None:
    answer.input_tokens += extra_in
    answer.output_tokens += extra_out
    details = [f"{answer.input_tokens:,} in / {answer.output_tokens:,} out tokens"]
    if answer.cost is not None:
        details.append(f"~${answer.cost:.3f}")
    if answer.fallback_model:
        details.append(f"answered by fallback model {answer.fallback_model}")
    if answer.model:
        sys.stdout.flush()  # keep the cost line after the answer when both go to one terminal
        print(f"\n({', '.join(details)})", file=sys.stderr)


def cmd_review(args) -> int:
    config = load_config(args.config)
    store = _store_for(config, args.data_dir)
    resume, notes = load_resume(args.resume)
    retriever = Retriever(Index.load(store.root), _embedder_for(config, None), config.retrieval)
    client = make_client()

    print(f"Planning the review of {args.resume} ({len(resume.split())} words)...", file=sys.stderr)
    topics, plan_in, plan_out = plan_topics(config, resume, notes, client)
    for t in topics:
        print(f"  - {t.topic}: " + "; ".join(f'"{q}"' for q in t.queries), file=sys.stderr)
    chunks = gather_evidence(retriever, topics, config.review.clips_per_topic, config.review.max_clips)
    videos = len({c.doc_id for c in chunks})
    print(f"{len(chunks)} clips from {videos} videos; reviewing with {config.answer.model} "
          f"(effort {config.review.effort}, takes a minute or two)...\n", file=sys.stderr)

    answer = review(config, resume, notes, chunks, client=client)
    _print_answer(answer, args.quotes, out=args.out)
    missing = uncited_points(answer.text)
    if missing:
        print(f"\n({len(missing)} feedback point(s) have no citation, so they aren't backed by a clip:)")
        for line in missing:
            print(f"   {line.strip()[:110]}")
    if args.out:
        print(f"\nSaved to {args.out}", file=sys.stderr)
    _print_cost(answer, plan_in, plan_out)
    return 0


def cmd_eval(args) -> int:
    config = load_config(args.config)
    store = _store_for(config, args.data_dir)
    cases = load_cases(args.cases)
    if args.only:
        wanted = {x.strip() for x in args.only.split(",")}
        unknown = wanted - {c.id for c in cases}
        if unknown:
            raise EvalError(f"unknown case id(s): {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c.id in wanted]
    retriever = Retriever(Index.load(store.root), _embedder_for(config, None), config.retrieval)
    client = make_client()
    parts = ["retrieval", "answers"] if args.part == "all" else [args.part]
    for part in parts:
        flow = store.root / "evals" / part
        write_state(flow, part)
        run = RunDir(flow / args.variant, fresh=args.fresh)
        n = sum(c.expect == "answer" for c in cases) if part == "retrieval" else len(cases)
        print(f"\n== {part}: {n} cases -> {run.root}", file=sys.stderr)
        if part == "retrieval":
            run_retrieval(config, retriever, cases, run, client, k=config.answer.top_k)
        else:
            run_answers(config, retriever, cases, run, client, workers=args.workers)
        ids = {c.id for c in cases}
        rows = [r for r in run.rows() if r["prompt_id"] in ids]
        print()
        print("\n".join(summarize(rows, part)))
        if run.errors.is_file():
            print(f"  (failed attempts are listed in {run.errors})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="distill", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("-c", "--config", required=True, help="path to a knowledge-base YAML config")
        p.add_argument("--data-dir", default="data", help="where knowledge bases are stored (default: data)")

    p = sub.add_parser("ingest", help="download new items from every configured source")
    add_common(p)
    p.add_argument("--limit", type=int, help="fetch at most this many new items in this run")
    p.add_argument("--retry-failed", action="store_true", help="retry items that failed in earlier runs")
    p.add_argument("--dry-run", action="store_true", help="list what would be fetched without downloading anything")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("chunk", help="split stored documents into retrievable chunks")
    add_common(p)
    p.add_argument("--sample", type=int, default=0, help="print N random chunks with their links")
    p.add_argument("--seed", type=int, default=0, help="random seed for --sample")
    p.add_argument("--show-boilerplate", type=int, default=0, metavar="N", help="print N examples of removed boilerplate")
    p.set_defaults(func=cmd_chunk)

    p = sub.add_parser("index", help="chunk the documents and build the search index (embeds new chunks only)")
    add_common(p)
    p.add_argument("--embedder", choices=["voyage", "hash"], help="override the config's embedding provider")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="hybrid search over the index (no LLM): shows what retrieval finds")
    add_common(p)
    p.add_argument("query")
    p.add_argument("-k", type=int, help="number of results (default: retrieval.top_k)")
    p.add_argument("--mode", choices=MODES, default="hybrid", help="compare retrievers (default: hybrid)")
    p.add_argument("--words", type=int, default=45, help="words of each result to show")
    p.add_argument("--embedder", choices=["voyage", "hash"], help="override the config's embedding provider")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask", help="answer a question from the knowledge base, with timestamp citations")
    add_common(p)
    p.add_argument("question")
    p.add_argument("-k", type=int, help="clips to send to the model (default: answer.top_k)")
    p.add_argument("--quotes", action="store_true", help="show the transcript text behind each citation")
    p.add_argument("--show-clips", action="store_true", help="list every clip that was sent to the model")
    p.add_argument("--no-rewrite", action="store_true", help="search with the question as typed, no extra phrasings")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("review", help="review a resume against the knowledge base, citing a clip for every point")
    add_common(p)
    p.add_argument("resume", help="resume file: .tex, .md or .txt (phone and email are redacted before sending)")
    p.add_argument("--quotes", action="store_true", help="show the transcript text behind each citation")
    p.add_argument("--out", help="also save the review to this file")
    p.set_defaults(func=cmd_review)

    p = sub.add_parser("eval", help="measure search and answers against a question set (see evals/)")
    add_common(p)
    p.add_argument("cases", help="eval file, e.g. evals/headless-headhunter.yaml")
    p.add_argument("--part", choices=["retrieval", "answers", "all"], default="all")
    p.add_argument("--only", help="comma-separated case ids to run (for a pilot)")
    p.add_argument("--variant", default="baseline", help="results folder name: baseline, v1, v2, ...")
    p.add_argument("--fresh", action="store_true", help="discard earlier results for this variant instead of resuming")
    p.add_argument("--workers", type=int, default=4, help="questions answered in parallel")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("status", help="show what is stored for a knowledge base")
    add_common(p)
    p.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    except (AnswerError, EmbeddingError, EvalError, IndexNotReady, ProxyError, ResumeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
