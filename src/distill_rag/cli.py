"""Command-line entry point: `distill <command> --config <file>`."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from .chunking import chunk_document, read_chunks, write_chunks
from .config import ConfigError, load_config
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


def cmd_chunk(args) -> int:
    config = load_config(args.config)
    store = _store_for(config, args.data_dir)
    docs = list(store)
    if not docs:
        print("No documents yet. Run `distill ingest` first.")
        return 1

    def all_chunks():
        for doc in docs:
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
    p.set_defaults(func=cmd_chunk)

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


if __name__ == "__main__":
    sys.exit(main())
