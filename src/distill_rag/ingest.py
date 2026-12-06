"""Ingest: list every configured source, then fetch only what isn't on disk yet."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Callable

from .config import Config
from .proxy import describe as describe_proxy, make_proxy_config
from .sources import ADAPTERS
from .sources.base import BlockedError, PermanentError, SourceAdapter, TransientError
from .store import DocumentStore


@dataclass
class IngestReport:
    listed: int = 0
    already_stored: int = 0
    skipped_failed: int = 0
    fetched: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)  # (title, reason)
    blocked: bool = False
    interrupted: bool = False


def ingest(
    config: Config,
    store: DocumentStore,
    *,
    limit: int | None = None,
    retry_failed: bool = False,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> IngestReport:
    """Fetch new items from every source. `limit` caps new fetches for this run."""
    report = IngestReport()
    adapters: dict[str, SourceAdapter] = {}
    failures = store.failures()
    proxy = make_proxy_config(config.ingest)  # raises ProxyError if credentials are missing
    if proxy is not None:
        log(f"Transcript requests go through: {describe_proxy(config.ingest)}")

    try:
        for source in config.sources:
            adapter = adapters.get(source.type) or adapters.setdefault(source.type, ADAPTERS[source.type](proxy=proxy))
            log(f"Listing {adapter.describe(source)} ...")
            try:
                listing = adapter.list_items(source)
            except (TransientError, ValueError) as exc:
                log(f"  could not list this source: {exc}")
                continue
            items = listing.items
            for reason, count in listing.skipped.items():
                log(f"  skipping {count} {reason} item(s)")
            report.listed += len(items)

            todo = []
            for item in items:
                if store.has(item.id):
                    report.already_stored += 1
                elif item.id in failures and failures[item.id].get("permanent", True) and not retry_failed:
                    report.skipped_failed += 1
                else:
                    todo.append(item)
            log(f"  {len(items)} items, {len(items) - len(todo)} already handled, {len(todo)} to fetch")
            if dry_run:
                for item in todo[:limit] if limit else todo:
                    meta = item.metadata
                    minutes = (meta.get("duration_seconds") or 0) / 60
                    log(f"    would fetch: {item.title[:60]}  ({meta.get('channel') or '?'}, {minutes:.0f} min)")
                continue

            for item in todo:
                if limit is not None and report.fetched + len(report.failed) >= limit:
                    log(f"Reached --limit {limit}.")
                    return report
                n = report.fetched + len(report.failed) + 1
                label = f"[{n}{'/' + str(limit) if limit else ''}] {item.title[:70]}"

                for attempt in range(config.ingest.max_retries + 1):
                    try:
                        doc = adapter.fetch(item, source)
                    except TransientError as exc:
                        if attempt < config.ingest.max_retries:
                            sleep(2 ** (attempt + 1))  # 2s, 4s, ...
                            continue
                        _fail(store, report, item.id, item.title, str(exc), label, log, permanent=False)
                    except PermanentError as exc:
                        _fail(store, report, item.id, item.title, str(exc), label, log, permanent=True)
                    else:
                        store.save(doc)
                        store.clear_failure(doc.id)
                        report.fetched += 1
                        log(f"{label} ... {len(doc.segments)} segments")
                    break

                base = config.ingest.delay_seconds
                sleep(random.uniform(base * 0.5, base * 1.5))
    except BlockedError as exc:
        report.blocked = True
        log(f"\nStopped: {exc}. Everything saved so far is kept; rerun later to continue.")
    except KeyboardInterrupt:
        report.interrupted = True
        log("\nInterrupted. Everything saved so far is kept; rerun to continue.")
    return report


def _fail(store, report, doc_id, title, reason, label, log, permanent) -> None:
    store.record_failure(doc_id, title, reason, permanent=permanent)
    report.failed.append((title, reason))
    log(f"{label} ... FAILED ({reason}{'' if permanent else '; will retry next run'})")
