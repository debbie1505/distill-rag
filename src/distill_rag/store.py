"""On-disk storage for documents: one JSON file each, written atomically.

Layout:
    <data_dir>/<config slug>/documents/<source_type>/<key>.json
    <data_dir>/<config slug>/failures.json
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .models import Document

_SAFE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def atomic_write_json(path: Path, data: Any) -> None:
    """Write to a temp file in the same folder, then rename over the target.

    A rename within one filesystem is atomic, so an interrupted run (Ctrl-C,
    crash) leaves either the old file or the new one, never half a file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class DocumentStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.docs_dir = self.root / "documents"
        self.failures_path = self.root / "failures.json"

    def _path(self, doc_id: str) -> Path:
        source_type, _, key = doc_id.partition(":")
        if not (_SAFE_KEY.match(source_type) and _SAFE_KEY.match(key)):
            raise ValueError(f"document id is not filename-safe: {doc_id!r}")
        return self.docs_dir / source_type / f"{key}.json"

    def has(self, doc_id: str) -> bool:
        return self._path(doc_id).is_file()

    def save(self, doc: Document) -> Path:
        path = self._path(doc.id)
        atomic_write_json(path, doc.to_dict())
        return path

    def load(self, doc_id: str) -> Document:
        return Document.from_dict(json.loads(self._path(doc_id).read_text(encoding="utf-8")))

    def __iter__(self) -> Iterator[Document]:
        for path in sorted(self.docs_dir.glob("*/*.json")):
            yield Document.from_dict(json.loads(path.read_text(encoding="utf-8")))

    # Failures: items that could not be fetched, so later runs skip them by default.

    def failures(self) -> dict[str, dict[str, Any]]:
        if not self.failures_path.is_file():
            return {}
        return json.loads(self.failures_path.read_text(encoding="utf-8"))

    def record_failure(self, doc_id: str, title: str, reason: str, permanent: bool = True) -> None:
        """Permanent failures (no captions, deleted) are skipped by later runs;
        temporary ones (timeouts, network errors) are retried automatically."""
        failures = self.failures()
        failures[doc_id] = {
            "title": title,
            "reason": reason,
            "permanent": permanent,
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        atomic_write_json(self.failures_path, failures)

    def clear_failure(self, doc_id: str) -> None:
        failures = self.failures()
        if failures.pop(doc_id, None) is not None:
            atomic_write_json(self.failures_path, failures)
