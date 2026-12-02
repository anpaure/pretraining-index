"""Read and merge resumable cloze traces without discarding other runs' rows."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def _read_rows(path: Path) -> dict[str, dict]:
    rows = {}
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    key = row["doc_id"]
                    if row.get("ok") or key not in rows or not rows[key].get("ok"):
                        rows[key] = row
    return rows


def load_existing_ok(path: Path) -> dict[str, dict]:
    return {key: row for key, row in _read_rows(path).items() if row.get("ok")}


@contextmanager
def _write_lock(path: Path):
    # Atomic replacement changes the trace inode. Lock a stable object instead.
    if os.name == "nt":
        import msvcrt

        with path.with_suffix(".lock").open("a+b") as lock:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fd = os.open(path.parent, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


def merge_results(path: Path, docs: list[dict], results: list[dict]) -> list[dict]:
    """Preserve the whole trace on disk, returning only the requested documents."""
    if results:
        with _write_lock(path):
            rows = _read_rows(path)
            for row in results:
                key = row["doc_id"]
                if key not in rows or not rows[key].get("ok"):
                    rows[key] = row
            temporary = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    if path.exists():
                        os.chmod(temporary, path.stat().st_mode & 0o777)
                    for row in rows.values():
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                os.replace(temporary, path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
    else:
        rows = _read_rows(path)
    return [rows[d["doc_id"]] for d in docs if d["doc_id"] in rows]
