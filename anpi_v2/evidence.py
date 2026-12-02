"""Model-level evidence: read frozen ZIP members directly, overlay new local runs.

Each sibling pair (runs/cloze/, runs/cloze.zip) is one logical collection.
Members retain their original JSON, JSONL, Markdown or PNG bytes. The directory may be absent on a
fresh checkout. Collectors write loose files; a build never expands the ZIP.
"""

from fnmatch import fnmatchcase
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def archive(directory: Path) -> Path:
    return Path(str(directory.absolute() if not directory.name else directory) + ".zip")


def files(directory: Path, pattern: str = "*") -> list[Path]:
    names = set()
    bundle = archive(directory)
    if bundle.is_file():
        with ZipFile(bundle) as source:
            for name in source.namelist():
                if Path(name).name != name or "\\" in name or name in (".", ".."):
                    raise ValueError(f"Invalid collection member {name!r} in {bundle}")
                if fnmatchcase(name, pattern):
                    names.add(name)
    names.update(p.name for p in directory.glob(pattern) if p.is_file())
    return [directory / name for name in sorted(names)]


def exists(path: Path) -> bool:
    return path.is_file() or path in files(path.parent, path.name)


def historical_input(path: Path) -> Path:
    """Resolve the original flat Protocol A paths for existing analysis scripts."""
    runs = Path(__file__).resolve().parents[1] / "runs"
    if path.parent.resolve() == runs and not path.is_file():
        member = runs / "protocol_a" / path.name
        if exists(member):
            return member
    return path


def open_text(path: Path):
    """Stream loose ledgers, or read one compressed model at a time."""
    if path.is_file():
        return path.open(encoding="utf-8")
    return StringIO(text(path))


def read_bytes(path: Path) -> bytes:
    if path.is_file():
        return path.read_bytes()
    bundle = archive(path.parent)
    if bundle.is_file():
        with ZipFile(bundle) as source:
            try:
                return source.read(path.name)
            except KeyError:
                pass
    raise FileNotFoundError(path)


def text(path: Path) -> str:
    return read_bytes(path).decode("utf-8")


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in text(path).splitlines() if line.strip()]


def materialize(path: Path, *, source: Path | None = None) -> None:
    """Seed an append-only collector or export one member without clobbering edits."""
    if path.is_file():
        return
    data = read_bytes(source or path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        temp_path.write_bytes(data)
        try:
            os.link(temp_path, path)
        except FileExistsError:
            pass  # A simultaneous export or collector already created it.
    finally:
        temp_path.unlink()


def pack(directory: Path) -> None:
    """Snapshot data, plots and reports in deterministic member order."""
    paths = [
        p for p in files(directory) if p.suffix in {".json", ".jsonl", ".md", ".png"}
    ]
    if not paths:
        raise ValueError(f"No evidence in {directory}")
    target = archive(directory)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with ZipFile(temporary, "w") as dest:
            for path in paths:
                entry = ZipInfo(path.name, date_time=(1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                dest.writestr(entry, read_bytes(path), compress_type=ZIP_DEFLATED)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
