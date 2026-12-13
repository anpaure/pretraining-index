"""Check release artifacts across math libraries, preserving all non-float tokens."""

import math
import re
import subprocess
from itertools import zip_longest
from pathlib import Path


# Only consume JSON strings and numbers. Intervening bytes (keys' punctuation,
# separators, whitespace, newlines) must match too. Strings are always opaque.
TOKEN = re.compile(rb'"(?:[^"\\]|\\.)*"|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?')
EMBEDDED_DATA = {
    "v2.html": b"const DATA = ",
    "v3.html": b"const DATA = ",
    "index.html": b"const DATA = ",
    "anpaure_pretraining_index.html": b'<script id="index-data" type="application/json">',
}
GENERATED = {
    "docs/index.html", "docs/v3.html", "runs/anpi_v3_calibrated.json",
    "runs/anpaure_v1_calibrated.json", "anpaure_pretraining_index.html",
    "runs/anpi_v2_summary.json", "runs/anpi_v2_calibrated.json",
    "runs/anpi_v2_writeup_numbers.json", "docs/v2.html", "WRITEUP.md", "docs/writeup.html",
}


def check_release(path: Path, actual: bytes, expected: bytes) -> None:
    if actual == expected:
        return
    if path.name in EMBEDDED_DATA:
        marker = EMBEDDED_DATA[path.name]
        before, sep, after = actual.partition(marker)
        old_before, old_sep, old_after = expected.partition(marker)
        # Both builders emit a single line of JSON. The JS semicolon or closing
        # script tag and every byte of surrounding HTML are literal comparisons.
        actual, _, tail = after.partition(b'\n')
        expected, _, old_tail = old_after.partition(b'\n')
        if not sep or (before, sep, tail) != (old_before, old_sep, old_tail):
            raise AssertionError(f"{path}: page outside its JSON payload changed")
    elif path.suffix not in {".json", ".jsonl"}:
        raise AssertionError(f"{path}: file contents changed")

    ai = ei = 0
    for a, e in zip_longest(TOKEN.finditer(actual), TOKEN.finditer(expected)):
        if a is None or e is None or actual[ai:a.start()] != expected[ei:e.start()]:
            raise AssertionError(f"{path}: layout or token count differs at byte {ai}")
        x, y = a.group(), e.group()
        if x != y:
            floats = all(t[:1] != b'"' and any(c in t for c in b'.eE') for t in (x, y))
            if not floats or not math.isclose(float(x), float(y), rel_tol=1e-13, abs_tol=1e-14):
                raise AssertionError(f"{path}: expected {y[:100]!r}, got {x[:100]!r} at byte {ai}")
        ai, ei = a.end(), e.end()
    if actual[ai:] != expected[ei:]:
        raise AssertionError(f"{path}: trailing content differs")


if __name__ == "__main__":
    for name in subprocess.check_output(["git", "diff", "--name-only", "HEAD"], text=True).splitlines():
        if name not in GENERATED:
            raise AssertionError(f"Unexpected changed file: {name}")
        check_release(Path(name), Path(name).read_bytes(), subprocess.check_output(["git", "show", f"HEAD:{name}"]))
