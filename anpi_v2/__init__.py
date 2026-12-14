"""ANPI v2 public inputs shared by the offline pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V1_CAL_PATH = ROOT / "runs" / "anpaure_v1_calibrated.json"
V2_SUMMARY_PATH = ROOT / "runs" / "anpi_v2_summary.json"
V2_TRACE_DIR = ROOT / "runs" / "anpi_v2_cloze_traces"


def version_picker(version):
    """Return the common version menu and its inline assets for all three static pages."""
    folder = Path(__file__).with_name("templates")
    menu = (folder / "version_picker.html").read_text().rstrip().replace("%%VERSION%%", version)
    for v in ("v1", "v2", "v3"):
        active = ' class="active" aria-current="page"' if v == version else ""
        menu = menu.replace(f"%%{v.upper()}_ACTIVE%%", active)
    return {
        "VERSION_MENU": menu,
        "VERSION_CSS": (folder / "version_picker.css").read_text().rstrip(),
        "VERSION_JS": (folder / "version_picker.js").read_text().rstrip(),
    }
