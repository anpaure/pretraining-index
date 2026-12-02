"""ANPI v2 public inputs shared by the offline pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V1_CAL_PATH = ROOT / "runs" / "anpaure_v1_calibrated.json"
V2_SUMMARY_PATH = ROOT / "runs" / "anpi_v2_summary.json"
V2_TRACE_DIR = ROOT / "runs" / "anpi_v2_cloze_traces"
