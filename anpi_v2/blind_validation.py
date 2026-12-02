"""Held-out white-box validation set for ANPI v2 (never used to fit or select the metric).

Ten Tinker models were scored AFTER the Dual-T1 metric and its calibration anchors were frozen:
exact 1,000-doc teacher-forced BPB (`runs/bpb_tinker_blind`), strict zero-CoT K=8 ranking through
the official runner (`runs/bpb_tinker_blackbox_blind`) and the 500-doc Cloze (`runs/anpi_v2_blind_traces`).
`load_blind_inputs()` returns the raw measurements; `build_v2_page.py` turns them into predictions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WB_DIR = ROOT / "runs" / "bpb_tinker_blind"
BB_V1_DIR = ROOT / "runs" / "bpb_tinker_blackbox_blind"
BB_V2_DIR = ROOT / "runs" / "anpi_v2_blind_traces"
DOMAINS = ("code", "essays", "news", "papers", "reference")

# (tinker slug, display name, lab, kind)
#   scored   : white-box BPB + both black-box axes measured on Tinker
#   indexed  : white-box BPB measured on Tinker; black-box scores are the model's existing index entry
#   collapse : raw-text BPB of the served weights is broken (gpt-oss-style), reported but not scored
#   base     : base weights, white-box only (no chat template, so no black-box run)
BLIND_SPECS: list[tuple[str, str, str, str]] = [
    ("deepseek-ai__DeepSeek-V4.1-Flash_peft_262144", "DeepSeek V4.1 Flash", "DeepSeek", "scored"),
    ("Qwen__Qwen3.5-397B-A17B", "Qwen3.5-397B", "Qwen", "scored"),
    ("nvidia__NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", "Nemotron 3.5 Super VL", "NVIDIA", "indexed"),
    ("Qwen__Qwen3.6-35B-A3B", "Qwen3.6-35B", "Qwen", "scored"),
    ("Qwen__Qwen3.5-9B", "Qwen3.5-9B", "Qwen", "scored"),
    ("Qwen__Qwen3.5-4B", "Qwen3.5-4B", "Qwen", "scored"),
    ("Qwen__Qwen3-8B", "Qwen3-8B", "Qwen", "scored"),
    ("thinkingmachines__Inkling-Small", "Inkling Small", "Thinking Machines", "collapse"),
    ("Qwen__Qwen3.5-9B-Base", "Qwen3.5-9B Base", "Qwen", "base"),
    ("Qwen__Qwen3.5-35B-A3B-Base", "Qwen3.5-35B Base", "Qwen", "base"),
]
INDEXED_MODEL_ID = {"Nemotron 3.5 Super VL": "nvidia/nemotron-3.5-super-vl"}
BASE_PAIR = ("Qwen3.5-9B Base", "Qwen3.5-9B")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_blind_inputs() -> list[dict]:
    out = []
    for slug, name, lab, kind in BLIND_SPECS:
        wb = json.loads((WB_DIR / f"{slug}__tinker.json").read_text(encoding="utf-8"))
        rec = {
            "name": name,
            "lab": lab,
            "kind": kind,
            "wb_bpb": float(wb["summary"]["bpb"]),
            "wb_n_docs": int(wb["summary"]["n_docs"]),
            "wb_top1": float(wb["anpi_eval_summary"]["whitebox_top1_pct"]),
            "wb_auc": float(wb["anpi_eval_summary"]["whitebox_auc"]),
        }
        if kind in ("scored", "collapse"):
            v1 = [r for r in _jsonl(BB_V1_DIR / f"{slug}__bb.jsonl") if r.get("ok")]
            v2 = [r for r in _jsonl(BB_V2_DIR / f"{slug}.jsonl") if r.get("ok")]
            rec.update({
                "acc": float(np.mean([np.mean([r["acc_ci"] for r in v2 if r["domain"] == d]) for d in DOMAINS])),
                "auc": float(np.mean([(8 - r["gold_rank"]) / 7.0 for r in v1])),
                "top1": float(np.mean([1.0 if r["gold_rank"] == 1 else 0.0 for r in v1])),
                "v1_ok": len(v1),
                "v2_ok": len(v2),
            })
        out.append(rec)
    return out
