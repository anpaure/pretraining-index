"""Replay Code-Hard, refit v3 calibrations and render both live leaderboard files."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2 import build_v2_page as v2p
from anpi_v2 import V2_SUMMARY_PATH, V2_TRACE_DIR, evidence
from anpi_v2 import elie_snapshot
from anpi_v2.cloze_scoring import domain_rates, score_rows, scoring_bank
from anpi_v2.run_code_hard_tinker import unmask_doc
from anpi_v2.calibration import (
    ANTHROPIC_LOSS,
    OAI_ASC,
    OPENAI_LOSS,
    anchor_scaling,
    fit_ols_log,
    fit_shared_slope_wls,
    predict_ols_log,
    predict_shared_log,
    score_axes,
)
from anpi_v2.writeup_numbers import WB_ANCHOR_DIR, WB_NAME
from build_anpaure_index_v1 import (
    BENCH_PATH as RANK_BANK, MODEL_META, TRACE_DIR as RANK_TRACE_DIR, load_traces, slug_for,
)

BENCH_PATH = ROOT / "runs" / "anpi_code_hard_clean82.json"
TRACE_DIR = ROOT / "runs" / "anpi_code_hard_traces"
OUT_V3 = ROOT / "docs" / "v3.html"
OUT_IDX = ROOT / "docs" / "index.html"
OUT_JSON = ROOT / "runs" / "anpi_v3_calibrated.json"

# Later releases reuse all three banks without joining the frozen v1/v2 fits.
V3_CLOZE_DIR = ROOT / "runs" / "anpi_v3_cloze_traces"
V3_ONLY = {
    # OpenRouter ID -> display name, lab, weight access, serving provider
    "anthropic/claude-opus-5.6": ("Claude Opus 5.6", "Anthropic", "closed", "Anthropic"),
    "anthropic/claude-sonnet-5.6": ("Claude Sonnet 5.6", "Anthropic", "closed", "Anthropic"),
    "prime-intellect/intellect-4": ("INTELLECT-4", "Prime Intellect", "open", "PrimeIntellect"),
    "google/gemini-helium": ("Gemini Helium", "Google", "closed", "Google"),
    "baidu/ernie-5.5-flash-preview": ("ERNIE 5.5 Flash Preview", "Baidu", "open", "Baidu"),
    "mistralai/mistral-5-flash": ("Mistral 5 Flash", "Mistral", "open", "Mistral"),
    "deepseek/deepseek-v4.1-flash-1214": ("DeepSeek V4.1 Flash (1214)", "DeepSeek", "open", "Cloudflare"),
}

# Only these paper prompts returned content_filter. Code-Hard still requires all 82.
FILTERED_CLOZE = {
    "anthropic/claude-opus-5.6": {"papers_arxiv_e14895dff5b5"},
    "anthropic/claude-sonnet-5.6": {"papers_arxiv_e14895dff5b5"},
}
FILTERED_RANKS = {
    "anthropic/claude-opus-5.6": {
        "v1_papers_arxiv_0156209c525b",
        "v1_papers_arxiv_1eff71fc3b12",
        "v1_papers_arxiv_81cb888247f3",
        "v1_papers_arxiv_92f867071622",
        "v1_papers_arxiv_c3de37ad00cb",
        "v1_papers_arxiv_e14895dff5b5",
        "v1_papers_biorxiv_fe655bfccb36",
    },
    "anthropic/claude-sonnet-5.6": {
        "v1_papers_arxiv_0156209c525b",
        "v1_papers_arxiv_61fe6c535d8e",
        "v1_papers_arxiv_7651f7d9e1f1",
        "v1_papers_arxiv_e14895dff5b5",
        "v1_papers_biorxiv_18d0ceb2ed6a",
        "v1_papers_biorxiv_7558138d976f",
        "v1_papers_biorxiv_fe655bfccb36",
    },
}

# Maximum allowed reasoning tokens per model (Step 5 has a one-token exception)
MAX_RTOK_BY_MODEL = {"Step 5": 1}

# (display_name, jsonl_filename) — 100% per-doc_id verifiable JSONL traces
HARD_FILES: list[tuple[str, str]] = [
    # OpenAI (direct + OpenRouter + Tinker JSONL)
    ("GPT-6.3 Astra",       "gpt-6.3-astra.jsonl"),
    ("GPT-6.2 Astra",       "gpt-6.2-astra.jsonl"),
    ("GPT-6.2 Sol",         "gpt-6.2-sol.jsonl"),
    ("GPT-6 Astra",         "gpt-6-astra.jsonl"),
    ("GPT-6.1 Sol",         "gpt-6.1-sol.jsonl"),
    ("GPT-6.1 Terra",       "openai__gpt-6.1-terra.jsonl"),
    ("GPT-5.6 Sol",         "gpt-5.6-sol.jsonl"),
    ("GPT-6 Sol",           "gpt-6-sol.jsonl"),
    ("GPT-5.5",             "gpt-5.5.jsonl"),
    ("GPT-5.6 Terra",       "openai__gpt-5.6-terra.jsonl"),
    ("GPT-5.3 Codex",       "gpt-5.3-codex.jsonl"),
    ("GPT-5.2 Codex",       "openai__gpt-5.2-codex.jsonl"),
    ("GPT-5.1 Codex",       "openai__gpt-5.1-codex.jsonl"),
    ("GPT-5.4",             "gpt-5.4.jsonl"),
    ("GPT-6 Luna",          "openai__gpt-6-luna.jsonl"),
    ("GPT-5.2",             "gpt-5.2.jsonl"),
    ("GPT-5.6 Luna",        "openai__gpt-5.6-luna.jsonl"),
    ("GPT-5",               "openai__gpt-5.jsonl"),
    ("GPT-5.1",             "gpt-5.1.jsonl"),
    ("GPT-4.1",             "gpt-4.1.jsonl"),
    ("GPT-4o",              "gpt-4o-2024-08-06.jsonl"),
    ("GPT-5.4 Mini",        "openai__gpt-5.4-mini.jsonl"),
    ("GPT-4.1 Mini",        "openai__gpt-4.1-mini.jsonl"),
    ("GPT-5 Mini",          "openai__gpt-5-mini.jsonl"),
    ("gpt-oss-120b",        "openai__gpt-oss-120b.jsonl"),
    ("gpt-oss-20b",         "openai__gpt-oss-20b.jsonl"),
    ("GPT-5.4 Nano",        "openai__gpt-5.4-nano.jsonl"),
    ("GPT-4.1 Nano",        "openai__gpt-4.1-nano.jsonl"),
    ("GPT-5 Nano",          "openai__gpt-5-nano.jsonl"),
    ("GPT-4o-mini",         "openai__gpt-4o-mini.jsonl"),
    # Anthropic
    ("Claude Fable 5.2",    "anthropic__claude-fable-5.2.jsonl"),
    ("Claude Opus 5.5",     "anthropic__claude-opus-5.5.jsonl"),
    ("Claude Fable 5.1",    "anthropic__claude-fable-5.1.jsonl"),
    ("Claude Fable 5",      "anthropic__claude-fable-5.jsonl"),
    ("Claude Sonnet 5.5",   "anthropic__claude-sonnet-5.5.jsonl"),
    ("Claude Opus 5",       "anthropic__claude-opus-5.jsonl"),
    ("Claude Opus 4.8",     "anthropic__claude-opus-4.8.jsonl"),
    ("Claude Opus 4.7",     "anthropic__claude-opus-4.7.jsonl"),
    ("Claude Opus 4.6",     "anthropic__claude-opus-4.6.jsonl"),
    ("Claude Opus 4.5",     "anthropic__claude-opus-4.5.jsonl"),
    ("Claude Opus 4.1",     "anthropic__claude-opus-4.1.jsonl"),
    ("Claude Sonnet 5",     "anthropic__claude-sonnet-5.jsonl"),
    ("Claude Sonnet 4.6",   "anthropic__claude-sonnet-4.6.jsonl"),
    ("Claude Sonnet 4.5",   "anthropic__claude-sonnet-4.5.jsonl"),
    ("Claude Haiku 5.5",    "anthropic__claude-haiku-5.5.jsonl"),
    ("Claude Haiku 4.5",    "anthropic__claude-haiku-4.5.jsonl"),
    # Google
    ("Gemini 4 Carbon",     "google__gemini-4-carbon.jsonl"),
    ("Gemini 4 Argon",      "google__gemini-4-argon.jsonl"),
    ("Gemini 4 Neon",       "google__gemini-4-neon.jsonl"),
    ("Gemini 4 Hydrogen",   "google__gemini-4-hydrogen.jsonl"),
    ("Gemini 3.1 Pro",      "google__gemini-3.1-pro-preview.jsonl"),
    ("Gemini 3.8 Flash",    "google__gemini-3.8-flash.jsonl"),
    ("Gemini 3.7 Flash",    "google__gemini-3.7-flash.jsonl"),
    ("Gemini 3.6 Flash",    "google__gemini-3.6-flash.jsonl"),
    ("Gemini 3.5 Flash",    "google__gemini-3.5-flash.jsonl"),
    ("Gemini 3 Flash",      "google__gemini-3-flash-preview.jsonl"),
    ("Gemini 3.1 Flash-Lite","google__gemini-3.1-flash-lite.jsonl"),
    ("Gemini 3.5 Flash-Lite","google__gemini-3.5-flash-lite.jsonl"),
    ("Gemma 4 31B",         "google__gemma-4-31b-it.jsonl"),
    ("Gemma 4 26B-A4B",     "google__gemma-4-26b-a4b-it.jsonl"),
    # DeepSeek
    ("DeepSeek V4 Pro",     "deepseek__deepseek-v4-pro.jsonl"),
    ("DeepSeek V4 Flash",   "deepseek__deepseek-v4-flash.jsonl"),
    ("DeepSeek V4.1 Flash", "deepseek__deepseek-v4.1-flash-1017.jsonl"),
    ("DeepSeek V3.2",       "deepseek__deepseek-v3.2.jsonl"),
    # Moonshot
    ("Kimi K3.1 Pro",       "moonshotai__kimi-k3.1-pro.jsonl"),
    ("Kimi K3",             "moonshotai__kimi-k3.jsonl"),
    ("Kimi K2.6",           "moonshotai__kimi-k2.6.jsonl"),
    # Qwen
    ("Qwen4 Max",           "qwen__qwen4-max.jsonl"),
    ("Qwen3.7 Max",         "qwen__qwen3.7-max.jsonl"),
    ("Qwen3.7-Plus",        "qwen__qwen3.7-plus.jsonl"),
    ("Qwen3.6 Plus",        "qwen__qwen3.6-plus.jsonl"),
    ("Qwen3.8 Flash",       "qwen__qwen3.8-flash.jsonl"),
    ("Qwen3.8-27B",         "qwen__qwen3.8-27b.jsonl"),
    ("Qwen3.6-27B",         "qwen__qwen3.6-27b.jsonl"),
    # Zhipu GLM
    ("GLM-5.4",             "z-ai__glm-5.4.jsonl"),
    ("GLM-5.3",             "z-ai__glm-5.3.jsonl"),
    ("GLM-5.3 Prime",       "z-ai__glm-5.3-prime.jsonl"),
    ("GLM-5.3 Flash",       "z-ai__glm-5.3-flash.jsonl"),
    ("GLM-5.2",             "z-ai__glm-5.2.jsonl"),
    ("GLM-5.1",             "z-ai__glm-5.1.jsonl"),
    ("GLM-5",               "z-ai__glm-5.jsonl"),
    ("GLM-5 Turbo",         "z-ai__glm-5-turbo.jsonl"),
    ("GLM-4.7",             "z-ai__glm-4.7.jsonl"),
    ("GLM-4.5",             "z-ai__glm-4.5.jsonl"),
    # Meta, Amazon, Reflection, StepFun, NVIDIA, Mistral, MiniMax, Tencent, Xiaomi, Thinking Machines, Microsoft
    ("Muse Spark Open",     "meta__muse-spark-open.jsonl"),
    ("Llama 4 Maverick",    "meta-llama__llama-4-maverick.jsonl"),
    ("Amazon Ergo 1.0",     "amazon__ergo-1.0.jsonl"),
    ("Reflection Beam 1.0", "reflection__beam-1.0-501b-a23b.jsonl"),
    ("Step 5",              "stepfun__step-5.jsonl"),
    ("Nemotron 3 Ultra Base","nvidia__nemotron-3-ultra-550b-a55b.jsonl"),
    ("Nemotron 3 Super",    "nvidia__nemotron-3-super-120b-a12b.jsonl"),
    ("Nemotron 3.5 Super VL Base", "nvidia__nemotron-3.5-super-vl.jsonl"),
    ("Nemotron 3.5 Lightning","nvidia__nemotron-3.5-lightning.jsonl"),
    ("Nemotron 3 Nano Base","nvidia__nemotron-3-nano-30b-a3b.jsonl"),
    ("Mistral Large 3",     "mistralai__mistral-large-2512.jsonl"),
    ("Mistral Medium 3.5",  "mistralai__mistral-medium-3-5.jsonl"),
    ("Mistral Small 4",     "mistralai__mistral-small-2603.jsonl"),
    ("MiniMax M3",          "minimax__minimax-m3.jsonl"),
    ("Tencent Hy4",         "tencent__hy4.jsonl"),
    ("MiMo-V2.6-Pro",       "xiaomi__mimo-v2.6-pro.jsonl"),
    ("MiMo-V2.6-Flash",     "xiaomi__mimo-v2.6-flash.jsonl"),
    ("Inkling 2 Mini",      "thinkingmachines__inkling-2-mini.jsonl"),
    ("Phi 4",               "microsoft__phi-4.jsonl"),
] + [(name, f"{slug_for(mid)}.jsonl") for mid, (name, *_) in V3_ONLY.items()]

ALIAS_TO_HARD: dict[str, str] = {
    "DeepSeek V4 Pro Base": "DeepSeek V4 Pro",
    "DeepSeek V4 Flash Base": "DeepSeek V4 Flash",
    "DeepSeek V4.1 Flash (1017)": "DeepSeek V4.1 Flash",
    "Nemotron 3 Super Base": "Nemotron 3 Super",
}


def check_live_rows(mid, rows, expected, key="doc_id"):
    """New runs must cover every expected item once and report zero reasoning explicitly."""
    provider = V3_ONLY[mid][3]
    if len(rows) != len(expected) or {r[key] for r in rows} != expected:
        raise ValueError(f"{mid}: incomplete or duplicate {key} set")
    for r in rows:
        if (r.get("model_id") != mid or r.get("provider") != provider
                or r.get("ok") is not True or r.get("cot_leak") is not False
                or r.get("finish_reason") != "stop"
                or any(type(r.get(k)) is not int or r[k] != 0 for k in ("r_tok", "raw_r_tok"))):
            raise ValueError(f"{mid}: invalid route, response or reasoning telemetry for {r[key]}")


def load_hard_accs(empty_slots=None) -> tuple[dict[str, Fraction], dict[str, int]]:
    docs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"]
    dids = {d["doc_id"]: d["answers"] for d in docs}
    assert len(docs) == len(dids) == 82, f"Expected 82 unique doc_ids, got {len(docs)} / {len(dids)}"
    accs: dict[str, Fraction] = {}
    counts: dict[str, int] = {}
    for name, fname in HARD_FILES:
        p = TRACE_DIR / fname
        if not p.exists():
            continue
        max_r = MAX_RTOK_BY_MODEL.get(name, 0)
        by_d = {}
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("ok") and r["doc_id"] in dids:
                if type(r.get("r_tok")) is not int or not 0 <= r["r_tok"] <= max_r:
                    continue
                key = r["doc_id"]
                preds = r.get("preds")
                if key in by_d or not isinstance(preds, list) or len(preds) != 10:
                    raise ValueError(f"{name}: duplicate or malformed Code-Hard response for {key}")
                hits = sum(a.strip().lower() == b.strip().lower() for a, b in zip(preds, dids[key], strict=True))
                if hits != r["n_correct"]:
                    raise ValueError(f"{name}: Code-Hard hit count mismatch for {key}")
                by_d[key] = hits
                if empty_slots is not None:
                    empty_slots[name] = empty_slots.get(name, 0) + sum(not p.strip() for p in preds)
        if len(by_d) >= 70:
            accs[name] = Fraction(sum(by_d.values()), len(by_d) * 10)
            counts[name] = len(by_d)
    return accs, counts


def leave_lab_out(scores_for_lab, targets, labs):
    """Hold out whole labs and convert each log-BPB residual to score units."""
    rows, residuals, errors = [], [], []
    names = sorted(targets)
    for lab in sorted({labs[n] for n in names}):
        x = scores_for_lab(lab)
        train = [n for n in names if labs[n] != lab]
        fold = fit_ols_log(np.array([x[n] for n in train]), np.array([targets[n] for n in train]))
        for n in (n for n in names if labs[n] == lab):
            est, iv = predict_ols_log(fold, x[n], digits=None)
            residuals.append(math.log(est / targets[n]) / fold["b"])
            errors.append(100 * abs(est / targets[n] - 1))
            rows.append(
                {
                    "name": n,
                    "lab": lab,
                    "measured": targets[n],
                    "predicted": est,
                    "interval": iv,
                }
            )
    return {
        "n": len(rows),
        "labs": len({r["lab"] for r in rows}),
        "mape": float(np.mean(errors)),
        "covered": sum(r["interval"][0] <= r["measured"] <= r["interval"][1] for r in rows),
        "rows": rows,
    }, residuals


def tinker_targets(archives):
    """Match products, documents and byte denominators before pooling any log losses."""
    original = {d["doc_id"]: d for d in evidence.rows(ROOT / "data/anpaure_v1_corpus_1000.jsonl")}
    code = {k: d for k, d in original.items() if d["domain"] == "code"}
    texts = {d["doc_id"]: unmask_doc(d) for d in json.loads(BENCH_PATH.read_text())["docs"]}
    fresh = {k for k, text in texts.items() if not any(text in d["text"] for d in code.values())}
    assert (len(original), len(code), len(texts), len(fresh)) == (1000, 200, 82, 60)
    routes = {a["model_id"]: n for n, a in archives.items()}
    hard = {name: {} for name in archives}
    with (ROOT / "runs/anpi_v3_tinker_hard82.csv").open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            name, k = routes[row["route"]], row["doc_id"]
            assert k not in hard[name] and row["sha256"] == hashlib.sha256(texts[k].encode()).hexdigest()
            assert 0 <= len(texts[k].encode()) - int(row["bytes"]) <= 128
            hard[name][k] = {"nll": float(row["nll"]), "bytes": int(row["bytes"])}

    def bpb(rows):
        assert all(0 < r["nll"] < math.inf and r["bytes"] > 0 for r in rows)
        return math.fsum(r["nll"] for r in rows) / math.log(2) / sum(r["bytes"] for r in rows)

    general, code260, hard82 = {}, {}, {}
    for name, archive in archives.items():
        base = archive["per_doc"]
        assert len(base) == len(original) and {r["doc_id"] for r in base} == original.keys()
        assert all(original[r["doc_id"]]["domain"] == r["domain"] for r in base)
        assert hard[name].keys() == texts.keys()
        extra = [hard[name][k] for k in sorted(fresh)]
        general[name] = bpb(base + extra)
        code260[name] = bpb([r for r in base if r["doc_id"] in code] + extra)
        hard82[name] = bpb(list(hard[name].values()))
    return general, code260, hard82


def validate_open_weights(by_name, labs, anchors, features, v2_features):
    # A test lab can itself supply standardization anchors. Drop its whole
    # contribution before combining cloze and continuation in each fold.
    def general_scores(axes, lab):
        mu, sd = anchor_scaling(axes, anchors, labs, lab)
        scores = {}
        # The archived baseline has no measurements for releases added in v3.
        for n in axes:
            z = (axes[n] - mu) / sd
            scores[n] = float(0.5 * (z[0] + z[2]))
        return scores

    parsed = json.loads(elie_snapshot.SNAPSHOT.read_text())["models"]
    refs = {n: parsed[MODEL_META[m["model_id"]][-1]] for n, m in by_name.items() if m["elie_bpb"] is not None}
    targets = {n: elie_snapshot.targets(r) for n, r in refs.items()}
    elie = {n: t[1] for n, t in targets.items()}
    elie_code = {n: t[0] for n, t in targets.items()}
    archives = {
        n: json.loads(evidence.text(WB_ANCHOR_DIR / f"{slug}__tinker.json"))
        for slug, n in WB_NAME.items() if n in by_name
    }
    panel = set(archives)
    # Preserve the original ten-model panel. Report the other available matches separately.
    for name in ("gpt-oss-120b", "gpt-oss-20b"):
        archives[name] = json.loads(evidence.text(WB_ANCHOR_DIR / f"openai__{name}__tinker.json"))
    vl = "Nemotron 3.5 Super VL Base"
    vl_file = "nvidia__NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16__tinker.json"
    archives[vl] = json.loads(evidence.text(WB_ANCHOR_DIR.parent / "bpb_tinker_blind" / vl_file))
    overall, code260, hard82 = tinker_targets(archives)
    tinker = {n: v for n, v in overall.items() if n in panel}
    tinker_code = {n: v for n, v in code260.items() if n in panel}
    for n in refs:
        by_name[n]["elie_bpb"] = elie[n]
    for n in archives:
        by_name[n]["anpi_bpb"] = overall[n]
        by_name[n]["anpi_exact"] = True
    code_x = {n: x_code(m) for n, m in by_name.items()}
    hard, _ = leave_lab_out(lambda lab: code_x, {n: hard82[n] for n in panel}, labs)
    sensitivity = {}
    for label, subset in [("plus_vl", panel | {vl}), ("all_matches", set(archives))]:
        gen, _ = leave_lab_out(lambda lab: general_scores(features, lab),
                               {n: overall[n] for n in subset}, labs)
        ch, _ = leave_lab_out(lambda lab: code_x, {n: hard82[n] for n in subset}, labs)
        sensitivity[label] = {"general": gen, "code_hard": ch}
    general, code = {}, {}
    gen_r, code_r = [], []
    for key, bpbs, code_bpbs in [("elie", elie, elie_code), ("tinker", tinker, tinker_code)]:
        general[key], rg = leave_lab_out(lambda lab: general_scores(features, lab), bpbs, labs)
        # Compare the two versions on identical targets and folds, not the larger v2 panel.
        baseline, _ = leave_lab_out(lambda lab: general_scores(v2_features, lab), bpbs, labs)
        general[key]["matched_v2_mape"] = baseline["mape"]
        code[key], rc = leave_lab_out(lambda lab: code_x, code_bpbs, labs)
        gen_r.extend(rg)
        code_r.extend(rc)
    return {
        "general": general,
        "code_hard": hard,
        "tinker_sensitivity": sensitivity,
        "tinker_routes": {n: a["model_id"] for n, a in archives.items()},
        "elie_routes": {n: r["repo"] for n, r in refs.items()},
        "code": code,
        "sigma_x": float(np.sqrt(np.mean(np.square(gen_r)))),
        "sigma_x_code": float(np.sqrt(np.mean(np.square(code_r)))),
        "sigma_x_n": len(gen_r),
        "n_distinct": len(elie.keys() | tinker.keys()),
    }


def x_code(m):
    return math.log1p(-m["code_acc"] / 100.0)


def build_data() -> dict:
    hard_empty = {}
    hard_accs, hard_counts = load_hard_accs(hard_empty)
    data = v2p.build_data()
    v1_raw = json.loads(v2p.V1_CAL_PATH.read_text(encoding="utf-8"))
    v1 = {m["name"]: m for m in v1_raw["models"]}

    # Keep published bank weights fixed when a model has missing documents.
    all_by_nm = {m["name"]: m for m in data["models"]}
    labs = {n: m["lab"] for n, m in all_by_nm.items()}
    # Compare against the actual v2 builder inputs, before v2 display rounding.
    v2_raw = {m["model_id"]: m for m in json.loads(V2_SUMMARY_PATH.read_text())["models"]}
    v2_features = {
        n: score_axes(v2_raw[m["model_id"]]["acc_ci"], v1[n]["auc"], v1[n]["top1_pct"] / 100)
        for n, m in all_by_nm.items()
    }
    rank_ids = {r["item_id"] for r in json.loads(RANK_BANK.read_text())["items"]}
    assert len(rank_ids) == 954
    assert sum(len(r) for d, _, r in scoring_bank().values() if d == "code") == 694
    models_v3: list[dict] = []
    candidates = list(data["models"])
    hard_ids = {d["doc_id"] for d in json.loads(BENCH_PATH.read_text())["docs"]}
    for mid, (name, lab, access, _) in V3_ONLY.items():
        filename = f"{slug_for(mid)}.jsonl"
        # Only the recorded provider exclusions may be absent.
        expected_ranks = rank_ids - FILTERED_RANKS.get(mid, set())
        check_live_rows(mid, evidence.rows(TRACE_DIR / filename), hard_ids)
        check_live_rows(mid, evidence.rows(RANK_TRACE_DIR / filename), expected_ranks, "item_id")
        labs[name] = lab
        candidates.append(dict(
            name=name, model_id=mid, lab=lab, access=access, provider="openrouter",
            n_total=500, n_ok=500 - len(FILTERED_CLOZE.get(mid, set())),
            asl3_blocked=False, template_bypass=False, floor=False,
            anpi_exact=False, anpi_bpb=None, is_elie=False, elie_bpb=None,
        ))
    for m in candidates:
        hkey = m["name"] if m["name"] in hard_accs else ALIAS_TO_HARD.get(m["name"])
        if hkey is None or hkey not in hard_accs:
            continue
        # Reconstruct fractions from saved observations, never from a displayed percentage.
        mid = m["model_id"]
        directory = V3_CLOZE_DIR if mid in V3_ONLY else V2_TRACE_DIR
        responses = evidence.rows(directory / f"{slug_for(mid)}.jsonl")
        if mid in V3_ONLY:
            check_live_rows(mid, responses, set(scoring_bank()) - FILTERED_CLOZE.get(mid, set()))
        docs = score_rows(responses).values()
        m["empty_scored_blanks"] = hard_empty[hkey] + sum(
            not r["preds"][i].strip() for r in responses if r["ok"]
            for i, _ in scoring_bank()[r["doc_id"]][2]
        )
        rates = domain_rates(docs)
        code = [r for r in docs if r.domain == "code"]
        old = Fraction(sum(r.hits for r in code), sum(r.blanks for r in code))
        hard = hard_accs[hkey]
        combined = (694 * old + 820 * hard) / 1514
        ranks, _ = load_traces(mid, rank_ids)
        assert mid not in V3_ONLY or len(ranks) == len(rank_ids) - len(FILTERED_RANKS.get(mid, set()))
        first = sum(r["gold_rank"] == 1 for r in ranks)
        assert len(rates) == 5 and len(docs) == m["n_ok"] and m["n_total"] == 500
        m["n_ranked"], m["n_first"] = len(ranks), first
        m["v1_top1"] = 100 * first / len(ranks)
        m["v1_auc"] = sum(8 - r["gold_rank"] for r in ranks) / (7 * len(ranks))
        m["n_missing_v2"] = 500 - len(docs)
        m["code_acc_v2"] = float(100 * old)
        m["code_acc_hard"] = float(100 * hard)
        m["n_hard_ok"] = hard_counts[hkey]
        m["n_scored_blanks"] = sum(r.blanks for r in docs) + hard_counts[hkey] * 10
        m["n_ok"] = len(docs) + hard_counts[hkey]
        m["n_total"] = 582
        m["code_acc"] = float(100 * combined)
        m["domains"] = {k: 100 * rates[k] for k in sorted(rates)}
        m["domains"]["code"] = m["code_acc"]
        m["prose_acc"] = math.fsum(v for k, v in m["domains"].items() if k != "code") / 4
        m["acc_ci"] = math.fsum(m["domains"].values()) / 5
        models_v3.append(m)

    # Standardize cloze and first choice separately on the same 29 references as v2.
    anch29 = sorted(
        set(OAI_ASC)
        | {
            nm
            for nm in all_by_nm
            if nm in v1 and v1[nm].get("is_anchor") and not v1[nm].get("template_bypass")
        }
        | {
            nm
            for nm in all_by_nm
            if nm in v1 and v1[nm].get("anpi_exact") and not v1[nm].get("template_bypass")
        }
    )
    v3_by_nm = {m["name"]: m for m in models_v3}
    assert len(anch29) == 29
    assert set(OPENAI_LOSS) | set(ANTHROPIC_LOSS) <= v3_by_nm.keys()
    assert len(models_v3) == len(v3_by_nm) == len({m["model_id"] for m in models_v3})
    feat_all = dict(v2_features)
    for m in models_v3:
        feat_all[m["name"]] = score_axes(m["acc_ci"] / 100, m["v1_auc"], m["n_first"] / m["n_ranked"])
    mu, sd = anchor_scaling(feat_all, anch29, labs)
    for m in models_v3:
        axes = feat_all[m["name"]]
        z = (axes - mu) / sd
        m["x_cloze"], m["x_v1"] = float(axes[0]), float(axes[1])
        m["x_dual"] = m["x_dual_t1"] = float((z[0] + z[2]) / 2)

    validation = validate_open_weights(v3_by_nm, labs, anch29, feat_all, v2_features)
    sigma_x_code = validation["sigma_x_code"]

    # Refit both published loss scales with a shared slope.
    oai_code_m = [m for m in models_v3 if m["name"] in OPENAI_LOSS]
    ant_code_m = [m for m in models_v3 if m["name"] in ANTHROPIC_LOSS]

    code_shared_fit = fit_shared_slope_wls(
        {
            "openai": (
                np.array([x_code(m) for m in oai_code_m]),
                np.array([OPENAI_LOSS[m["name"]] for m in oai_code_m]),
            ),
            "anthropic": (
                np.array([x_code(m) for m in ant_code_m]),
                np.array([ANTHROPIC_LOSS[m["name"]] for m in ant_code_m]),
            ),
        }
    )
    code_shared_fit["sigma_x"] = sigma_x_code

    oai_lo = min(x_code(m) for m in oai_code_m)
    oai_hi = max(x_code(m) for m in oai_code_m)
    ant_lo = min(x_code(m) for m in ant_code_m)
    ant_hi = max(x_code(m) for m in ant_code_m)

    for m in models_v3:
        xc = x_code(m)
        m["x_code"] = xc
        m["code_scales"] = {}
        for key, lab_name, lo, hi in [
            ("openai", "OpenAI", oai_lo, oai_hi),
            ("anthropic", "Anthropic", ant_lo, ant_hi),
        ]:
            fit_k = code_shared_fit["labs"][key]
            same_lab = m["lab"] == lab_name
            est, iv = predict_shared_log(fit_k, xc, None if same_lab else sigma_x_code, digits=None)
            pub = OPENAI_LOSS.get(m["name"]) if key == "openai" else ANTHROPIC_LOSS.get(m["name"])
            m["code_scales"][key] = {
                "est": est,
                "pub": pub,
                "extrap": bool(xc < lo - 1e-9 or xc > hi + 1e-9),
                "interval": iv,
                "interval_kind": f"within-{key}" if same_lab else "cross-lab",
            }

    # Recompute exact LOO holdouts for both OpenAI & Anthropic on upgraded 1,514-blank code_acc
    def compute_code_holdouts(
        lab_models: list[dict],
        loss_map: dict[str, float],
        other_models: list[dict],
        other_loss: dict[str, float],
        lab_key: str,
    ) -> list[dict]:
        other_x = np.array([x_code(m) for m in other_models])
        other_y = np.array([other_loss[m["name"]] for m in other_models])
        rows = []
        for i, m in enumerate(lab_models):
            sub_x = np.array([x_code(o) for j, o in enumerate(lab_models) if j != i])
            sub_y = np.array([loss_map[o["name"]] for j, o in enumerate(lab_models) if j != i])
            if lab_key == "openai":
                sf = fit_shared_slope_wls({"openai": (sub_x, sub_y), "anthropic": (other_x, other_y)})
            else:
                sf = fit_shared_slope_wls({"openai": (other_x, other_y), "anthropic": (sub_x, sub_y)})
            est, (ilo, ihi) = predict_shared_log(sf["labs"][lab_key], x_code(m), digits=None)
            meas = loss_map[m["name"]]
            rows.append(
                {
                    "name": m["name"],
                    "measured": meas,
                    "predicted": est,
                    "interval": [ilo, ihi],
                    "error_pct": 100.0 * (est - meas) / meas,
                }
            )
        return rows

    oai_ch = sorted(
        compute_code_holdouts(oai_code_m, OPENAI_LOSS, ant_code_m, ANTHROPIC_LOSS, "openai"),
        key=lambda r: (-r["measured"], r["name"]),
    )
    ant_ch = sorted(
        compute_code_holdouts(ant_code_m, ANTHROPIC_LOSS, oai_code_m, OPENAI_LOSS, "anthropic"),
        key=lambda r: (-r["measured"], r["name"]),
    )

    for sm, ch_rows, key, lab_name in [
        (data["meta"]["code_scales"][0], oai_ch, "openai", "OpenAI"),
        (data["meta"]["code_scales"][1], ant_ch, "anthropic", "Anthropic"),
    ]:
        sm["fit"] = code_shared_fit["labs"][key]
        sm["fit_ols"] = code_shared_fit["ols"][key]
        sm["n_anchors"] = len(ch_rows)
        sm["loo_mape"] = float(np.mean([abs(r["error_pct"]) for r in ch_rows]))
        sm["loo_covered"] = sum(r["interval"][0] <= r["measured"] <= r["interval"][1] for r in ch_rows)
        sm["holdouts"] = ch_rows
        within_w = [
            100.0
            * (m["code_scales"][key]["interval"][1] - m["code_scales"][key]["interval"][0])
            / (2.0 * m["code_scales"][key]["est"])
            for m in models_v3
            if m["lab"] == lab_name
        ]
        cross_w = [
            100.0
            * (m["code_scales"][key]["interval"][1] - m["code_scales"][key]["interval"][0])
            / (2.0 * m["code_scales"][key]["est"])
            for m in models_v3
            if m["lab"] != lab_name
        ]
        sm["interval_within_pct"] = round(float(np.median(within_w)), 1)
        sm["interval_cross_pct"] = round(float(np.median(cross_w)), 1)

    # Only lab-held-out v3 predictions belong in the current release.
    current = [dict(r, version="v3", group="calibration") for r in validation["general"]["tinker"]["rows"]]
    validation.update(
        standardization_anchors=anch29,
        v2_only_anchors=sorted(set(anch29) - v3_by_nm.keys()),
        live_mix="Dual-T1",
        open_whitebox=current,
    )
    # Publish only current quantities. In particular, v2 loss estimates and ranks
    # refer to a different code bank and a larger population.
    fields = [
        "name",
        "model_id",
        "lab",
        "access",
        "provider",
        "n_ok",
        "n_scored_blanks",
        "empty_scored_blanks",
        "n_first",
        "n_ranked",
        "n_total",
        "asl3_blocked",
        "acc_ci",
        "code_acc",
        "prose_acc",
        "domains",
        "v1_auc",
        "v1_top1",
        "x_dual",
        "x_dual_t1",
        "x_cloze",
        "x_v1",
        "x_code",
        "code_scales",
        "floor",
        "anpi_exact",
        "anpi_bpb",
        "is_elie",
        "elie_bpb",
        "template_bypass",
        "code_acc_v2",
        "code_acc_hard",
        "n_hard_ok",
        "n_missing_v2",
    ]
    models = [{k: m[k] for k in fields} for m in sorted(models_v3, key=lambda m: m["x_dual"])]
    for axis, field in [("x_dual", "rank"), ("x_code", "code_rank")]:
        order = sorted(models, key=lambda m: m[axis])
        for i, m in enumerate(order):
            m[field] = order[i - 1][field] if i and m[axis] == order[i - 1][axis] else i + 1
    meta = {
        "version": "ANPI v3",
        "n_models": len(models),
        "n_labs": len({m["lab"] for m in models}),
        "scoring_rule": "Average five domains equally. Combine observed code bank accuracies with fixed weights 694:820.",
        "n_docs": 582,
        "presented_blanks_per_doc": 10,
        "blanks_per_doc": 10,
        "presented_blanks_per_model": 5820,
        "total_blanks_per_model": 5514,
        "n_complete": sum(m["n_ok"] == 582 for m in models),
        "n_hard_complete": sum(m["n_hard_ok"] == 82 for m in models),
        "n_hard_accepted": sum(m["n_hard_ok"] for m in models),
        "code_scales": data["meta"]["code_scales"],
        "code_shared_fit": code_shared_fit,
        "honest": validation,
        "lab_colors": data["meta"]["lab_colors"],
    }
    return {"meta": meta, "models": models}


def render_code_hard_chart(data):
    result = data["meta"]["honest"]["code_hard"]
    return f"""    <div class="prose">
      <p><b>Open-weight models (Frontier Code).</b> We used the full 1,514-blank Frontier Code score to predict Tinker’s BPB on the 82 unmasked Code-Hard excerpts. Holding out one lab at a time gave a mean absolute percentage error of {result['mape']:.2f}%. The 95% prediction intervals covered {result['covered']} of {result['n']} measured losses.</p>
    </div>
    <div class="chart"><svg id="codeHardChart" role="img" aria-label="Code-Hard measured and lab-held-out bits per byte with 95% prediction intervals" viewBox="0 0 760 360"></svg></div>
    <p class="cap">Filled dots show measured bits per byte. Open diamonds show ANPI estimates with the model’s entire lab held out. Whiskers show 95% prediction intervals.</p>
    <script>
      document.addEventListener("DOMContentLoaded", () => {{
        renderLossChart("codeHardChart", H.code_hard.rows.slice().sort((a, b) => b.measured - a.measured), {{step: 0.05, openWeight: true}});
      }});
    </script>
"""


def render_html(data):
    m = data["meta"]
    h = m["honest"]
    oai, ant = m["code_scales"]
    elie, tinker = h["general"]["elie"], h["general"]["tinker"]
    lo, hi = sorted((elie["mape"], tinker["mape"]))
    extra = h["tinker_sensitivity"]["plus_vl"]
    all_matches = h["tinker_sensitivity"]["all_matches"]
    return v2p.render_template(
        {
            "ICON": '<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 32 32%22%3E%3Crect width=%2232%22 height=%2232%22 rx=%226%22 fill=%22%23232627%22/%3E%3Cpath d=%22M6 25L15 6H17L26 25H22L20 20H12L10 25ZM13.3 17H18.7L16 10Z%22 fill=%22%23fff%22 fill-rule=%22evenodd%22/%3E%3C/svg%3E"/>\n',
            "VERSION": "v3",
            "CITE_CSS": (Path(__file__).with_name("templates") / "citation.css").read_text(encoding="utf-8").rstrip(),
            "CITE_LINK": '      <a class="ver-button cite-btn" href="#citation">Cite</a>\n',
            "CITATION": (Path(__file__).with_name("templates") / "citation.html").read_text(encoding="utf-8"),
            "FLOOR_MODELS": "GPT-5.1 Codex and GPT-5.2 Codex",
            "HARD_CHART": render_code_hard_chart(data),
            "GENERAL_CORPUS": (
                "1,060 documents. We added 60 Code-Hard excerpts to the original 1,000 documents "
                "and counted the 22 overlapping excerpts only once"
            ),
            "RANK_COUNT": " &middot; ${m.n_first} first choices in ${m.n_ranked} rankings",
            "SENSITIVITY": (
                '      <details><summary>How much does the choice of Tinker models matter?</summary>'
                f'<p>Both plots use the same {tinker["n"]} models from {tinker["labs"]} labs. Adding the earlier '
                f'v2 holdout Nemotron 3.5 Super VL gives {extra["general"]["mape"]:.2f}% General error and '
                f'{extra["code_hard"]["mape"]:.2f}% Code-Hard error. Including GPT-OSS 20B and 120B as well '
                f'gives {all_matches["general"]["mape"]:.2f}% and {all_matches["code_hard"]["mape"]:.2f}% '
                f'across all {all_matches["general"]["n"]} matches. The two GPT-OSS endpoints have unusually high '
                'raw-text BPB on the full corpus. Each comparison refits the model with one lab held out.</p></details>'
            ),
            "DEFAULT_MODE": "code",
            "SCALES": "code_scales",
            "SIGMA": "H.sigma_x",
            "WRITEUP_LABEL": "v2 writeup",
            "TECHNICAL": "v2 technical writeup",
            "N_MODELS": str(m["n_models"]),
            "N_LABS": str(m["n_labs"]),
            "N_SCALES": str(len(m["code_scales"])),
            "W_OAI": str(oai["interval_within_pct"]),
            "W_X": str(oai["interval_cross_pct"]),
            "STAT_COLUMNS": "3",
            "V2_TRIAL_CARD": "",
            "V2_HOLDOUT": "",
            "V2_CHART": "",
            "CODE_COUNT": "1,514",
            "MAX_BLANKS": "5,514",
            "CODE_METRIC": f"{oai['loo_mape']:.2f}% OpenAI and {ant['loo_mape']:.2f}% Anthropic leave-one-model-out error",
            "LOLO_STAT": f"{lo:.2f}&ndash;{hi:.2f}%",
            "LOLO_COHORTS": f"Elie-{elie['n']} &amp; Tinker-{tinker['n']}",
            "CALIBRATION": (
                f"Holding out each lab in turn gives mean absolute percentage errors of {elie['mape']:.2f}% "
                f"on {elie['n']} Elie models (v2 scored {elie['matched_v2_mape']:.2f}%) and "
                f"{tinker['mape']:.2f}% on the {tinker['n']} Tinker models plotted below "
                f"(v2 scored {tinker['matched_v2_mape']:.2f}% on the same corpus). "
                f"The 95% prediction intervals covered {tinker['covered']} of {tinker['n']} Tinker measurements. "
                '<a href="https://eliebak.com/pretraining-index">Elie Bakouch’s Uncheatable Eval</a> uses a separate corpus. '
                "We exclude the test lab from both score standardization and the BPB fit. "
                "These are cross-validation results on known models."
            ),
            "DOCS": "582 documents from November and December 2026. Score up to 5,514 of the 5,820 blank predictions.",
            "BANK": (
                "The original 100 code excerpts contribute 694 scored blanks. Code-Hard adds 82 excerpts with ten blanks each. "
                "We combine bank accuracies with fixed weights of 694 and 820 even when responses are missing. Each of the five domains has 20% weight. The new excerpts come from "
                "67 commits (22 excerpts from November and 60 from December). The replay accepts a saved reasoning "
                "count of zero, with a one-token allowance for Step 5. Some collectors also recorded missing telemetry as zero. "
                f"{m['n_hard_complete']} of {m['n_models']} models completed all 82 excerpts "
                f"({100 * m['n_hard_complete'] / m['n_models']:.1f}%). {m['n_complete']} completed all 582 documents. "
                "The General score uses v2 cloze values for two reference models without Code-Hard data, "
                "Inkling and Ripple 65B Base. Neither appears in the v3 validation cohorts."
            ),
            "UNCERTAINTY": (
                f"We estimate cross-lab scatter separately for Code and General from {h['sigma_x_n']} "
                f"lab-held-out comparisons across {h['n_distinct']} distinct leaderboard entries. Tinker contributes 260 code documents for Code and "
                "1,060 documents for General. For Elie we use repository code and the five-domain Uncheatable Eval. The intervals are approximate. The observations overlap across panels and coverage on new labs may differ."
            ),
            "BLOCKED": "m.n_missing_v2",
            "HARD_NOTE": (
                'm.empty_scored_blanks ? `${m.empty_scored_blanks} empty answer slots counted as misses.` : "",\n      '
                'm.n_hard_ok < 82 ? `Code-Hard excludes ${82 - m.n_hard_ok} of 82 excerpts.` : "",\n      '
            ),
            "READING": (
                "A model held out of the published-loss fit can have a sibling in training. Small gaps are uncertain, "
                "especially across labs. Some names refer to a model family. "
                "For example, Elie measures base weights for Nemotron Super and Ultra while Tinker measures served "
                "checkpoints. Hover over a Tinker point to see the route. The checks hold out labs. The scored documents can overlap with the cloze bank."
            ),
            "THEME_JS": (ROOT / "docs/theme.js").read_text().rstrip(),
            "SERVED_LIMIT": "The tests measure the served model. Post-training can affect both cloze and continuation answers.",
            "DATA": json.dumps(data, ensure_ascii=False),
        }
    )

def main() -> None:
    data = build_data()
    page = render_html(data)
    OUT_JSON.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    OUT_V3.write_text(page, encoding="utf-8")
    OUT_IDX.write_text(page, encoding="utf-8")
    m = data["meta"]
    print(f"ANPI v3: {m['n_models']} models, {m['n_hard_accepted']} accepted Code-Hard responses")
    for scale in m["code_scales"]:
        print(
            f"{scale['label']} LOO: {scale['loo_mape']:.2f}% ({scale['loo_covered']}/{scale['n_anchors']} covered)"
        )
    hard = m["honest"]["code_hard"]
    print(f"Tinker Code-Hard LOLO: {hard['mape']:.2f}% on {hard['n']} models")
    for corpus, series in m["honest"]["general"].items():
        print(f"{corpus} General LOLO: {series['mape']:.2f}% on {series['n']} models")


if __name__ == "__main__":
    main()
