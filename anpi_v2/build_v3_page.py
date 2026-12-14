"""Replay Code-Hard, refit v3 calibrations and render both live leaderboard files."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2 import build_v2_page as v2p
from anpi_v2 import evidence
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
from build_anpaure_index_v1 import MODEL_META

BENCH_PATH = ROOT / "runs" / "anpi_code_hard_clean82.json"
TRACE_DIR = ROOT / "runs" / "anpi_code_hard_traces"
OUT_V3 = ROOT / "docs" / "v3.html"
OUT_IDX = ROOT / "docs" / "index.html"
OUT_JSON = ROOT / "runs" / "anpi_v3_calibrated.json"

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
]

ALIAS_TO_HARD: dict[str, str] = {
    "DeepSeek V4 Pro Base": "DeepSeek V4 Pro",
    "DeepSeek V4 Flash Base": "DeepSeek V4 Flash",
    "DeepSeek V4.1 Flash (1017)": "DeepSeek V4.1 Flash",
    "Nemotron 3 Super Base": "Nemotron 3 Super",
}


def load_hard_accs() -> tuple[dict[str, float], dict[str, int]]:
    docs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"]
    dids = {d["doc_id"] for d in docs}
    assert len(docs) == len(dids) == 82, f"Expected 82 unique doc_ids, got {len(docs)} / {len(dids)}"
    accs: dict[str, float] = {}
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
                by_d[r["doc_id"]] = r
        if len(by_d) >= 70:
            accs[name] = sum(r["n_correct"] for r in by_d.values()) / (len(by_d) * 10.0)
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
            est, iv = predict_ols_log(fold, x[n])
            residuals.append(math.log(est / targets[n]) / fold["b"])
            errors.append(100 * abs(est / targets[n] - 1))
            rows.append(
                {
                    "name": n,
                    "lab": lab,
                    "measured": targets[n],
                    "predicted": round(est, 4),
                    "interval": [round(v, 4) for v in iv],
                }
            )
    return {"n": len(rows), "mape": round(float(np.mean(errors)), 2), "rows": rows}, residuals


def general_tinker_bpb(archives):
    """Pool the original 1,000 documents with 60 non-overlapping Code-Hard excerpts."""
    additions = {name: [] for name in archives}
    with (ROOT / "runs/anpi_v3_general_code60.csv").open(encoding="utf-8") as source:
        for row in csv.DictReader(source):
            additions[row["model"]].append(row)
    targets = {}
    for name, extra in additions.items():
        assert len(extra) == len({row["doc_id"] for row in extra}) == 60
        docs = archives[name]["per_doc"] + extra
        assert len(docs) == 1060
        bits = math.fsum(float(r["nll"]) for r in docs) / math.log(2)
        targets[name] = bits / sum(int(r["bytes"]) for r in docs)
    return targets


def validate_open_weights(by_name, labs, anchors, features, v2_features):
    # A test lab can itself supply standardization anchors. Drop its whole
    # contribution before combining cloze and continuation in each fold.
    def general_scores(axes, lab):
        mu, sd = anchor_scaling(axes, anchors, labs, lab)
        scores = {}
        for n in by_name:
            z = (axes[n] - mu) / sd
            scores[n] = float(0.5 * (z[0] + z[2]))
        return scores

    elie = {n: m["elie_bpb"] for n, m in by_name.items() if m["elie_bpb"] is not None}
    archives = {
        n: json.loads(evidence.text(WB_ANCHOR_DIR / f"{slug}__tinker.json"))
        for slug, n in WB_NAME.items() if n in by_name
    }
    tinker = general_tinker_bpb(archives)
    parsed = json.loads((ROOT / "runs/elie_pretraining_index_parsed.json").read_text())
    elie_code = {n: parsed[MODEL_META[by_name[n]["model_id"]][-1]]["code_bpb"] for n in elie}
    tinker_code = {n: values["summary"]["domains"]["code"]["bpb"] for n, values in archives.items()}
    code_x = {n: x_code(m) for n, m in by_name.items()}
    general, code = {}, {}
    gen_r, code_r = [], []
    for key, bpbs, code_bpbs in [("elie", elie, elie_code), ("tinker", tinker, tinker_code)]:
        general[key], rg = leave_lab_out(lambda lab: general_scores(features, lab), bpbs, labs)
        # Compare the two versions on identical targets and folds, not the larger v2 panel.
        baseline, _ = leave_lab_out(lambda lab: general_scores(v2_features, lab), bpbs, labs)
        general[key]["matched_v2_mape"] = baseline["mape"]
        code[key], rc = leave_lab_out(lambda lab: code_x, code_bpbs, labs)
        if key == "tinker":
            # Keep the leaderboard interval calibration on its original 1,000-document reference.
            reference = {n: by_name[n]["anpi_bpb"] for n in tinker}
            _, rg = leave_lab_out(lambda lab: general_scores(features, lab), reference, labs)
        gen_r.extend(rg)
        code_r.extend(rc)
    return {
        "general": general,
        "code": code,
        "sigma_x": float(np.sqrt(np.mean(np.square(gen_r)))),
        "sigma_x_code": float(np.sqrt(np.mean(np.square(code_r)))),
        "sigma_x_n": len(gen_r),
        "n_distinct": len(elie.keys() | tinker.keys()),
    }


def x_code(m):
    return float(np.log(max(1e-4, 1.0 - m["code_acc"] / 100.0)))


def build_data() -> dict:
    hard_accs, hard_counts = load_hard_accs()
    data = v2p.build_data()
    v1_raw = json.loads(v2p.V1_CAL_PATH.read_text(encoding="utf-8"))
    v1 = {m["name"]: m for m in v1_raw["models"]}

    # Keep published bank weights fixed when a model has missing documents.
    all_by_nm = {m["name"]: m for m in data["models"]}
    labs = {n: m["lab"] for n, m in all_by_nm.items()}
    v2_features = {
        n: score_axes(m["acc_ci"] / 100, m["v1_auc"], m["v1_top1"] / 100) for n, m in all_by_nm.items()
    }
    models_v3: list[dict] = []
    for m in data["models"]:
        hkey = m["name"] if m["name"] in hard_accs else ALIAS_TO_HARD.get(m["name"])
        if hkey is None or hkey not in hard_accs:
            continue
        a_hard = hard_accs[hkey]
        a_v2 = m["code_acc"] / 100.0
        a_comb = (a_hard * 820.0 + a_v2 * 694.0) / 1514.0
        m["n_missing_v2"] = m["n_total"] - m["n_ok"]
        m["code_acc_v2"] = m["code_acc"]
        m["code_acc_hard"] = round(a_hard * 100.0, 2)
        m["n_hard_ok"] = hard_counts[hkey]
        m["n_scored_blanks"] = int(m["n_scored_blanks"]) + hard_counts[hkey] * 10
        m["n_ok"] = int(m["n_ok"]) + hard_counts[hkey]
        m["n_total"] = int(m["n_total"]) + 82
        m["code_acc"] = round(a_comb * 100.0, 2)
        m["domains"]["code"] = m["code_acc"]
        acc_5dom = (
            m["domains"]["code"]
            + m["domains"]["essays"]
            + m["domains"]["news"]
            + m["domains"]["papers"]
            + m["domains"]["reference"]
        ) / 5.0
        m["acc_ci"] = round(acc_5dom, 2)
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
    # Use upgraded acc_ci where available in v3, else v2 acc_ci for the 2 non-v3 anchors (Inkling / Ripple 65B Base)
    feat_all = {}
    for nm in set(anch29) | set(v3_by_nm):
        m_ref = v3_by_nm.get(nm) or all_by_nm[nm]
        feat_all[nm] = score_axes(m_ref["acc_ci"] / 100.0, m_ref["v1_auc"], m_ref["v1_top1"] / 100.0)
    mu_cl = float(np.mean([feat_all[n][0] for n in anch29]))
    sd_cl = float(np.std([feat_all[n][0] for n in anch29], ddof=1))
    mu_t1 = float(np.mean([feat_all[n][2] for n in anch29]))
    sd_t1 = float(np.std([feat_all[n][2] for n in anch29], ddof=1))

    for m in models_v3:
        rc, _rv, rt = feat_all[m["name"]]
        xd = 0.5 * ((rc - mu_cl) / sd_cl) + 0.5 * ((rt - mu_t1) / sd_t1)
        m["x_cloze"] = round(float(rc), 4)
        m["x_dual"] = round(float(xd), 4)
        m["x_dual_t1"] = round(float(xd), 4)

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
    code_shared_fit["sigma_x"] = round(sigma_x_code, 4)

    oai_lo = min(x_code(m) for m in oai_code_m)
    oai_hi = max(x_code(m) for m in oai_code_m)
    ant_lo = min(x_code(m) for m in ant_code_m)
    ant_hi = max(x_code(m) for m in ant_code_m)

    for m in models_v3:
        xc = x_code(m)
        m["x_code"] = round(xc, 4)
        m["code_scales"] = {}
        for key, lab_name, lo, hi in [
            ("openai", "OpenAI", oai_lo, oai_hi),
            ("anthropic", "Anthropic", ant_lo, ant_hi),
        ]:
            fit_k = code_shared_fit["labs"][key]
            same_lab = m["lab"] == lab_name
            est, iv = predict_shared_log(fit_k, xc, None if same_lab else sigma_x_code)
            pub = OPENAI_LOSS.get(m["name"]) if key == "openai" else ANTHROPIC_LOSS.get(m["name"])
            m["code_scales"][key] = {
                "est": round(est, 4),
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
            est, (ilo, ihi) = predict_shared_log(sf["labs"][lab_key], x_code(m), None)
            meas = loss_map[m["name"]]
            rows.append(
                {
                    "name": m["name"],
                    "measured": meas,
                    "predicted": round(est, 4),
                    "interval": [round(ilo, 4), round(ihi, 4)],
                    "error_pct": round(100.0 * (est - meas) / meas, 2),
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
        sm["loo_mape"] = round(float(np.mean([abs(r["error_pct"]) for r in ch_rows])), 2)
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
    for i, m in enumerate(models, 1):
        m["rank"] = i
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


# Tinker, 2026-12-14. Byte-weighted BPB on the 82 unmasked Clean-82 excerpts.
# These targets are for the chart only. The code calibration uses the original 200 documents.
CODE_HARD_BPB = {
    "Kimi K3.1 Pro": 0.32191822,
    "DeepSeek V4.1 Flash (1017)": 0.36686295,
    "Kimi K2.6": 0.39012083,
    "GLM-5.3": 0.39375753,
    "GLM-5.3 Flash": 0.39557477,
    "Nemotron 3 Ultra Base": 0.40223731,
    "Qwen3.8-27B": 0.41784289,
    "Inkling 2 Mini": 0.425108,
    "Nemotron 3 Super Base": 0.44698582,
    "Nemotron 3.5 Lightning": 0.52126855
}


def render_code_hard_chart(data):
    labs = {r["name"]: r["lab"] for r in data["meta"]["honest"]["general"]["tinker"]["rows"]}
    assert labs.keys() == CODE_HARD_BPB.keys()
    scores = {m["name"]: x_code(m) for m in data["models"] if m["name"] in labs}
    result, _ = leave_lab_out(lambda lab: scores, CODE_HARD_BPB, labs)
    rows = sorted(result["rows"], key=lambda row: -row["measured"])
    covered = sum(r["interval"][0] <= r["measured"] <= r["interval"][1] for r in rows)
    return f"""    <div class="prose">
      <p><b>Open-weight models (Frontier Code).</b> We compared ANPI v3 with Tinker’s measured BPB on 82 Code‑Hard excerpts. Holding out one lab at a time gave a mean absolute percentage error of {result['mape']:.2f}%. The 95% prediction intervals covered {covered} of {len(rows)} measured losses.</p>
    </div>
    <div class="chart"><svg id="codeHardChart" role="img" aria-label="Code-Hard measured and lab-held-out bits per byte with 95% prediction intervals" viewBox="0 0 760 360"></svg></div>
    <p class="cap">Filled dots show measured bits per byte. Open diamonds show ANPI estimates with the model’s entire lab held out. Whiskers show 95% prediction intervals.</p>
    <script>
      document.addEventListener("DOMContentLoaded", () => {{
        renderLossChart("codeHardChart", {json.dumps(rows)}, {{step: 0.05, openWeight: true}});
      }});
    </script>
"""


def render_html(data):
    m = data["meta"]
    h = m["honest"]
    oai, ant = m["code_scales"]
    elie, tinker = h["general"]["elie"], h["general"]["tinker"]
    lo, hi = sorted((elie["mape"], tinker["mape"]))
    page = v2p.render_template(
        {
            "ICON": '<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 32 32%22%3E%3Crect width=%2232%22 height=%2232%22 rx=%226%22 fill=%22%23232627%22/%3E%3Cpath d=%22M6 25L15 6H17L26 25H22L20 20H12L10 25ZM13.3 17H18.7L16 10Z%22 fill=%22%23fff%22 fill-rule=%22evenodd%22/%3E%3C/svg%3E"/>\n',
            "VERSION": "v3",
            "V2_ACTIVE": "",
            "V3_ACTIVE": ' class="active" aria-current="page"',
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
                f"on {elie['n']} Elie models (down from {elie['matched_v2_mape']:.2f}% in v2) and "
                f"{tinker['mape']:.2f}% on the {tinker['n']} Tinker models plotted below "
                f"(v2 scored {tinker['matched_v2_mape']:.2f}% on the same corpus). "
                "We exclude the test lab from both score standardization and the BPB fit. "
                "These are cross-validation results on known models."
            ),
            "DOCS": "582 documents from November and December 2026. Score up to 5,514 of the 5,820 blank predictions.",
            "BANK": (
                "Code contributes 20% of the five-domain cloze score. Combine the two code accuracies with fixed "
                "weights of 694 and 820 blanks even when responses are missing. The 82 new excerpts come from "
                "67 commits (22 excerpts from November and 60 from December). The replay accepts a saved reasoning "
                "count of zero, with a one-token allowance for Step 5. Some collectors also recorded missing telemetry as zero. "
                f"{m['n_hard_complete']} of {m['n_models']} models completed all 82 excerpts "
                f"({100 * m['n_hard_complete'] / m['n_models']:.1f}%). {m['n_complete']} completed all 582 documents. "
                "The General score uses v2 cloze values for two reference models without Code-Hard data, "
                "Inkling and Ripple 65B Base. Neither appears in the v3 validation cohorts."
            ),
            "UNCERTAINTY": (
                f"We estimate cross-lab scatter separately for Code and General from {h['sigma_x_n']} "
                f"lab-held-out comparisons across {h['n_distinct']} distinct open models. Code uses code bits per byte "
                "and General uses overall bits per byte. The 95% intervals are approximate and coverage on new labs may differ."
            ),
            "BLOCKED": "m.n_missing_v2",
            "HARD_NOTE": (
                'm.n_hard_ok < 82 ? `Code-Hard excludes ${82 - m.n_hard_ok} of 82 excerpts.` : "",\n      '
            ),
            "READING": "Small score gaps are uncertain, especially when comparing different labs.",
            "THEME_JS": (ROOT / "docs/theme.js").read_text().rstrip(),
            "SERVED_LIMIT": "The tests measure the served model. Post-training can affect both cloze and continuation answers.",
            "DATA": json.dumps(data, ensure_ascii=False),
        }
    )
    page = page.replace(
        "on the 1,000-document corpus.",
        "on 1,060 documents. We added 60 Code-Hard excerpts to the original 1,000 documents "
        "and counted the 22 overlapping excerpts only once.",
    )
    after_published = '    <div id="publishedAccuracy"></div>\n'
    assert page.count(after_published) == 1
    return page.replace(after_published, after_published + render_code_hard_chart(data))


def main() -> None:
    data = build_data()
    page = render_html(data)
    OUT_JSON.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    OUT_V3.write_text(page, encoding="utf-8")
    OUT_IDX.write_text(page, encoding="utf-8")
    m = data["meta"]
    print(f"ANPI v3: {m['n_models']} models, {m['n_hard_accepted']} accepted Code-Hard responses")
    for scale in m["code_scales"]:
        print(
            f"{scale['label']} LOO: {scale['loo_mape']:.2f}% ({scale['loo_covered']}/{scale['n_anchors']} covered)"
        )
    for corpus, series in m["honest"]["general"].items():
        print(f"{corpus} General LOLO: {series['mape']:.2f}% on {series['n']} models")


if __name__ == "__main__":
    main()
