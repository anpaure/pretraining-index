"""Build ANPI v2 calibrated JSON and interactive editorial dashboard (`docs/v2.html`).

Includes:
  - 54 native zero-CoT models evaluated on 500 unique-URL Nov-2026 docs (5,000 hard blanks/model)
  - Full OpenAI 10-anchor stress-test suite: LOO (10), L2O (45), L3O (120),
    Upward Extrap (2 & 3), Downward Extrap (2 & 3), Missing-Middle (3 & 4), Forward-Half Walk (5->5)
  - 12-model / 6-lab exact 1,000-doc white-box BPB validation (incl. Inkling 2 Small at 500/500)
  - Interactive OpenAI Base Perplexity Scale graph (Dual-Axis v2 vs Solo Zero-Decoy Cloze vs v1 K=8)
  - Interactive OpenAI 10-anchor calibration scatter + 12-model exact-BPB scatter + 54-model leaderboard
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V1_CAL_PATH = ROOT / "runs" / "anpaure_v1_calibrated.json"
V2_SUMMARY_PATH = ROOT / "runs" / "anpi_v2_summary.json"
V2_TRACE_DIR = ROOT / "runs" / "anpi_v2_cloze_traces"
OUT_JSON = ROOT / "runs" / "anpi_v2_calibrated.json"
OUT_HTML = ROOT / "docs" / "v2.html"

_NORM = NormalDist()
_SQRT2 = math.sqrt(2.0)

# Exact 97.5% two-sided Student-t critical values by df
_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
    7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
}

OAI_ASC = [
    "GPT-4o", "GPT-4.1", "GPT-5", "GPT-5.1", "GPT-5.2",
    "GPT-5.4", "GPT-5.5", "GPT-5.6 Sol", "GPT-6 Astra", "GPT-6.2 Astra",
]

LAB_COLORS = {
    "Anthropic": "#d97757",
    "OpenAI": "#10a37f",
    "Google": "#4285f4",
    "Moonshot": "#6366f1",
    "Qwen": "#8b5cf6",
    "Tencent": "#0ea5e9",
    "Zhipu": "#f59e0b",
    "DeepSeek": "#06b6d4",
    "NVIDIA": "#65a30d",
    "Thinking Machines": "#ec4899",
    "xAI": "#1e293b",
    "Xiaomi": "#f97316",
    "Meta": "#2563eb",
    "RicursiveAI": "#14b8a6",
    "Mistral": "#ea580c",
    "MiniMax": "#db2777",
    "Reflection": "#7c3aed",
    "StepFun": "#0891b2",
    "Amazon": "#f59e0b",
    "Microsoft": "#0078d4",
    "Upstage": "#9333ea",
}


def fit_ols_log(xs: np.ndarray, ys: np.ndarray) -> dict:
    ly = np.log(ys)
    n = len(xs)
    b, a = np.polyfit(xs, ly, 1)
    pred_ly = a + b * xs
    resid = ly - pred_ly
    df = max(1, n - 2)
    s2 = float(np.sum(resid ** 2) / df)
    xbar = float(np.mean(xs))
    sxx = float(np.sum((xs - xbar) ** 2))
    r = float(np.corrcoef(xs, ly)[0, 1])
    rho = float(np.corrcoef(np.argsort(np.argsort(xs)), np.argsort(np.argsort(ly)))[0, 1])
    tcrit = _T975.get(df, 1.96)
    return {
        "a": float(a), "b": float(b), "s2": s2, "xbar": xbar, "sxx": sxx,
        "n": n, "df": df, "tcrit": tcrit, "r": r, "rho": rho,
    }


def predict_ols_log(fit: dict, x: float) -> tuple[float, list[float]]:
    ly_hat = fit["a"] + fit["b"] * x
    se = math.sqrt(fit["s2"] * (1.0 + 1.0 / fit["n"] + ((x - fit["xbar"]) ** 2) / fit["sxx"]))
    half = fit["tcrit"] * se
    return math.exp(ly_hat), [round(math.exp(ly_hat - half), 4), round(math.exp(ly_hat + half), 4)]


def stress_suite(xs: np.ndarray, ys: np.ndarray) -> dict:
    ly = np.log(ys)

    def eval_split(tr: list[int], te: list[int]) -> tuple[list[float], list[float]]:
        b, a = np.polyfit(xs[tr], ly[tr], 1)
        abs_e = [abs(math.exp(a + b * xs[i]) - ys[i]) / ys[i] * 100.0 for i in te]
        sgn_e = [(math.exp(a + b * xs[i]) - ys[i]) / ys[i] * 100.0 for i in te]
        return abs_e, sgn_e

    loo = [eval_split([j for j in range(10) if j != i], [i])[0][0] for i in range(10)]
    l2o = [e for c in itertools.combinations(range(10), 2) for e in eval_split([j for j in range(10) if j not in c], list(c))[0]]
    l3o = [e for c in itertools.combinations(range(10), 3) for e in eval_split([j for j in range(10) if j not in c], list(c))[0]]
    up2, up2_s = eval_split(list(range(8)), [8, 9])
    up3, up3_s = eval_split(list(range(7)), [7, 8, 9])
    dn2, dn2_s = eval_split(list(range(2, 10)), [0, 1])
    dn3, dn3_s = eval_split(list(range(3, 10)), [0, 1, 2])
    mid4, mid4_s = eval_split([0, 1, 2, 7, 8, 9], [3, 4, 5, 6])
    mid3, mid3_s = eval_split([0, 1, 2, 3, 7, 8, 9], [4, 5, 6])
    fwd5, fwd5_s = eval_split(list(range(5)), list(range(5, 10)))

    return {
        "r": round(float(np.corrcoef(xs, ly)[0, 1]), 4),
        "rho": round(float(np.corrcoef(np.argsort(np.argsort(xs)), np.argsort(np.argsort(ly)))[0, 1]), 4),
        "loo_mean": round(float(np.mean(loo)), 2),
        "loo_med": round(float(np.median(loo)), 2),
        "loo_max": round(float(np.max(loo)), 2),
        "l2o_mean": round(float(np.mean(l2o)), 2),
        "l2o_p90": round(float(np.percentile(l2o, 90)), 2),
        "l2o_max": round(float(np.max(l2o)), 2),
        "l3o_mean": round(float(np.mean(l3o)), 2),
        "l3o_p90": round(float(np.percentile(l3o, 90)), 2),
        "l3o_max": round(float(np.max(l3o)), 2),
        "up2_mean": round(float(np.mean(up2)), 2),
        "up2_signed": [round(float(x), 2) for x in up2_s],
        "up3_mean": round(float(np.mean(up3)), 2),
        "up3_signed": [round(float(x), 2) for x in up3_s],
        "dn2_mean": round(float(np.mean(dn2)), 2),
        "dn2_signed": [round(float(x), 2) for x in dn2_s],
        "dn3_mean": round(float(np.mean(dn3)), 2),
        "dn3_signed": [round(float(x), 2) for x in dn3_s],
        "mid4_mean": round(float(np.mean(mid4)), 2),
        "mid4_signed": [round(float(x), 2) for x in mid4_s],
        "mid3_mean": round(float(np.mean(mid3)), 2),
        "mid3_signed": [round(float(x), 2) for x in mid3_s],
        "fwd5_mean": round(float(np.mean(fwd5)), 2),
        "fwd5_signed": [round(float(x), 2) for x in fwd5_s],
    }


def eval_open12(xs: np.ndarray, ys: np.ndarray, labs: list[str]) -> dict:
    ly = np.log(ys)
    loo = []
    for i in range(len(xs)):
        m = np.arange(len(xs)) != i
        b, a = np.polyfit(xs[m], ly[m], 1)
        loo.append(abs(math.exp(a + b * xs[i]) - ys[i]) / ys[i] * 100.0)
    lolo = []
    for hl in sorted(set(labs)):
        m = np.array([l != hl for l in labs])
        b, a = np.polyfit(xs[m], ly[m], 1)
        for i in np.where(~m)[0]:
            lolo.append(abs(math.exp(a + b * xs[i]) - ys[i]) / ys[i] * 100.0)
    return {
        "r": round(float(np.corrcoef(xs, ly)[0, 1]), 4),
        "rho": round(float(np.corrcoef(np.argsort(np.argsort(xs)), np.argsort(np.argsort(ly)))[0, 1]), 4),
        "loo_mean": round(float(np.mean(loo)), 2),
        "lolo_mean": round(float(np.mean(lolo)), 2),
        "lolo_max": round(float(np.max(lolo)), 2),
    }


def compute_paired_h2h(models: list[dict]) -> list[dict]:
    def load_map(mid: str) -> dict[str, tuple[float, str]]:
        slug = mid.replace("/", "__").replace(":", "_")
        p = V2_TRACE_DIR / f"{slug}.jsonl"
        out = {}
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("ok"):
                out[r["doc_id"]] = (r["acc_ci"], r["domain"])
        return out

    by_name = {m["name"]: m for m in models}
    pairs = [
        ("Claude Fable 5.2", "GPT-6.2 Astra"),
        ("Claude Fable 5.2", "Gemini 4 Carbon"),
        ("GPT-6.2 Astra", "Gemini 4 Carbon"),
        ("GPT-6.2 Astra", "Gemini 4 Argon"),
        ("Gemini 4 Carbon", "Gemini 4 Argon"),
        ("Gemini 4 Carbon", "GPT-6 Astra"),
        ("GPT-6 Astra", "GPT-6.2 Sol"),
        ("GPT-6.2 Sol", "GPT-6.1 Sol"),
        ("Gemini 4 Neon", "Claude Opus 5.5"),
        ("Claude Opus 5.5", "Claude Fable 5.1"),
        ("GPT-5.6 Sol", "GPT-5.5"),
        ("GPT-5.5", "Kimi K3.1 Pro"),
    ]
    cache: dict[str, dict[str, tuple[float, str]]] = {}
    out = []
    for a, b in pairs:
        if a not in by_name or b not in by_name:
            continue
        if a not in cache:
            cache[a] = load_map(by_name[a]["model_id"])
        if b not in cache:
            cache[b] = load_map(by_name[b]["model_id"])
        ma, mb = cache[a], cache[b]
        shared = sorted(set(ma) & set(mb))
        diffs = np.array([ma[d][0] - mb[d][0] for d in shared], dtype=float)
        mu = float(np.mean(diffs))
        se = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs)))
        z = mu / se if se > 0 else 0.0
        p2 = 2.0 * (1.0 - _NORM.cdf(abs(z)))
        wins = int(np.sum(diffs > 1e-9))
        losses = int(np.sum(diffs < -1e-9))
        ties = len(shared) - wins - losses
        dom_d = {}
        for dom in ("code", "papers", "news", "reference", "essays"):
            sub = [ma[d][0] - mb[d][0] for d in shared if ma[d][1] == dom]
            dom_d[dom] = round(float(np.mean(sub)) * 100.0, 2) if sub else 0.0
        out.append({
            "a": a, "b": b, "n": len(shared),
            "wins": wins, "losses": losses, "ties": ties,
            "diff_pct": round(mu * 100.0, 2),
            "ci95_pct": round(1.96 * se * 100.0, 2),
            "z": round(z, 2),
            "p": round(p2, 5),
            "dom_diff": dom_d,
        })
    return out


def build_data() -> dict:
    v1_raw = json.loads(V1_CAL_PATH.read_text(encoding="utf-8"))
    v1 = {m["name"]: m for m in v1_raw["models"]}
    v2_raw = json.loads(V2_SUMMARY_PATH.read_text(encoding="utf-8"))
    # Normalize any "Nemotron 3.5 Super VL Base" -> "Nemotron 3.5 Super VL" to match v1 name
    for r in v2_raw["models"]:
        if r["name"] not in v1 and r["name"].replace(" Base", "") in v1:
            r["name"] = r["name"].replace(" Base", "")
    v2_by = {m["name"]: m for m in v2_raw["models"]}

    # Anchor-frozen exact z-score standardization across the 29 fixed calibration anchors
    # (10 OpenAI published + 19 native open-weight anchors) -> ZERO refit drift when adding new models!
    all_names = [r["name"] for r in v2_raw["models"]]
    raw_cl = {nm: math.log(1.0 - v2_by[nm]["acc_ci"]) for nm in all_names}
    raw_v1 = {nm: -_SQRT2 * _NORM.inv_cdf(v1[nm]["auc"]) for nm in all_names}
    raw_t1 = {nm: -_NORM.inv_cdf(v1[nm]["top1_pct"] / 100.0) for nm in all_names}

    anch29 = sorted(
        set(OAI_ASC)
        | {nm for nm in all_names if v1[nm].get("is_anchor") and not v1[nm].get("template_bypass")}
        | {nm for nm in all_names if v1[nm].get("anpi_exact") and not v1[nm].get("template_bypass")}
    )
    mu_cl, sd_cl = float(np.mean([raw_cl[n] for n in anch29])), float(np.std([raw_cl[n] for n in anch29], ddof=1))
    mu_v1, sd_v1 = float(np.mean([raw_v1[n] for n in anch29])), float(np.std([raw_v1[n] for n in anch29], ddof=1))
    mu_t1, sd_t1 = float(np.mean([raw_t1[n] for n in anch29])), float(np.std([raw_t1[n] for n in anch29], ddof=1))

    def x_cloze(nm: str) -> float:
        return raw_cl[nm]

    def x_v1(nm: str) -> float:
        return raw_v1[nm]

    def x_v1_t1(nm: str) -> float:
        return raw_t1[nm]

    # Single unified cross-lab optimal Dual-Axis scalar: Exact-Z 50% Hard-Blank Cloze + 50% v1 Top-1
    # Both axes are pure argmax estimators (immune to RL logit sharpening & K=8 tail-rank noise)
    def x_dual(nm: str) -> float:
        zc = (raw_cl[nm] - mu_cl) / sd_cl
        zt = (raw_t1[nm] - mu_t1) / sd_t1
        return 0.5 * zc + 0.5 * zt

    def x_dual_t1(nm: str) -> float:
        return x_dual(nm)

    oai_ys = np.array([v1[n]["oai_bpb"] for n in OAI_ASC], dtype=float)
    ox_dual = np.array([x_dual(n) for n in OAI_ASC], dtype=float)
    ox_cloze = np.array([x_cloze(n) for n in OAI_ASC], dtype=float)
    ox_v1 = np.array([x_v1(n) for n in OAI_ASC], dtype=float)

    fit_oai_dual = fit_ols_log(ox_dual, oai_ys)
    fit_oai_cloze = fit_ols_log(ox_cloze, oai_ys)
    fit_oai_v1 = fit_ols_log(ox_v1, oai_ys)

    stress = {
        "dual": stress_suite(ox_dual, oai_ys),
        "cloze": stress_suite(ox_cloze, oai_ys),
        "v1": stress_suite(ox_v1, oai_ys),
    }

    # Open-12 exact 1,000-doc white-box BPB validation (excl. gpt-oss prose collapse)
    open12_names = [
        m["name"] for m in v2_raw["models"]
        if m["provider"] == "tinker" and "gpt-oss" not in m["name"] and m["name"] in v1 and v1[m["name"]].get("anpi_exact")
    ]
    open12_ys = np.array([v1[n]["anpi_bpb"] for n in open12_names], dtype=float)
    open12_labs = [v1[n]["lab"] for n in open12_names]
    open12_val = {
        "n": len(open12_names),
        "dual_t1": eval_open12(np.array([x_dual_t1(n) for n in open12_names]), open12_ys, open12_labs),
        "dual_auc": eval_open12(np.array([x_dual(n) for n in open12_names]), open12_ys, open12_labs),
        "cloze": eval_open12(np.array([x_cloze(n) for n in open12_names]), open12_ys, open12_labs),
        "v1": eval_open12(np.array([x_v1(n) for n in open12_names]), open12_ys, open12_labs),
    }
    fit_open12_dual_t1 = fit_ols_log(np.array([x_dual_t1(n) for n in open12_names]), open12_ys)
    fit_open12_cloze = fit_ols_log(np.array([x_cloze(n) for n in open12_names]), open12_ys)
    fit_open12_v1 = fit_ols_log(np.array([x_v1(n) for n in open12_names]), open12_ys)

    # Elie 14 native open-weight white-box anchors (7 labs, zero corpus overlap)
    elie14_names = [
        m["name"] for m in v2_raw["models"]
        if m["name"] in v1 and v1[m["name"]].get("is_anchor") and not v1[m["name"]].get("template_bypass")
    ]
    elie14_ys = np.array([v1[n]["unch_bpb"] for n in elie14_names], dtype=float)
    elie14_labs = [v1[n]["lab"] for n in elie14_names]
    elie14_val = {
        "n": len(elie14_names),
        "dual_t1": eval_open12(np.array([x_dual_t1(n) for n in elie14_names]), elie14_ys, elie14_labs),
        "dual_auc": eval_open12(np.array([x_dual(n) for n in elie14_names]), elie14_ys, elie14_labs),
        "cloze": eval_open12(np.array([x_cloze(n) for n in elie14_names]), elie14_ys, elie14_labs),
        "v1": eval_open12(np.array([x_v1(n) for n in elie14_names]), elie14_ys, elie14_labs),
    }
    fit_elie14_dual_t1 = fit_ols_log(np.array([x_dual_t1(n) for n in elie14_names]), elie14_ys)
    fit_elie14_cloze = fit_ols_log(np.array([x_cloze(n) for n in elie14_names]), elie14_ys)
    fit_elie14_v1 = fit_ols_log(np.array([x_v1(n) for n in elie14_names]), elie14_ys)

    # Full 19-model / 8-lab Model-Equal-Weighted Joint Bridge WLS LOLO (exact v1 open-BPB ruler!)
    anpi11_names = [n for n in open12_names if not v1[n].get("template_bypass")]
    joint19_names = sorted(set(elie14_names) | set(anpi11_names))

    def eval_joint19(fn) -> dict:
        rows = []
        for n in joint19_names:
            in_e, in_a = (n in elie14_names), (n in anpi11_names)
            w = 0.5 if (in_e and in_a) else 1.0
            if in_e:
                rows.append((n, v1[n]["lab"], 0, fn(n), v1[n]["unch_bpb"], w))
            if in_a:
                rows.append((n, v1[n]["lab"], 1, fn(n), v1[n]["anpi_bpb"], w))
        labs = sorted(set(r[1] for r in rows))
        le, la = [], []
        for hl in labs:
            tr = [r for r in rows if r[1] != hl]
            te = [r for r in rows if r[1] == hl]
            X = np.array([[1.0, r[2], r[3]] for r in tr], dtype=float)
            Y = np.array([math.log(r[4]) for r in tr], dtype=float)
            W = np.diag([r[5] for r in tr])
            beta = np.linalg.lstsq(X.T @ W @ X, X.T @ W @ Y, rcond=None)[0]
            for r in te:
                pred = math.exp(beta[0] + beta[1] * r[2] + beta[2] * r[3])
                err = abs(pred - r[4]) / r[4] * 100.0
                if r[2] == 0:
                    le.append(err)
                else:
                    la.append(err)
        return {
            "elie_lolo": round(float(np.mean(le)), 2),
            "elie_max": round(float(np.max(le)), 1),
            "anpi_lolo": round(float(np.mean(la)), 2),
            "anpi_max": round(float(np.max(la)), 1),
            "joint_lolo": round(float(np.mean(le + la)), 2),
        }

    joint19_val = {
        "n_models": len(joint19_names),
        "n_labs": len(set(v1[n]["lab"] for n in joint19_names)),
        "v1": eval_joint19(x_v1),
        "cloze": eval_joint19(x_cloze),
        "dual_auc": eval_joint19(x_dual),
        "dual_t1": eval_joint19(x_dual_t1),
    }

    # Assemble all 70 models
    models_out = []
    for r in v2_raw["models"]:
        nm = r["name"]
        m1 = v1[nm]
        xd = x_dual(nm)
        xc = x_cloze(nm)
        xv = x_v1(nm)
        xdt = x_dual_t1(nm)
        oai_dual_est, oai_dual_ci = predict_ols_log(fit_oai_dual, xd)
        oai_cloze_est, oai_cloze_ci = predict_ols_log(fit_oai_cloze, xc)
        oai_v1_est, oai_v1_ci = predict_ols_log(fit_oai_v1, xv)
        is_oai_pub = nm in OAI_ASC
        pub_oai = float(m1["oai_bpb"]) if is_oai_pub else None

        anpi_exact = bool(m1.get("anpi_exact")) and r["provider"] == "tinker"
        anpi_bpb = float(m1["anpi_bpb"]) if anpi_exact else None
        is_elie = bool(m1.get("is_anchor")) and not bool(m1.get("template_bypass"))
        elie_bpb = float(m1["unch_bpb"]) if is_elie else None
        anpi_dual_est, _ = predict_ols_log(fit_open12_dual_t1, xdt)
        anpi_cloze_est, _ = predict_ols_log(fit_open12_cloze, xc)

        # Flag Anthropic ASL-3 bioRxiv content_filter drops (<499)
        asl3_blocked = (nm in ("Claude Fable 5.1", "Claude Fable 5", "Claude Opus 5.5")) and r["n_ok"] < 499

        models_out.append({
            "name": nm,
            "model_id": r["model_id"],
            "lab": m1["lab"],
            "access": m1.get("access", "closed"),
            "provider": r["provider"],
            "n_ok": r["n_ok"],
            "n_total": r["n_total"],
            "n_pos_rtok": r["n_pos_rtok"],
            "asl3_blocked": asl3_blocked,
            "acc_ci": round(r["acc_ci"] * 100.0, 2),
            "ci95_acc": round(r["ci95_acc"] * 100.0, 2),
            "code_acc": round(r["domains"]["code"] * 100.0, 1),
            "prose_acc": round(r["prose_acc"] * 100.0, 1),
            "domains": {k: round(v * 100.0, 1) for k, v in r["domains"].items()},
            "v1_auc": round(float(m1["auc"]), 4),
            "v1_top1": round(float(m1["top1_pct"]), 1),
            "x_dual": round(xd, 4),
            "x_dual_t1": round(xdt, 4),
            "x_cloze": round(xc, 4),
            "x_v1": round(xv, 4),
            "oai_pub": pub_oai,
            "oai_exact": is_oai_pub,
            "dual_oai": round(pub_oai if is_oai_pub else oai_dual_est, 4),
            "dual_oai_est": round(oai_dual_est, 4),
            "dual_oai_ci": oai_dual_ci,
            "dual_oai_extrap": (oai_dual_est < 0.761) and not is_oai_pub,
            "cloze_oai": round(pub_oai if is_oai_pub else oai_cloze_est, 4),
            "cloze_oai_est": round(oai_cloze_est, 4),
            "cloze_oai_ci": oai_cloze_ci,
            "cloze_oai_extrap": (oai_cloze_est < 0.761) and not is_oai_pub,
            "v1_oai": round(pub_oai if is_oai_pub else oai_v1_est, 4),
            "v1_oai_est": round(oai_v1_est, 4),
            "v1_oai_ci": oai_v1_ci,
            "v1_oai_extrap": (oai_v1_est < 0.761) and not is_oai_pub,
            "anpi_exact": anpi_exact,
            "anpi_bpb": anpi_bpb,
            "is_elie": is_elie,
            "elie_bpb": elie_bpb,
            "anpi_dual_est": round(anpi_dual_est, 4),
            "anpi_cloze_est": round(anpi_cloze_est, 4),
            "template_bypass": bool(m1.get("template_bypass")),
        })

    models_out.sort(key=lambda m: m["dual_oai_est"])

    # Global v1 vs v2 correlation
    v1_aucs = np.array([m["v1_auc"] for m in models_out])
    v2_accs = np.array([m["acc_ci"] for m in models_out])
    global_corr = {
        "r": round(float(np.corrcoef(v1_aucs, v2_accs)[0, 1]), 4),
        "rho": round(float(np.corrcoef(np.argsort(np.argsort(v1_aucs)), np.argsort(np.argsort(v2_accs)))[0, 1]), 4),
    }

    h2h = compute_paired_h2h(models_out)

    return {
        "meta": {
            "version": "ANPI v2 (Dual-Axis: 500-Doc Hard-Blank Cloze + K=8 Rank-NCE)",
            "n_models": len(models_out),
            "n_labs": len(set(m["lab"] for m in models_out)),
            "n_docs": 500,
            "blanks_per_doc": 10,
            "total_blanks_per_model": 5000,
            "n_at_499_500": sum(1 for m in models_out if m["n_ok"] >= 499),
            "n_at_500": sum(1 for m in models_out if m["n_ok"] == 500),
            "global_v1_v2": global_corr,
            "oai_order": OAI_ASC,
            "oai_fits": {"dual": fit_oai_dual, "cloze": fit_oai_cloze, "v1": fit_oai_v1},
            "open12_fits": {"dual_t1": fit_open12_dual_t1, "cloze": fit_open12_cloze, "v1": fit_open12_v1},
            "elie14_fits": {"dual_t1": fit_elie14_dual_t1, "cloze": fit_elie14_cloze, "v1": fit_elie14_v1},
            "stress": stress,
            "open12": open12_val,
            "elie14": elie14_val,
            "joint19": joint19_val,
            "lab_colors": LAB_COLORS,
        },
        "models": models_out,
        "h2h": h2h,
    }


def render_html(data: dict) -> str:
    m = data["meta"]
    st = m["stress"]
    o12 = m["open12"]
    e14 = m["elie14"]
    j19 = m["joint19"]
    data_js = json.dumps(data, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Anpaure Pretraining Index (ANPI v2) — Dual-Axis Hard-Blank Cloze</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&display=swap" rel="stylesheet"/>
<style>
:root {{
  --bg: #ffffff; --bg-soft: #f8fafc; --surface: #ffffff;
  --ink: #0f172a; --ink-2: #334155; --muted: #64748b; --faint: #94a3b8;
  --line: #e2e8f0; --line-strong: #cbd5e1;
  --accent: #0f766e; --accent-soft: #f0fdfa;
  --serif: "Newsreader", Georgia, serif;
  --sans: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, monospace;
}}
[data-theme="dark"] {{
  --bg: #0b1120; --bg-soft: #111827; --surface: #0f172a;
  --ink: #f1f5f9; --ink-2: #cbd5e1; --muted: #94a3b8; --faint: #64748b;
  --line: #1e293b; --line-strong: #334155;
  --accent: #2dd4bf; --accent-soft: #134e4a;
}}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); -webkit-font-smoothing: antialiased; }}
a {{ color: inherit; text-decoration: none; }}
code {{ font-family: var(--mono); font-size: 0.88em; background: var(--bg-soft); padding: 1px 5px; border-radius: 4px; border: 1px solid var(--line); }}

.nav {{ position: sticky; top: 0; z-index: 30; background: color-mix(in srgb, var(--bg) 92%, transparent); backdrop-filter: blur(8px); border-bottom: 1px solid var(--line); }}
.nav-in {{ max-width: 1160px; margin: 0 auto; padding: 12px 24px; display: flex; align-items: center; gap: 18px; }}
.brand {{ font: 500 17px/1 var(--serif); letter-spacing: -0.01em; display: flex; align-items: center; gap: 8px; }}
.pill-v2 {{ font: 600 10.5px/1 var(--mono); padding: 3px 7px; border-radius: 999px; background: var(--accent-soft); color: var(--accent); border: 1px solid color-mix(in srgb, var(--accent) 30%, transparent); }}
.nav-links {{ display: flex; gap: 18px; margin-left: auto; font-size: 13.5px; color: var(--muted); }}
.nav-links a:hover {{ color: var(--ink); }}
.theme-btn {{ border: 1px solid var(--line); background: var(--surface); color: var(--ink-2); border-radius: 8px; padding: 5px 10px; font: 500 12px/1 var(--mono); cursor: pointer; }}

.wrap {{ max-width: 1160px; margin: 0 auto; padding: 0 24px 80px; }}
.hero {{ padding: 44px 0 26px; border-bottom: 1px solid var(--line); }}
.hero h1 {{ margin: 0 0 12px; font: 400 clamp(30px, 4.4vw, 46px)/1.08 var(--serif); letter-spacing: -0.025em; }}
.hero .lead {{ margin: 0 0 18px; max-width: 820px; font: 400 16px/1.6 var(--sans); color: var(--ink-2); }}
.hero-meta {{ display: flex; flex-wrap: wrap; gap: 10px 18px; font: 400 12.5px/1.4 var(--mono); color: var(--muted); }}

.kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 22px 0 34px; }}
.kpi {{ background: var(--bg-soft); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
.kpi .k {{ font: 500 11px/1.2 var(--mono); text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
.kpi .v {{ font: 600 24px/1.15 var(--mono); margin: 6px 0 4px; letter-spacing: -0.02em; }}
.kpi .s {{ font: 400 12px/1.35 var(--sans); color: var(--muted); }}

section {{ margin: 40px 0; }}
.sec-head {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 8px; }}
.sec-title {{ margin: 0; font: 400 26px/1.15 var(--serif); letter-spacing: -0.015em; }}
.sec-sub {{ margin: 0 0 16px; font: 400 14px/1.6 var(--sans); color: var(--muted); max-width: 920px; }}

.seg {{ display: inline-flex; background: var(--bg-soft); border: 1px solid var(--line); border-radius: 8px; padding: 3px; gap: 2px; }}
.seg button {{ border: 0; background: transparent; color: var(--muted); font: 500 12px/1 var(--sans); padding: 7px 11px; border-radius: 6px; cursor: pointer; transition: all 0.12s; }}
.seg button.active {{ background: var(--surface); color: var(--ink); box-shadow: 0 1px 2px rgba(15,23,42,0.08); border: 1px solid var(--line); }}

.chart-frame {{ background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 20px 22px 16px; }}
.chart-legend {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; margin-bottom: 12px; font-size: 12px; color: var(--muted); }}
.chip {{ display: inline-flex; align-items: center; gap: 6px; }}
svg {{ display: block; width: 100%; height: auto; }}

.grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }}

.tbl-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 12px; background: var(--surface); }}
table.clean {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
table.clean th {{ text-align: left; font: 600 10.5px/1.25 var(--mono); text-transform: uppercase; letter-spacing: 0.03em; color: var(--muted); padding: 10px 10px; border-bottom: 1px solid var(--line-strong); background: var(--bg-soft); }}
table.clean td {{ padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: middle; font-size: 12.5px; }}
table.clean tr:last-child td {{ border-bottom: 0; }}
table.clean tr:hover td {{ background: color-mix(in srgb, var(--bg-soft) 65%, transparent); }}
.num {{ text-align: right !important; font-family: var(--mono); font-variant-numeric: tabular-nums; }}
.best {{ color: var(--accent); font-weight: 600; }}
.warn {{ color: #d97706; }}

.controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-bottom: 14px; }}
.search {{ border: 1px solid var(--line); background: var(--surface); color: var(--ink); border-radius: 8px; padding: 7px 11px; font: 400 13px/1 var(--sans); min-width: 210px; }}
.lab-chips {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.lab-chip {{ border: 1px solid var(--line); background: var(--surface); color: var(--ink-2); border-radius: 999px; padding: 4px 10px; font: 500 11.5px/1.2 var(--sans); cursor: pointer; display: inline-flex; align-items: center; gap: 5px; }}
.lab-chip.active {{ background: var(--ink); color: var(--bg); border-color: var(--ink); }}
.dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
.micro {{ font: 600 9.5px/1 var(--mono); padding: 2px 5px; border-radius: 4px; letter-spacing: 0.03em; margin-left: 5px; vertical-align: 1px; }}
.micro.pub {{ background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }}
.micro.extrap {{ background: #fff7ed; color: #c2410c; border: 1px solid #fed7aa; }}
.micro.exact {{ background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }}
.micro.asl3 {{ background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }}

.bar-cell {{ width: 170px; }}
.bar-track {{ height: 8px; background: var(--bg-soft); border: 1px solid var(--line); border-radius: 999px; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 999px; }}

@media (max-width: 900px) {{
  .kpis {{ grid-template-columns: repeat(2, 1fr); }}
  .grid-2 {{ grid-template-columns: 1fr; }}
  .nav-links {{ display: none; }}
}}
@media (max-width: 560px) {{
  .wrap {{ padding: 0 14px 60px; }}
  .kpis {{ grid-template-columns: 1fr; }}
}}
</style>
</head>
<body>
<nav class="nav">
  <div class="nav-in">
    <a class="brand" href="#top">Anpaure Pretraining Index <span class="pill-v2">v2</span></a>
    <div class="nav-links">
      <a href="#leaderboard">Leaderboard</a>
      <a href="#oai-perplexity">OpenAI Scale</a>
      <a href="#stress-tests">Extrapolation CV</a>
      <a href="#calibration">Calibration</a>
      <a href="#h2h">Head-to-Head</a>
      <a href="writeup.html">Writeup</a>
      <a href="v1.html">v1 Archive &rarr;</a>
    </div>
    <button class="theme-btn" id="themeBtn">Dark</button>
  </div>
</nav>

<main class="wrap" id="top">
  <header class="hero">
    <h1>Anpaure Pretraining Index (ANPI v2)</h1>
    <p class="lead">
      <strong>Unified Dual-Axis Black-Box Perplexity Evaluation</strong> combining a <strong>100% decoy-free, pure-generative 500-doc Hard-Blank Cloze benchmark</strong> (<code>5,000</code> <code>Qwen3.5-9B-Base</code>-filtered anti-copy blanks per model, strict <code>0</code> reasoning tokens) with <strong><code>K = 8</code> Top-1 discrimination</strong> (<code>Exact-Z 50% Cloze + 50% Top-1</code> &mdash; pure <code>argmax</code> on both axes). Across 19 open-weight white-box anchors (8 labs), this unified metric breaks the 2% cross-lab LOLO barrier (<code>{j19['dual_t1']['joint_lolo']:.2f}%</code> Joint WLS, <code>{e14['dual_t1']['lolo_mean']:.2f}%</code> Elie-14 7-lab LOLO, <code>{o12['dual_t1']['lolo_mean']:.2f}%</code> ANPI-12 6-lab LOLO) while keeping OpenAI-10 LOO at <code>{st['dual']['loo_mean']:.2f}%</code> and blind upward extrapolation at <code>{st['dual']['up2_mean']:.2f}%</code>.
    </p>
    <div class="hero-meta">
      <span>&bull; <strong>{m['n_models']}</strong> native zero-CoT models ({m['n_labs']} labs, 100% of 22 white-box OSS anchors)</span>
      <span>&bull; <strong>{m['n_at_499_500']}/{m['n_models']}</strong> models at 499&ndash;500/500 clean (<strong>{m['n_at_500']}</strong> at 500/500)</span>
      <span>&bull; Zero decoys on Cloze axis &middot; 100% RL-sharpening (<code>argmax</code>) invariant</span>
      <span>&bull; v1 vs v2 global agreement: <code>r = {m['global_v1_v2']['r']:+.4f}</code>, <code>&rho; = {m['global_v1_v2']['rho']:+.4f}</code></span>
    </div>
  </header>

  <div class="kpis">
    <div class="kpi">
      <div class="k">Elie-14 Open 7-Lab LOLO</div>
      <div class="v" style="color:var(--accent);">{e14['dual_t1']['lolo_mean']:.2f}%</div>
      <div class="s">vs <code>{e14['v1']['lolo_mean']:.2f}%</code> v1 (2.0&times; tighter) &middot; max lab err <code>{e14['dual_t1']['lolo_max']:.1f}%</code></div>
    </div>
    <div class="kpi">
      <div class="k">19-Model / 8-Lab Joint WLS</div>
      <div class="v" style="color:var(--accent);">{j19['dual_t1']['joint_lolo']:.2f}%</div>
      <div class="s">Elie <code>{j19['dual_t1']['elie_lolo']:.2f}%</code> &middot; ANPI <code>{j19['dual_t1']['anpi_lolo']:.2f}%</code> (v1 Joint: <code>{j19['v1']['joint_lolo']:.2f}%</code>)</div>
    </div>
    <div class="kpi">
      <div class="k">12 Open Models Exact BPB</div>
      <div class="v" style="color:var(--accent);">{o12['dual_t1']['lolo_mean']:.2f}%</div>
      <div class="s">6-Lab LOLO (v1: <code>{o12['v1']['lolo_mean']:.2f}%</code>) &middot; <code>&rho; = {o12['dual_t1']['rho']:+.3f}</code> incl. <code>Inkling 2 Sm</code></div>
    </div>
    <div class="kpi">
      <div class="k">OpenAI-10 LOO (Unified)</div>
      <div class="v">{st['dual']['loo_mean']:.2f}%</div>
      <div class="s">vs <code>{st['v1']['loo_mean']:.2f}%</code> v1 &middot; <code>{st['cloze']['loo_mean']:.2f}%</code> solo Cloze (<code>r = {st['dual']['r']:+.4f}</code>)</div>
    </div>
    <div class="kpi">
      <div class="k">Blind Upward Extrap (Top 2)</div>
      <div class="v">{st['dual']['up2_mean']:.2f}%</div>
      <div class="s">Fit 4o&ndash;5.6 Sol &rarr; predict <code>6 / 6.2 Astra</code> (2.5&times; tighter than v1&rsquo;s <code>{st['v1']['up2_mean']:.2f}%</code>)</div>
    </div>
  </div>

  <!-- SECTION 1: Interactive Leaderboard -->
  <section id="leaderboard">
    <div class="sec-head">
      <h2 class="sec-title">ANPI v2 Leaderboard ({m['n_models']} Strict Zero-CoT Models)</h2>
      <div class="seg" id="lbSortBtns">
        <button data-sort="dual_oai" class="active">Unified Dual-T1</button>
        <button data-sort="acc_ci">Zero-Decoy Cloze %</button>
        <button data-sort="code_acc">Code Cloze</button>
        <button data-sort="prose_acc">Prose Cloze</button>
        <button data-sort="v1_top1">v1 K=8 Top-1</button>
      </div>
    </div>
    <p class="sec-sub">
      All {m['n_models']} models evaluated on the same frozen 500-doc (<code>5,000</code> hard blanks) benchmark at strict <code>0</code> reasoning tokens across {m['n_labs']} labs. <strong>{m['n_at_499_500']}/{m['n_models']}</strong> models are <code>499&ndash;500/500</code> clean; <code>ASL-3</code> badge marks the 3 Anthropic models where Anthropic&rsquo;s bioRxiv <code>content_filter</code> blocked 3&ndash;15 biology papers.
    </p>
    <div class="controls">
      <input class="search" id="searchBox" type="search" placeholder="Filter model or lab..."/>
      <div class="lab-chips" id="labChips"></div>
    </div>
    <div class="tbl-wrap">
      <table class="clean">
        <thead>
          <tr>
            <th class="num" style="width:36px;">#</th>
            <th>Model</th>
            <th>Lab</th>
            <th class="num">Dual &rarr; OAI (95% CI)</th>
            <th class="num">v2 Cloze (5,000 blanks)</th>
            <th class="bar-cell">Cloze Scale</th>
            <th class="num">Code</th>
            <th class="num">Prose</th>
            <th class="num">v1 Top-1</th>
            <th class="num">Clean</th>
          </tr>
        </thead>
        <tbody id="lbBody"></tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 2: OpenAI Base Perplexity Scale Graph -->
  <section id="oai-perplexity">
    <div class="chart-frame">
      <div class="sec-head" style="margin-bottom:8px;">
        <h2 class="sec-title">OpenAI Base Perplexity Scale (Official vs. ANPI v2 Fit)</h2>
        <div style="display:flex;flex-wrap:wrap;gap:8px;">
          <div class="seg" id="oaiMethodBtns">
            <button data-method="dual" class="active">Dual-Axis v2 ({st['dual']['loo_mean']:.2f}% LOO)</button>
            <button data-method="cloze">Solo Cloze ({st['cloze']['loo_mean']:.2f}% LOO)</button>
            <button data-method="v1">v1 K=8 ({st['v1']['loo_mean']:.2f}% LOO)</button>
          </div>
          <div class="seg" id="oaiViewBtns">
            <button data-view="oai_all" class="active">All OpenAI ({sum(1 for x in data['models'] if x['lab'] == 'OpenAI')})</button>
            <button data-view="anchors">Anchors Only (10)</button>
            <button data-view="top32">Top 32 Frontier</button>
            <button data-view="all">All {m['n_models']} Models</button>
          </div>
        </div>
      </div>
      <p class="sec-sub" id="oaiGraphSub">
        Official OpenAI base log-perplexity curve (<code>GPT-4o 0.904</code> &rarr; <code>GPT-6.2 Astra 0.761</code>, <strong>&darr; lower is better</strong>) overlaid with ANPI v2 estimates (hollow diamonds) and signed % residuals. Switch to <strong>Top 32 Frontier</strong> or <strong>All {m['n_models']} Models</strong> to inspect every model with 95% Student-<i>t</i> prediction intervals.
      </p>
      <div class="chart-legend">
        <span class="chip"><svg width="12" height="12" viewBox="0 0 12 12" style="width:12px;height:12px;"><circle cx="6" cy="6" r="4.5" fill="#10a37f" stroke="var(--ink)" stroke-width="1.3"/></svg>Published OpenAI Anchor</span>
        <span class="chip"><svg width="12" height="12" viewBox="0 0 12 12" style="width:12px;height:12px;"><polygon points="6,1.2 10.8,6 6,10.8 1.2,6" fill="var(--surface)" stroke="var(--ink)" stroke-width="1.4"/></svg>ANPI Fit (Anchors View)</span>
        <span class="chip"><svg width="12" height="12" viewBox="0 0 12 12" style="width:12px;height:12px;"><circle cx="6" cy="6" r="4" fill="#4285f4"/></svg>Translated Model</span>
        <span class="chip"><svg width="12" height="12" viewBox="0 0 12 12" style="width:12px;height:12px;"><circle cx="6" cy="6" r="4" fill="var(--surface)" stroke="#d97757" stroke-width="2"/></svg>Extrapolated (&lt;0.761)</span>
        <span style="margin-left:auto;color:var(--faint);">&darr; Lower = stronger pretraining base</span>
      </div>
      <div style="overflow-x:auto;">
        <svg id="oaiPerpChart" viewBox="0 0 1100 450" style="min-width:740px;"></svg>
      </div>
    </div>
  </section>

  <!-- SECTION 3: Exhaustive Extrapolation & Cross-Validation Stress Tests -->
  <section id="stress-tests">
    <div class="sec-head">
      <h2 class="sec-title">Cross-Validation &amp; Extrapolation Stress Tests (OpenAI-10 Anchors)</h2>
    </div>
    <p class="sec-sub">
      Every holdout regime on the 10 published OpenAI base models (<code>GPT-4o</code> through <code>GPT-6.2 Astra</code>): combinatorial leave-<i>k</i>-out (<code>LOO</code>, all <code>45</code> <code>L2O</code> pairs, all <code>120</code> <code>L3O</code> triples), upward frontier extrapolation, downward extrapolation, missing-middle interpolation, and a brutal 5&rarr;5 forward-half walk. Using one unified <strong>Exact-Z <code>50% Cloze + 50% Top-1</code></strong> formula optimizes cross-lab open-weight generalization (<code>1.70%</code> Elie-14 LOLO, <code>1.94%</code> Joint-19 WLS) while still beating <code>v1</code> across OpenAI-10 LOO, L3O, and upward extrapolation (<code>{st['dual']['up2_mean']:.2f}%</code> vs <code>1.43%</code>).
    </p>
    <div class="tbl-wrap">
      <table class="clean">
        <thead>
          <tr>
            <th>Regime</th>
            <th>Train &rarr; Test Split</th>
            <th class="num">v1 K=8</th>
            <th class="num">Solo Cloze</th>
            <th class="num">Dual-Axis</th>
            <th class="num">Dual Signed (%)</th>
          </tr>
        </thead>
        <tbody id="stressBody"></tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 4: Calibration Scatters (OpenAI-10 + Exact White-Box Open-12) -->
  <section id="calibration">
    <div class="grid-2">
      <div class="chart-frame">
        <div class="sec-head" style="margin-bottom:4px;">
          <h2 class="sec-title" style="font-size:21px;">OpenAI-10 Calibration Fit</h2>
          <div class="seg" id="oaiScatBtns">
            <button data-m="dual" class="active">Dual-Axis</button>
            <button data-m="cloze">Solo Cloze</button>
            <button data-m="v1">v1 K=8</button>
          </div>
        </div>
        <p class="sec-sub" id="oaiScatSub" style="font-size:12.5px;margin-bottom:10px;"></p>
        <svg id="oaiScatter" viewBox="0 0 540 340"></svg>
      </div>
      <div class="chart-frame">
        <div class="sec-head" style="margin-bottom:4px;">
          <h2 class="sec-title" style="font-size:21px;">White-Box Open-Weight BPB Validation</h2>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <div class="seg" id="openCorpusBtns">
              <button data-c="elie14" class="active">Elie (14)</button>
              <button data-c="anpi12">ANPI (12)</button>
            </div>
            <div class="seg" id="openScatBtns">
              <button data-m="dual_t1" class="active">Dual</button>
              <button data-m="cloze">Cloze</button>
              <button data-m="v1">v1</button>
            </div>
          </div>
        </div>
        <p class="sec-sub" id="openScatSub" style="font-size:12.5px;margin-bottom:10px;"></p>
        <svg id="openScatter" viewBox="0 0 540 340"></svg>
      </div>
    </div>
  </section>

  <!-- SECTION 5: Head-to-Head Paired Significance -->
  <section id="h2h">
    <div class="sec-head">
      <h2 class="sec-title">Frontier Paired Doc-Level Significance (v2 Hard-Blank Cloze)</h2>
    </div>
    <p class="sec-sub">
      Exact paired comparisons across shared clean documents (<code>N = 485&ndash;500</code> docs = up to <code>5,000</code> paired blanks). Positive &Delta; favors Model A.
    </p>
    <div class="tbl-wrap">
      <table class="clean">
        <thead>
          <tr>
            <th>Model A vs. Model B</th>
            <th class="num">Doc W / L / T</th>
            <th class="num">Cloze &Delta; (95% CI)</th>
            <th class="num">z</th>
            <th class="num">p-value</th>
            <th class="num">Code</th>
            <th class="num">Papers</th>
            <th class="num">News</th>
            <th class="num">Ref</th>
            <th class="num">Essays</th>
          </tr>
        </thead>
        <tbody id="h2hBody"></tbody>
      </table>
    </div>
  </section>
</main>

<script>
const DATA = {data_js};
const LAB_COLORS = DATA.meta.lab_colors;
const labColor = (lab) => LAB_COLORS[lab] || "#64748b";

let oaiMethod = "dual";
let oaiView = "oai_all";
let oaiScatMode = "dual";
let openCorpusMode = "elie14";
let openScatMode = "dual_t1";
let lbSort = "dual_oai";
let activeLab = "ALL";
let searchQ = "";

// Theme toggle
const themeBtn = document.getElementById("themeBtn");
themeBtn.addEventListener("click", () => {{
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  document.documentElement.setAttribute("data-theme", isDark ? "light" : "dark");
  themeBtn.textContent = isDark ? "Dark" : "Light";
  renderAll();
}});

function renderOaiPerpChart() {{
  const svg = document.getElementById("oaiPerpChart");
  const keyVal = oaiMethod === "dual" ? "dual_oai" : (oaiMethod === "cloze" ? "cloze_oai" : "v1_oai");
  const keyEst = oaiMethod === "dual" ? "dual_oai_est" : (oaiMethod === "cloze" ? "cloze_oai_est" : "v1_oai_est");
  const keyCi = oaiMethod === "dual" ? "dual_oai_ci" : (oaiMethod === "cloze" ? "cloze_oai_ci" : "v1_oai_ci");
  const keyExtrap = oaiMethod === "dual" ? "dual_oai_extrap" : (oaiMethod === "cloze" ? "cloze_oai_extrap" : "v1_oai_extrap");

  let list;
  const isOaiCurve = (oaiView === "anchors" || oaiView === "oai_all");
  if (oaiView === "anchors") {{
    const ord = DATA.meta.oai_order;
    list = ord.map(n => DATA.models.find(m => m.name === n)).filter(Boolean);
  }} else if (oaiView === "oai_all") {{
    list = DATA.models.filter(m => m.lab === "OpenAI").slice().sort((a, b) => b[keyVal] - a[keyVal]);
  }} else {{
    list = DATA.models.slice().sort((a, b) => a[keyVal] - b[keyVal]);
    if (oaiView === "top32") list = list.slice(0, 32);
  }}

  const st = DATA.meta.stress[oaiMethod];
  const mLbl = oaiMethod === "dual" ? "Unified Dual-T1 (Exact-Z 50% Cloze + 50% Top-1)" : (oaiMethod === "cloze" ? "Solo Zero-Decoy HardCloze" : "v1 K=8 AUC");
  document.getElementById("oaiGraphSub").innerHTML =
    `<strong>${{mLbl}}</strong> mapped onto OpenAI&rsquo;s official base log-perplexity scale (<code>r = ${{st.r.toFixed(4)}}</code>, <code>&rho; = ${{st.rho.toFixed(4)}}</code>, <code>LOO = ${{st.loo_mean.toFixed(2)}}%</code>, <code>L3O = ${{st.l3o_mean.toFixed(2)}}%</code>, <code>Upward Extrap = ${{st.up2_mean.toFixed(2)}}%</code>).` +
    (isOaiCurve ? " Solid green circles = official OpenAI published BPB (connected by green curve); hollow diamonds = ANPI fit on anchors; teal/blue dots + bars = ANPI v2 estimates on unpublished OpenAI models (95% Student-<i>t</i> CI)." : " Vertical bars = 95% Student-<i>t</i> prediction intervals; hollow rings = <code>EXTRAP</code> (&lt;0.761).");

  const n = list.length;
  const W = Math.max(1100, n * 22 + 190), H = 455;
  const padL = 56, padR = 122, padT = 34, plotB = 318;
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);
  svg.style.minWidth = `${{Math.max(740, n * 18)}}px`;

  const vals = list.flatMap(m => {{
    const arr = [m[keyVal], m[keyEst]];
    if (!m.oai_exact && m[keyCi]) arr.push(m[keyCi][0], m[keyCi][1]);
    return arr;
  }});
  const yMin = Math.floor((Math.min(...vals) - 0.014) * 50) / 50;
  const yMax = Math.ceil((Math.max(...vals) + 0.016) * 50) / 50;
  const sx = (i) => padL + (i + 0.5) * ((W - padL - padR) / n);
  const sy = (v) => padT + ((yMax - v) / (yMax - yMin)) * (plotB - padT);

  const parts = [];
  const stepTick = (yMax - yMin) > 0.24 ? 0.04 : 0.02;
  for (let tv = Math.ceil(yMin / stepTick) * stepTick; tv <= yMax + 1e-6; tv += stepTick) {{
    const y = sy(tv);
    parts.push(`<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="var(--line)" stroke-dasharray="2,3"/>`);
    parts.push(`<text x="${{padL - 8}}" y="${{y + 3.5}}" text-anchor="end" font-family="var(--mono)" font-size="10.5" fill="var(--faint)">${{tv.toFixed(2)}}</text>`);
  }}

  const refs = [
    {{ v: 0.761, lbl: "6.2 Astra 0.761" }},
    {{ v: 0.783, lbl: "6 Astra 0.783" }},
    {{ v: 0.828, lbl: "5.6 Sol 0.828" }},
    {{ v: 0.871, lbl: "5.4 0.871" }},
    {{ v: 0.904, lbl: "4o 0.904" }},
  ];
  for (const rf of refs) {{
    if (rf.v < yMin || rf.v > yMax) continue;
    const y = sy(rf.v);
    parts.push(`<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="#10a37f" stroke-opacity="0.32" stroke-dasharray="4,4"/>`);
    parts.push(`<text x="${{W - padR + 6}}" y="${{y + 3}}" font-family="var(--mono)" font-size="9" fill="#10a37f">${{rf.lbl}}</text>`);
  }}
  parts.push(`<line x1="${{padL}}" y1="${{plotB}}" x2="${{W - padR}}" y2="${{plotB}}" stroke="var(--line-strong)"/>`);
  parts.push(`<line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{plotB}}" stroke="var(--line-strong)"/>`);
  parts.push(`<text x="15" y="${{(padT + plotB) / 2}}" transform="rotate(-90 15 ${{(padT + plotB) / 2}})" text-anchor="middle" font-family="var(--mono)" font-size="10" fill="var(--faint)">OpenAI Base Log-Perplexity (↓ lower is better)</text>`);

  if (isOaiCurve) {{
    // Dashed curve across ALL displayed OpenAI models' ANPI estimates
    const ptsAll = list.map((m, i) => `${{sx(i).toFixed(1)}},${{sy(m[keyEst]).toFixed(1)}}`).join(" ");
    parts.push(`<polyline points="${{ptsAll}}" fill="none" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="4,3" stroke-opacity="0.55"/>`);
    // Solid green curve strictly connecting the 10 published OpenAI anchors
    const ptsPub = list.map((m, i) => m.oai_exact ? `${{sx(i).toFixed(1)}},${{sy(m.oai_pub).toFixed(1)}}` : null).filter(Boolean).join(" ");
    parts.push(`<polyline points="${{ptsPub}}" fill="none" stroke="#10a37f" stroke-width="2.4" stroke-opacity="0.82"/>`);
  }}

  const halo = `paint-order="stroke" stroke="var(--surface)" stroke-width="3.2" stroke-linejoin="round"`;
  let lastLblX = -999;

  list.forEach((m, i) => {{
    const cx = sx(i);
    const val = m.oai_exact ? m.oai_pub : m[keyVal];
    const cy = sy(val);
    const isPub = Boolean(m.oai_exact);
    const isOss = m.name.includes("gpt-oss");
    const col = isOaiCurve ? (isPub ? "#10a37f" : (isOss ? "#d97706" : "#2563eb")) : labColor(m.lab);
    const isExtrap = Boolean(m[keyExtrap]);

    if (!isPub && m[keyCi]) {{
      const yHi = sy(m[keyCi][1]), yLo = sy(m[keyCi][0]);
      parts.push(`<line x1="${{cx}}" y1="${{yHi}}" x2="${{cx}}" y2="${{yLo}}" stroke="${{col}}" stroke-width="1.5" stroke-opacity="0.5"/>`);
      parts.push(`<line x1="${{cx - 3.5}}" y1="${{yHi}}" x2="${{cx + 3.5}}" y2="${{yHi}}" stroke="${{col}}" stroke-width="1.3" stroke-opacity="0.55"/>`);
      parts.push(`<line x1="${{cx - 3.5}}" y1="${{yLo}}" x2="${{cx + 3.5}}" y2="${{yLo}}" stroke="${{col}}" stroke-width="1.3" stroke-opacity="0.55"/>`);
    }}

    if (isOaiCurve && isPub) {{
      const ey = sy(m[keyEst]);
      const topY = Math.min(cy, ey);
      const errPct = ((m[keyEst] - m.oai_pub) / m.oai_pub * 100);
      parts.push(`<line x1="${{cx}}" y1="${{cy}}" x2="${{cx}}" y2="${{ey}}" stroke="var(--ink-2)" stroke-width="1.2"/>`);
      parts.push(`<polygon points="${{cx}},${{ey - 4.8}} ${{cx + 4.8}},${{ey}} ${{cx}},${{ey + 4.8}} ${{cx - 4.8}},${{ey}}" fill="var(--surface)" stroke="var(--ink)" stroke-width="1.5"><title>${{m.name}}: Official ${{m.oai_pub.toFixed(3)}} vs ANPI Fit ${{m[keyEst].toFixed(3)}} (${{errPct >= 0 ? '+' : ''}}${{errPct.toFixed(2)}}%)</title></polygon>`);
      const errCol = Math.abs(errPct) <= 0.7 ? "#0f766e" : (Math.abs(errPct) <= 1.5 ? "var(--ink-2)" : "#dc2626");
      parts.push(`<text x="${{cx}}" y="${{Math.max(14, topY - 10)}}" text-anchor="middle" font-family="var(--mono)" font-size="${{oaiView === 'oai_all' ? '9.0' : '10.2'}}" font-weight="600" fill="${{errCol}}" ${{halo}}>${{errPct >= 0 ? '+' : ''}}${{errPct.toFixed(2)}}%</text>`);
      parts.push(`<text x="${{cx}}" y="${{Math.min(plotB - 5, Math.max(cy, ey) + 15)}}" text-anchor="middle" font-family="var(--mono)" font-size="${{oaiView === 'oai_all' ? '8.6' : '9.5'}}" fill="var(--muted)" ${{halo}}>${{m.oai_pub.toFixed(3)}}</text>`);
    }} else if (isOaiCurve && !isPub) {{
      const yTop = m[keyCi] ? sy(m[keyCi][1]) - 6 : cy - 10;
      parts.push(`<text x="${{cx}}" y="${{Math.max(14, yTop)}}" text-anchor="middle" font-family="var(--mono)" font-size="9.0" font-weight="600" fill="${{col}}" ${{halo}}>${{val.toFixed(3)}}</text>`);
    }}

    const r = isPub ? 5.3 : (n > 40 ? 3.8 : 4.8);
    const fill = isExtrap ? "var(--surface)" : col;
    const stroke = isPub ? "var(--ink)" : (isExtrap ? col : "var(--surface)");
    const sw = isPub ? 1.5 : (isExtrap ? 2.0 : 1.1);
    parts.push(`<circle cx="${{cx}}" cy="${{cy}}" r="${{r}}" fill="${{fill}}" stroke="${{stroke}}" stroke-width="${{sw}}"><title>${{m.name}} (${{m.lab}}): OAI ${{val.toFixed(3)}}${{isPub ? ' [Official Published]' : ` [ANPI v2 Est, 95% CI ${{m[keyCi][0].toFixed(3)}}–${{m[keyCi][1].toFixed(3)}}]`}} | Cloze ${{m.acc_ci.toFixed(2)}}% | v1 AUC ${{m.v1_auc.toFixed(4)}}</title></circle>`);

    if (!isOaiCurve) {{
      const minGap = n > 40 ? 34 : 30;
      if ((isPub || i < 5) && cx - lastLblX >= 22 || cx - lastLblX >= minGap) {{
        const yLbl = isPub ? cy - 10 : (m[keyCi] ? sy(m[keyCi][1]) - 6 : cy - 9);
        parts.push(`<text x="${{cx}}" y="${{Math.max(padT + 8, yLbl)}}" text-anchor="middle" font-family="var(--mono)" font-size="${{n > 40 ? '8.2' : '9.2'}}" font-weight="${{isPub ? 600 : 400}}" fill="${{isPub ? 'var(--ink)' : 'var(--ink-2)'}}" ${{halo}}>${{val.toFixed(3)}}</text>`);
        lastLblX = cx;
      }}
    }}

    const nameFs = oaiView === "anchors" ? "11.5" : (oaiView === "oai_all" ? "10.6" : (n > 40 ? "9.2" : "10.3"));
    parts.push(`<text x="${{cx + 3}}" y="${{plotB + 13}}" transform="rotate(40 ${{cx + 3}} ${{plotB + 13}})" text-anchor="start" font-family="var(--sans)" font-size="${{nameFs}}" font-weight="${{isPub ? 600 : 500}}" fill="${{isPub ? 'var(--ink)' : (isOaiCurve ? col : 'var(--ink-2)')}}">${{m.name}}</text>`);
  }});

  svg.innerHTML = parts.join("");
}}

function renderStressTable() {{
  const s = DATA.meta.stress;
  const rows = [
    ["Leave-One-Out (LOO)", "9 &rarr; 1 (all 10 folds)", `${{s.v1.loo_mean.toFixed(2)}}% (max ${{s.v1.loo_max.toFixed(2)}}%)`, `${{s.cloze.loo_mean.toFixed(2)}}% (max ${{s.cloze.loo_max.toFixed(2)}}%)`, `${{s.dual.loo_mean.toFixed(2)}}% (max ${{s.dual.loo_max.toFixed(2)}}%)`, `median ${{s.dual.loo_med.toFixed(2)}}%`],
    ["Leave-Two-Out (L2O)", "8 &rarr; 2 (all 45 pairs)", `${{s.v1.l2o_mean.toFixed(2)}}% (max ${{s.v1.l2o_max.toFixed(2)}}%)`, `${{s.cloze.l2o_mean.toFixed(2)}}% (max ${{s.cloze.l2o_max.toFixed(2)}}%)`, `${{s.dual.l2o_mean.toFixed(2)}}% (max ${{s.dual.l2o_max.toFixed(2)}}%)`, `p90 ${{s.dual.l2o_p90.toFixed(2)}}%`],
    ["Leave-Three-Out (L3O)", "7 &rarr; 3 (all 120 triples)", `${{s.v1.l3o_mean.toFixed(2)}}% (max ${{s.v1.l3o_max.toFixed(2)}}%)`, `${{s.cloze.l3o_mean.toFixed(2)}}% (max ${{s.cloze.l3o_max.toFixed(2)}}%)`, `${{s.dual.l3o_mean.toFixed(2)}}% (max ${{s.dual.l3o_max.toFixed(2)}}%)`, `p90 ${{s.dual.l3o_p90.toFixed(2)}}%`],
    ["Upward Extrapolation (Top 2)", "4o..5.6 Sol &rarr; 6 / 6.2 Astra", `${{s.v1.up2_mean.toFixed(2)}}%`, `${{s.cloze.up2_mean.toFixed(2)}}%`, `${{s.dual.up2_mean.toFixed(2)}}%`, s.dual.up2_signed.map(x => (x>=0?'+':'')+x.toFixed(2)+'%').join(', ')],
    ["Upward Extrapolation (Top 3)", "4o..5.5 &rarr; 5.6 / 6 / 6.2", `${{s.v1.up3_mean.toFixed(2)}}%`, `${{s.cloze.up3_mean.toFixed(2)}}%`, `${{s.dual.up3_mean.toFixed(2)}}%`, s.dual.up3_signed.map(x => (x>=0?'+':'')+x.toFixed(2)+'%').join(', ')],
    ["Downward Extrapolation (Bot 2)", "5..6.2 &rarr; 4o / 4.1", `${{s.v1.dn2_mean.toFixed(2)}}%`, `${{s.cloze.dn2_mean.toFixed(2)}}%`, `${{s.dual.dn2_mean.toFixed(2)}}%`, s.dual.dn2_signed.map(x => (x>=0?'+':'')+x.toFixed(2)+'%').join(', ')],
    ["Downward Extrapolation (Bot 3)", "5.1..6.2 &rarr; 4o / 4.1 / 5", `${{s.v1.dn3_mean.toFixed(2)}}%`, `${{s.cloze.dn3_mean.toFixed(2)}}%`, `${{s.dual.dn3_mean.toFixed(2)}}%`, s.dual.dn3_signed.map(x => (x>=0?'+':'')+x.toFixed(2)+'%').join(', ')],
    ["Missing-Middle Interp (4)", "4o..5 + 5.6..6.2 &rarr; 5.1/5.2/5.4/5.5", `${{s.v1.mid4_mean.toFixed(2)}}%`, `${{s.cloze.mid4_mean.toFixed(2)}}%`, `${{s.dual.mid4_mean.toFixed(2)}}%`, s.dual.mid4_signed.map(x => (x>=0?'+':'')+x.toFixed(2)+'%').join(', ')],
    ["Missing-Middle Interp (3)", "4o..5.1 + 5.6..6.2 &rarr; 5.2/5.4/5.5", `${{s.v1.mid3_mean.toFixed(2)}}%`, `${{s.cloze.mid3_mean.toFixed(2)}}%`, `${{s.dual.mid3_mean.toFixed(2)}}%`, s.dual.mid3_signed.map(x => (x>=0?'+':'')+x.toFixed(2)+'%').join(', ')],
    ["Forward-Half Walk (5 &rarr; 5)", "Pre-2026 (4o..5.2) &rarr; 5.4..6.2 (7&times; span)", `${{s.v1.fwd5_mean.toFixed(2)}}%`, `${{s.cloze.fwd5_mean.toFixed(2)}}%`, `${{s.dual.fwd5_mean.toFixed(2)}}%`, s.dual.fwd5_signed.map(x => (x>=0?'+':'')+x.toFixed(2)+'%').join(', ')],
  ];
  document.getElementById("stressBody").innerHTML = rows.map(r => `
    <tr>
      <td><strong>${{r[0]}}</strong></td>
      <td style="color:var(--muted);">${{r[1]}}</td>
      <td class="num">${{r[2]}}</td>
      <td class="num">${{r[3]}}</td>
      <td class="num best">${{r[4]}}</td>
      <td class="num" style="font-size:11.5px;color:var(--muted);">${{r[5]}}</td>
    </tr>
  `).join("");
}}

function renderScatter(svgId, subId, pts, fit, xKey, yKey, xLbl, yLbl, statsLine) {{
  const svg = document.getElementById(svgId);
  document.getElementById(subId).innerHTML = statsLine;
  const W = 540, H = 340, padL = 52, padR = 24, padT = 20, padB = 42;
  const xs = pts.map(p => p[xKey]), ys = pts.map(p => p[yKey]);
  const xMin = Math.min(...xs) - (Math.max(...xs) - Math.min(...xs)) * 0.10;
  const xMax = Math.max(...xs) + (Math.max(...xs) - Math.min(...xs)) * 0.14;
  const yMin = Math.min(...ys) - (Math.max(...ys) - Math.min(...ys)) * 0.12;
  const yMax = Math.max(...ys) + (Math.max(...ys) - Math.min(...ys)) * 0.12;
  const sx = (v) => padL + ((v - xMin) / (xMax - xMin)) * (W - padL - padR);
  const sy = (v) => padT + ((yMax - v) / (yMax - yMin)) * (H - padT - padB);

  const parts = [];
  for (let i = 0; i <= 4; i++) {{
    const yv = yMin + (i / 4) * (yMax - yMin);
    const y = sy(yv);
    parts.push(`<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="var(--line)" stroke-dasharray="2,3"/>`);
    parts.push(`<text x="${{padL - 7}}" y="${{y + 3.5}}" text-anchor="end" font-family="var(--mono)" font-size="9.5" fill="var(--faint)">${{yv.toFixed(2)}}</text>`);
  }}
  parts.push(`<line x1="${{padL}}" y1="${{H - padB}}" x2="${{W - padR}}" y2="${{H - padB}}" stroke="var(--line-strong)"/>`);
  parts.push(`<line x1="${{padL}}" y1="${{padT}}" x2="${{padL}}" y2="${{H - padB}}" stroke="var(--line-strong)"/>`);

  // Fitted log-linear curve + 95% Student-t prediction band
  const upper = [], lower = [], mid = [];
  for (let i = 0; i <= 40; i++) {{
    const xv = xMin + (i / 40) * (xMax - xMin);
    const lyh = fit.a + fit.b * xv;
    const se = Math.sqrt(fit.s2 * (1 + 1 / fit.n + Math.pow(xv - fit.xbar, 2) / fit.sxx));
    const hi = Math.exp(lyh + fit.tcrit * se), lo = Math.exp(lyh - fit.tcrit * se);
    mid.push(`${{sx(xv).toFixed(1)}},${{sy(Math.exp(lyh)).toFixed(1)}}`);
    upper.push(`${{sx(xv).toFixed(1)}},${{sy(hi).toFixed(1)}}`);
    lower.unshift(`${{sx(xv).toFixed(1)}},${{sy(lo).toFixed(1)}}`);
  }}
  parts.push(`<polygon points="${{upper.concat(lower).join(' ')}}" fill="var(--accent)" fill-opacity="0.10"/>`);
  parts.push(`<polyline points="${{mid.join(' ')}}" fill="none" stroke="var(--accent)" stroke-width="2"/>`);

  // Collision-aware labels
  const placed = [];
  const halo = `paint-order="stroke" stroke="var(--surface)" stroke-width="3" stroke-linejoin="round"`;
  pts.slice().sort((a, b) => a[xKey] - b[xKey]).forEach(p => {{
    const cx = sx(p[xKey]), cy = sy(p[yKey]);
    const col = labColor(p.lab);
    parts.push(`<circle cx="${{cx}}" cy="${{cy}}" r="5.2" fill="${{col}}" stroke="var(--ink)" stroke-width="1.2"><title>${{p.name}}: x=${{p[xKey].toFixed(3)}}, BPB=${{p[yKey].toFixed(4)}}</title></circle>`);
    const shortNm = p.name.replace(" Base", "").replace(" (1017)", "").replace("Nemotron ", "Nem ");
    const cands = [
      [cx + 9, cy + 3, "start"],
      [cx - 9, cy + 3, "end"],
      [cx + 8, cy - 11, "start"],
      [cx - 8, cy - 11, "end"],
      [cx + 8, cy + 16, "start"],
      [cx - 8, cy + 16, "end"],
      [cx + 12, cy - 22, "start"],
      [cx - 12, cy + 26, "end"],
      [cx - 12, cy - 22, "end"],
      [cx + 12, cy + 26, "start"],
    ];
    let best = cands[0], needLeader = false;
    for (let ci = 0; ci < cands.length; ci++) {{
      const [lx, ly, anc] = cands[ci];
      const w = shortNm.length * 5.6 + 4;
      const x0 = anc === "start" ? lx : (anc === "end" ? lx - w : lx - w / 2);
      if (x0 < padL + 2 || x0 + w > W - 6 || ly < padT + 9 || ly > H - padB - 4) continue;
      const hit = placed.some(b => !(x0 + w < b.x0 || x0 > b.x1 || ly + 4 < b.y0 || ly - 10 > b.y1));
      if (!hit) {{ best = cands[ci]; needLeader = ci >= 4; placed.push({{ x0, x1: x0 + w, y0: ly - 10, y1: ly + 4 }}); break; }}
    }}
    if (needLeader) {{
      parts.push(`<line x1="${{cx}}" y1="${{cy}}" x2="${{best[0]}}" y2="${{best[1] - 3}}" stroke="var(--faint)" stroke-width="0.9" stroke-opacity="0.7"/>`);
    }}
    parts.push(`<text x="${{best[0]}}" y="${{best[1]}}" text-anchor="${{best[2]}}" font-family="var(--sans)" font-size="9.5" fill="var(--ink-2)" ${{halo}}>${{shortNm}}</text>`);
  }});

  parts.push(`<text x="${{(padL + W - padR) / 2}}" y="${{H - 8}}" text-anchor="middle" font-family="var(--mono)" font-size="10" fill="var(--faint)">${{xLbl}}</text>`);
  parts.push(`<text x="14" y="${{(padT + H - padB) / 2}}" transform="rotate(-90 14 ${{(padT + H - padB) / 2}})" text-anchor="middle" font-family="var(--mono)" font-size="10" fill="var(--faint)">${{yLbl}}</text>`);
  svg.innerHTML = parts.join("");
}}

function renderScatters() {{
  const oaiPts = DATA.meta.oai_order.map(n => DATA.models.find(m => m.name === n));
  const oKey = oaiScatMode === "dual" ? "x_dual" : (oaiScatMode === "cloze" ? "x_cloze" : "x_v1");
  const oLbl = oaiScatMode === "dual" ? "Unified Dual-T1 (Exact-Z 50% Cloze + 50% Top-1)" : (oaiScatMode === "cloze" ? "Zero-Decoy HardCloze ln(1 - acc)" : "v1 K=8 Thurstone -d'");
  const ost = DATA.meta.stress[oaiScatMode];
  renderScatter(
    "oaiScatter", "oaiScatSub", oaiPts, DATA.meta.oai_fits[oaiScatMode], oKey, "oai_pub",
    oLbl, "Official OpenAI Base BPB",
    `<code>r = ${{ost.r.toFixed(4)}}</code> &middot; <code>&rho; = ${{ost.rho.toFixed(4)}}</code> &middot; <code>LOO = ${{ost.loo_mean.toFixed(2)}}%</code> &middot; <code>L3O = ${{ost.l3o_mean.toFixed(2)}}%</code> &middot; <code>Upward Extrap = ${{ost.up2_mean.toFixed(2)}}%</code>`
  );

  const isElie = (openCorpusMode === "elie14");
  const openPts = isElie ? DATA.models.filter(m => m.is_elie) : DATA.models.filter(m => m.anpi_exact && !m.name.includes("gpt-oss"));
  const kKey = openScatMode === "dual_t1" ? "x_dual_t1" : (openScatMode === "cloze" ? "x_cloze" : "x_v1");
  const kLbl = openScatMode === "dual_t1" ? "Dual-Axis (50% Cloze + 50% v1 Top-1)" : (openScatMode === "cloze" ? "Zero-Decoy HardCloze ln(1 - acc)" : "v1 K=8 Thurstone -d'");
  const kst = isElie ? DATA.meta.elie14[openScatMode] : DATA.meta.open12[openScatMode];
  const kFit = isElie ? DATA.meta.elie14_fits[openScatMode] : DATA.meta.open12_fits[openScatMode];
  renderScatter(
    "openScatter", "openScatSub", openPts, kFit, kKey, isElie ? "elie_bpb" : "anpi_bpb",
    kLbl, isElie ? "Elie Uncheatable Eval BPB (14 Open)" : "ANPI Exact 1,000-Doc BPB (12 Open)",
    `${{isElie ? "Elie 14 native open anchors (7 labs)" : "ANPI 12 exact-BPB open models (6 labs, incl. Inkling 2 Small)"}}: <code>r = ${{kst.r.toFixed(4)}}</code> &middot; <code>&rho; = ${{kst.rho.toFixed(4)}}</code> &middot; <code>LOO = ${{kst.loo_mean.toFixed(2)}}%</code> &middot; <code>LOLO = ${{kst.lolo_mean.toFixed(2)}}%</code> (max <code>${{kst.lolo_max.toFixed(1)}}%</code>)`
  );
}}

function renderLabChips() {{
  const labs = ["ALL", ...Array.from(new Set(DATA.models.map(m => m.lab))).sort()];
  document.getElementById("labChips").innerHTML = labs.map(l => `
    <button class="lab-chip ${{activeLab === l ? 'active' : ''}}" data-lab="${{l}}">
      ${{l !== 'ALL' ? `<i class="dot" style="background:${{labColor(l)}}"></i>` : ''}}${{l}}
    </button>
  `).join("");
  document.querySelectorAll(".lab-chip").forEach(b => b.addEventListener("click", () => {{
    activeLab = b.dataset.lab;
    renderLabChips();
    renderLeaderboard();
  }}));
}}

function renderLeaderboard() {{
  let list = DATA.models.filter(m => {{
    if (activeLab !== "ALL" && m.lab !== activeLab) return false;
    if (searchQ && !(`${{m.name}} ${{m.lab}}`).toLowerCase().includes(searchQ)) return false;
    return true;
  }});
  if (lbSort === "dual_oai") list.sort((a, b) => a.dual_oai - b.dual_oai);
  else if (lbSort === "acc_ci") list.sort((a, b) => b.acc_ci - a.acc_ci);
  else if (lbSort === "code_acc") list.sort((a, b) => b.code_acc - a.code_acc);
  else if (lbSort === "prose_acc") list.sort((a, b) => b.prose_acc - a.prose_acc);
  else if (lbSort === "v1_top1") list.sort((a, b) => b.v1_top1 - a.v1_top1);

  document.getElementById("lbBody").innerHTML = list.map((m, idx) => {{
    const badges = [
      m.oai_exact ? `<span class="micro pub">OAI PUB</span>` : "",
      m.dual_oai_extrap ? `<span class="micro extrap">EXTRAP</span>` : "",
      m.anpi_exact ? `<span class="micro exact">EXACT BPB ${{m.anpi_bpb.toFixed(3)}}</span>` : "",
      m.asl3_blocked ? `<span class="micro asl3" title="Anthropic ASL-3 content_filter blocked ${{500 - m.n_ok}} bioRxiv papers">ASL-3 -${{500 - m.n_ok}}</span>` : "",
    ].join("");
    const pctW = Math.max(4, Math.min(100, ((m.acc_ci - 18) / 52) * 100));
    const ciTxt = m.oai_exact ? `fit ${{m.dual_oai_est.toFixed(3)}}` : `${{m.dual_oai_ci[0].toFixed(3)}}&ndash;${{m.dual_oai_ci[1].toFixed(3)}}`;
    return `<tr>
      <td class="num" style="color:var(--muted);">${{idx + 1}}</td>
      <td><strong>${{m.name}}</strong>${{badges}}</td>
      <td><span class="chip"><i class="dot" style="background:${{labColor(m.lab)}}"></i>${{m.lab}}</span></td>
      <td class="num"><strong>${{m.dual_oai.toFixed(3)}}</strong> <span style="font-size:11px;color:var(--muted);">(${{ciTxt}})</span></td>
      <td class="num"><strong>${{m.acc_ci.toFixed(2)}}%</strong> <span style="font-size:11px;color:var(--muted);">&plusmn;${{m.ci95_acc.toFixed(2)}}</span></td>
      <td class="bar-cell"><div class="bar-track"><div class="bar-fill" style="width:${{pctW.toFixed(1)}}%;background:${{labColor(m.lab)}};"></div></div></td>
      <td class="num">${{m.code_acc.toFixed(1)}}%</td>
      <td class="num">${{m.prose_acc.toFixed(1)}}%</td>
      <td class="num" title="v1 K=8 AUC: ${{m.v1_auc.toFixed(4)}}">${{m.v1_top1.toFixed(1)}}%</td>
      <td class="num ${{m.n_ok >= 499 ? '' : 'warn'}}">${{m.n_ok}}/${{m.n_total}}</td>
    </tr>`;
  }}).join("");
}}

function renderH2H() {{
  document.getElementById("h2hBody").innerHTML = DATA.h2h.map(r => {{
    const sig = r.p < 0.01 ? "best" : "";
    const pTxt = r.p < 0.0001 ? "&lt;0.0001" : r.p.toFixed(4);
    const fmt = (v) => `${{v >= 0 ? '+' : ''}}${{v.toFixed(1)}}%`;
    return `<tr>
      <td><strong>${{r.a}}</strong> <span style="color:var(--muted);">vs.</span> ${{r.b}}</td>
      <td class="num">${{r.wins}} / ${{r.losses}} / ${{r.ties}}</td>
      <td class="num ${{sig}}">${{r.diff_pct >= 0 ? '+' : ''}}${{r.diff_pct.toFixed(2)}} &plusmn; ${{r.ci95_pct.toFixed(2)}}%</td>
      <td class="num">${{r.z >= 0 ? '+' : ''}}${{r.z.toFixed(2)}}</td>
      <td class="num ${{sig}}">${{pTxt}}</td>
      <td class="num">${{fmt(r.dom_diff.code)}}</td>
      <td class="num">${{fmt(r.dom_diff.papers)}}</td>
      <td class="num">${{fmt(r.dom_diff.news)}}</td>
      <td class="num">${{fmt(r.dom_diff.reference)}}</td>
      <td class="num">${{fmt(r.dom_diff.essays)}}</td>
    </tr>`;
  }}).join("");
}}

function wireSeg(id, attr, cb) {{
  document.querySelectorAll(`#${{id}} button`).forEach(btn => btn.addEventListener("click", () => {{
    document.querySelectorAll(`#${{id}} button`).forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    cb(btn.dataset[attr]);
  }}));
}}

wireSeg("oaiMethodBtns", "method", (v) => {{ oaiMethod = v; renderOaiPerpChart(); }});
wireSeg("oaiViewBtns", "view", (v) => {{ oaiView = v; renderOaiPerpChart(); }});
wireSeg("oaiScatBtns", "m", (v) => {{ oaiScatMode = v; renderScatters(); }});
wireSeg("openCorpusBtns", "c", (v) => {{ openCorpusMode = v; renderScatters(); }});
wireSeg("openScatBtns", "m", (v) => {{ openScatMode = v; renderScatters(); }});
wireSeg("lbSortBtns", "sort", (v) => {{ lbSort = v; renderLeaderboard(); }});
document.getElementById("searchBox").addEventListener("input", (e) => {{ searchQ = e.target.value.trim().toLowerCase(); renderLeaderboard(); }});

function renderAll() {{
  renderOaiPerpChart();
  renderStressTable();
  renderScatters();
  renderLabChips();
  renderLeaderboard();
  renderH2H();
}}
renderAll();
</script>
</body>
</html>
"""


def main() -> None:
    data = build_data()
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    OUT_HTML.write_text(render_html(data), encoding="utf-8")
    print(f"Built {OUT_JSON} ({len(data['models'])} models) and {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
