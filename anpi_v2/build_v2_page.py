"""Build ANPI v2 calibrated JSON and the public page (`docs/v2.html`).

The JSON carries every calibration and stress-test result (OpenAI-10 hold-outs, Elie-14 and
Tinker-12 open-weight validation, nested cross-lab error, held-out blind test). The page shows
only the ranking with 95% intervals, a short accuracy section and the method.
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

from anpi_v2.cloze_scoring import Score, clustered_se, domain_rates, score_rows, scoring_bank
from anpi_v2.subq_decisions import score_snapshot
from anpi_v2.blind_validation import BASE_PAIR, INDEXED_MODEL_ID, load_blind_inputs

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

# Candidate mixes as weights on (Cloze, v1 AUC, v1 Top-1) z-scores. The live metric is Dual-T1;
# the others exist only so the cross-lab error can be re-measured with the mix chosen inside each fold.
MIXES = {
    "v1 AUC": (0.0, 1.0, 0.0),
    "Top-1": (0.0, 0.0, 1.0),
    "Cloze": (1.0, 0.0, 0.0),
    "Dual-AUC": (0.5, 0.5, 0.0),
    "Triad": (0.5, 0.25, 0.25),
    "Dual-T1": (0.5, 0.0, 0.5),
}
LIVE_MIX = "Dual-T1"

# Zero reasoning had to be forced on these always-reasoning models, and each scores below a sibling
# that shares its base, so the estimate is a floor on the base model rather than a point estimate.
FLOOR_MODELS = {"o3", "GPT-5.1 Codex", "GPT-5.2 Codex"}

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
    def load_map(mid: str) -> dict[str, Score]:
        slug = mid.replace("/", "__").replace(":", "_")
        p = V2_TRACE_DIR / f"{slug}.jsonl"
        return score_rows(json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())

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
    cache: dict[str, dict[str, Score]] = {}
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
        # Paired hit differences have the same retained-blank denominator within each document.
        diffs = [Score(ma[d].domain, ma[d].url, ma[d].blanks, ma[d].hits - mb[d].hits, 0) for d in shared]
        rates = domain_rates(diffs)
        mu = float(np.mean(list(rates.values())))
        se = clustered_se(diffs)
        z = mu / se if se > 0 else 0.0
        p2 = 2.0 * (1.0 - _NORM.cdf(abs(z)))
        wins = sum(r.hits > 0 for r in diffs)
        losses = sum(r.hits < 0 for r in diffs)
        ties = len(shared) - wins - losses
        dom_d = {d: round(v * 100.0, 2) for d, v in rates.items()}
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

    def x_dual_auc(nm: str) -> float:
        return 0.5 * ((raw_cl[nm] - mu_cl) / sd_cl + (raw_v1[nm] - mu_v1) / sd_v1)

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
        "dual_auc": eval_open12(np.array([x_dual_auc(n) for n in open12_names]), open12_ys, open12_labs),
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
        "dual_auc": eval_open12(np.array([x_dual_auc(n) for n in elie14_names]), elie14_ys, elie14_labs),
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
        "dual_auc": eval_joint19(x_dual_auc),
        "dual_t1": eval_joint19(x_dual_t1),
    }

    # ---- Honest error model: nested selection, held-out blind test, cross-lab interval ----
    feat = {nm: np.array([raw_cl[nm], raw_v1[nm], raw_t1[nm]]) for nm in all_names}
    lab_of = {nm: v1[nm]["lab"] for nm in all_names}
    w_live = np.array(MIXES[LIVE_MIX])

    def z_params(excl_lab: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        mat = np.array([feat[n] for n in anch29 if lab_of[n] != excl_lab])
        return mat.mean(0), mat.std(0, ddof=1)

    def lolo_fixed(names: list[str], ys: dict[str, float], w: np.ndarray, zp_fn) -> dict[str, tuple]:
        """Leave-one-lab-out for one fixed mix -> {model: (signed ln residual, fold slope, prediction, 95% interval)}."""
        out = {}
        for hl in sorted(set(lab_of[n] for n in names)):
            mu, sd = zp_fn(hl)
            xf = lambda n: float(np.dot(w, (feat[n] - mu) / sd))
            tr = [n for n in names if lab_of[n] != hl]
            fold = fit_ols_log(np.array([xf(n) for n in tr]), np.array([ys[n] for n in tr]))
            for n in names:
                if lab_of[n] == hl:
                    pred, pi = predict_ols_log(fold, xf(n))
                    out[n] = (math.log(pred) - math.log(ys[n]), fold["b"], pred, pi)
        return out

    def pct_abs(res: dict[str, tuple]) -> float:
        return float(np.mean([abs(math.exp(v[0]) - 1.0) * 100.0 for v in res.values()]))

    def nested_lolo(names: list[str], ys: dict[str, float]) -> dict:
        """The mix is chosen inside each fold, without seeing the held-out lab."""
        errs, picks = [], {}
        for hl in sorted(set(lab_of[n] for n in names)):
            zp = z_params(hl)
            tr = [n for n in names if lab_of[n] != hl]
            best = min(MIXES, key=lambda k: pct_abs(lolo_fixed(tr, ys, np.array(MIXES[k]), lambda _h: zp)))
            w = np.array(MIXES[best])
            xf = lambda n: float(np.dot(w, (feat[n] - zp[0]) / zp[1]))
            b, a = np.polyfit([xf(n) for n in tr], [math.log(ys[n]) for n in tr], 1)
            picks[hl] = best
            errs += [abs(math.exp(a + b * xf(n) - math.log(ys[n])) - 1.0) * 100.0 for n in names if lab_of[n] == hl]
        return {"lolo_mean": round(float(np.mean(errs)), 2), "lolo_max": round(float(np.max(errs)), 1), "picks": picks}

    elie_y = {n: float(v1[n]["unch_bpb"]) for n in elie14_names}
    open_y = {n: float(v1[n]["anpi_bpb"]) for n in open12_names}
    lolo_elie = lolo_fixed(elie14_names, elie_y, w_live, z_params)
    lolo_open = lolo_fixed(open12_names, open_y, w_live, z_params)

    def x_from_scores(acc: float, top1: float) -> float:
        zc = (math.log(1.0 - acc) - mu_cl) / sd_cl
        zt = (-_NORM.inv_cdf(top1) - mu_t1) / sd_t1
        return 0.5 * zc + 0.5 * zt

    index_by_id = {r["model_id"]: r["name"] for r in v2_raw["models"]}
    open_lo, open_hi = float(np.min(open12_ys)), float(np.max(open12_ys))
    blind_rows = []
    for b_in in load_blind_inputs():
        row = {"name": b_in["name"], "lab": b_in["lab"], "kind": b_in["kind"], "measured": round(b_in["wb_bpb"], 4), "wb_top1": round(b_in["wb_top1"], 1)}
        if b_in["kind"] != "base":
            xb = x_dual_t1(index_by_id[INDEXED_MODEL_ID[b_in["name"]]]) if b_in["kind"] == "indexed" else x_from_scores(b_in["acc"], b_in["top1"])
            pred, pi = predict_ols_log(fit_open12_dual_t1, xb)
            row.update({
                "predicted": round(pred, 4),
                "err_pct": round((pred / b_in["wb_bpb"] - 1.0) * 100.0, 2),
                "resid_x": (math.log(pred) - math.log(b_in["wb_bpb"])) / fit_open12_dual_t1["b"],
                "interval": pi,
                "in_range": open_lo <= b_in["wb_bpb"] <= open_hi,
                "in_interval": pi[0] <= b_in["wb_bpb"] <= pi[1],
            })
        blind_rows.append(row)
    scored = [r for r in blind_rows if r["kind"] in ("scored", "indexed")]
    in_rng = [r for r in scored if r["in_range"]]

    # Cross-lab scatter of the black-box score itself (in x units), pooled over every lab-held-out
    # check inside the calibrated range, then carried onto the OpenAI scale through the OpenAI slope.
    resid_x = [v[0] / v[1] for v in lolo_elie.values()] + [v[0] / v[1] for v in lolo_open.values()] + [r["resid_x"] for r in in_rng]
    sigma_x = float(np.sqrt(np.mean(np.square(resid_x))))
    base_by = {r["name"]: r for r in blind_rows}
    # Every non-OpenAI model whose perplexity we measured directly, with the prediction it got while unseen:
    # calibration models are predicted with their whole lab held out, held-out models by the frozen fit.
    open_whitebox = [
        {"name": n.replace(" Base", ""), "lab": lab_of[n], "group": "calibration", "measured": round(open_y[n], 4),
         "predicted": round(lolo_open[n][2], 4), "interval": lolo_open[n][3]}
        for n in open12_names
    ] + [
        {"name": r["name"], "lab": r["lab"], "group": "held-out", "measured": r["measured"], "predicted": r["predicted"], "interval": r["interval"]}
        for r in scored
    ]
    honest = {
        "live_mix": LIVE_MIX,
        "fixed": {"elie14": round(pct_abs(lolo_elie), 2), "open12": round(pct_abs(lolo_open), 2)},
        "nested": {"elie14": nested_lolo(elie14_names, elie_y), "open12": nested_lolo(open12_names, open_y)},
        "sigma_x": round(sigma_x, 4),
        "sigma_x_n": len(resid_x),
        "open_whitebox": open_whitebox,
        "blind": {
            "models": [{k: v for k, v in r.items() if k != "resid_x"} for r in blind_rows],
            "n": len(scored),
            "n_in_range": len(in_rng),
            "mean_abs_all": round(float(np.mean([abs(r["err_pct"]) for r in scored])), 2),
            "mean_abs_in_range": round(float(np.mean([abs(r["err_pct"]) for r in in_rng])), 2),
            "max_abs": round(float(np.max([abs(r["err_pct"]) for r in scored])), 1),
            "n_outside_interval": sum(1 for r in scored if not r["in_interval"]),
        },
        "base_pair": {
            "base": BASE_PAIR[0], "served": BASE_PAIR[1],
            "bpb_tax_pct": round((base_by[BASE_PAIR[1]]["measured"] / base_by[BASE_PAIR[0]]["measured"] - 1.0) * 100.0, 2),
            "wb_top1_base": base_by[BASE_PAIR[0]]["wb_top1"], "wb_top1_served": base_by[BASE_PAIR[1]]["wb_top1"],
        },
    }

    covered = 0
    for i in range(len(OAI_ASC)):
        keep = np.arange(len(OAI_ASC)) != i
        _, pi_i = predict_ols_log(fit_ols_log(ox_dual[keep], oai_ys[keep]), float(ox_dual[i]))
        covered += int(pi_i[0] <= oai_ys[i] <= pi_i[1])
    honest["oai_loo_covered"] = covered

    # Assemble all models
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

        # 95% interval on the OpenAI scale. OpenAI models: the fit's own prediction interval.
        # Other labs: fit-line uncertainty plus the cross-lab scatter measured on open-weight models.
        f_o = fit_oai_dual
        fit_var = f_o["s2"] * (1.0 / f_o["n"] + ((xd - f_o["xbar"]) ** 2) / f_o["sxx"])
        same_lab = m1["lab"] == "OpenAI"
        if same_lab:
            half = f_o["tcrit"] * math.sqrt(f_o["s2"] + fit_var)
        else:
            half = math.sqrt((f_o["tcrit"] ** 2) * fit_var + (1.96 * f_o["b"] * sigma_x) ** 2)
        ly_hat = f_o["a"] + f_o["b"] * xd

        models_out.append({
            "name": nm,
            "model_id": r["model_id"],
            "lab": m1["lab"],
            "access": m1.get("access", "closed"),
            "provider": r["provider"],
            "n_ok": r["n_ok"],
            "n_scored_blanks": r["n_scored_blanks"],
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
            "interval": [round(math.exp(ly_hat - half), 4), round(math.exp(ly_hat + half), 4)],
            "interval_kind": "within-openai" if same_lab else "cross-lab",
            "floor": nm in FLOOR_MODELS,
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
    for i, mo in enumerate(models_out, 1):
        mo["rank"] = i
    half_pct = lambda mo: (mo["interval"][1] / mo["interval"][0]) ** 0.5 * 100.0 - 100.0
    honest["interval_pct"] = {
        "within_openai": round(float(np.median([half_pct(mo) for mo in models_out if mo["interval_kind"] == "within-openai"])), 1),
        "cross_lab": round(float(np.median([half_pct(mo) for mo in models_out if mo["interval_kind"] == "cross-lab"])), 1),
    }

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
            "scoring_rule": "Retained blanks pooled within domain; equal weight across five domains. Code excludes whole-word answers visible elsewhere in the masked text, ignoring case.",
            "version": "ANPI v2 (Dual-Axis: 500-Doc Hard-Blank Cloze + K=8 Rank-NCE)",
            "n_models": len(models_out),
            "n_labs": len(set(m["lab"] for m in models_out)),
            "n_docs": 500,
            "presented_blanks_per_doc": 10,
            "blanks_per_doc": 10,  # Historical field counts prompt slots.
            "presented_blanks_per_model": 5000,
            "total_blanks_per_model": sum(len(retained) for _, _, retained in scoring_bank().values()),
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
            "honest": honest,
            "lab_colors": LAB_COLORS,
        },
        "models": models_out,
        "h2h": h2h,
    }


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Anpaure Pretraining Index (ANPI v2)</title>
<script id="anpi-theme">
%%THEME_JS%%
</script>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet"/>
<style>
  :root {
    --ground: #f6f6f4; --surface: #ffffff; --subtle: #f0f0ed; --row-hover: rgba(0, 0, 0, .035);
    --ink: #141413; --ink-2: #52524e; --faint: #807f7a; --line: #dfdfda; --line-strong: #c8c8c1;
    --whisker: #141413; --pub: #198258; --floor: #a16207;
    --serif: "EB Garamond", "Iowan Old Style", "New York", "Charter", Georgia, serif;
    --sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    --lab-anthropic: #c45130; --lab-openai: #755bc7; --lab-google: #3587d6; --lab-moonshot: #b24b7f;
    --lab-deepseek: #3366dd; --lab-nvidia: #6ba823; --lab-zhipu: #2387c7; --lab-qwen: #5b52d6;
    --lab-tm: #70706c; --lab-ricursive: #262625; --lab-reflection: #1f8a70; --lab-meta: #0866ff;
    --lab-xai: #1f2328; --lab-mistral: #d95d18; --lab-minimax: #c2396a; --lab-xiaomi: #e05a1e;
    --lab-tencent: #1c78c0; --lab-stepfun: #1a9c7d; --lab-amazon: #e67e00; --lab-microsoft: #0078d4;
    --lab-upstage: #7c3aed; --lab-other: #8c8b85;
    color-scheme: light;
  }
  :root[data-theme="dark"] {
    --ground: #131312; --surface: #181817; --subtle: #1f1f1d; --row-hover: rgba(255, 255, 255, .04);
    --ink: #f1f1ee; --ink-2: #a8a8a2; --faint: #767670; --line: #282825; --line-strong: #3c3c38;
    --whisker: #f1f1ee; --pub: #4ad09b; --floor: #eab308;
    --lab-anthropic: #e06b47; --lab-openai: #957de8; --lab-google: #58a6ee; --lab-moonshot: #d2689c;
    --lab-deepseek: #5888f0; --lab-nvidia: #87c43c; --lab-zhipu: #44a7e6; --lab-qwen: #8278f0;
    --lab-tm: #969690; --lab-ricursive: #b4b4ae; --lab-reflection: #3db89a; --lab-meta: #4d94ff;
    --lab-xai: #d8dce3; --lab-mistral: #f07b3a; --lab-minimax: #e86090; --lab-xiaomi: #f57a42;
    --lab-tencent: #46a0e6; --lab-stepfun: #34c7a4; --lab-amazon: #ff9900; --lab-microsoft: #38bdf8;
    --lab-upstage: #a78bfa; --lab-other: #8a8a84;
    color-scheme: dark;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body { margin: 0; min-height: 100vh; overflow-x: clip; background: var(--ground); color: var(--ink); font: 14.5px/1.55 var(--sans); -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility; }
  a { color: inherit; text-decoration: none; }
  button { font: inherit; color: inherit; cursor: pointer; }

  .nav { position: sticky; top: 0; z-index: 50; height: 56px; background: color-mix(in srgb, var(--ground) 86%, transparent); -webkit-backdrop-filter: saturate(1.4) blur(12px); backdrop-filter: saturate(1.4) blur(12px); border-bottom: 1px solid var(--line); }
  .nav-inner { max-width: 1090px; height: 100%; margin: 0 auto; padding: 0 clamp(16px, 3vw, 32px); display: flex; align-items: center; gap: 18px; }
  .wordmark { font: 500 19px/1 var(--serif); letter-spacing: -0.01em; white-space: nowrap; }
  .nav-links { display: flex; align-items: center; gap: 2px; min-width: 0; }
  .nav-links a { font-size: 13px; color: var(--ink-2); padding: 5px 9px; border-radius: 7px; white-space: nowrap; transition: color 0.15s, background 0.15s; }
  .nav-links a:hover { color: var(--ink); background: var(--row-hover); }
  .theme-btn { margin-left: auto; width: 30px; height: 30px; border: 0; border-radius: 7px; background: transparent; color: var(--ink-2); display: inline-flex; align-items: center; justify-content: center; }
  .theme-btn:hover { background: var(--row-hover); color: var(--ink); }

  .wrap { max-width: 1090px; margin: 0 auto; padding: 0 clamp(18px, 3vw, 32px) 84px; }
  .hero { padding: 48px 0 34px; }
  .hero h1 { font: 400 clamp(38px, 5vw, 52px)/1.06 var(--serif); letter-spacing: -0.02em; margin: 0 0 12px; }
  .hero .lead { font: 400 16.5px/1.55 var(--sans); color: var(--ink-2); max-width: 720px; margin: 0 0 20px; }
  .hero-links { display: flex; flex-wrap: wrap; gap: 14px 22px; font: 400 16px/1.3 var(--serif); }
  .hero-links a { border-bottom: 1px solid var(--line-strong); padding-bottom: 2px; transition: border-color 0.15s; }
  .hero-links a:hover { border-color: var(--ink); }

  .stat-strip { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); padding: 16px 0; margin-bottom: 42px; gap: 18px; }
  .stat .k { font: 500 10.5px/1.2 var(--mono); text-transform: uppercase; letter-spacing: 0.08em; color: var(--faint); margin-bottom: 5px; }
  .stat .v { font: 400 26px/1.1 var(--serif); letter-spacing: -0.015em; }
  .stat .s { font: 400 12px/1.4 var(--sans); color: var(--ink-2); margin-top: 3px; }

  section { margin-bottom: 56px; scroll-margin-top: 72px; }
  h2.sec-title { font: 400 30px/1.15 var(--serif); letter-spacing: -0.015em; margin: 0 0 12px; }
  .sec-sub { font-size: 13.5px; color: var(--ink-2); max-width: 780px; margin: 0 0 18px; line-height: 1.55; }
  .prose { max-width: 760px; }
  .prose p, .prose li { font-size: 14.5px; line-height: 1.6; color: var(--ink-2); }
  .prose p { margin: 0 0 12px; }
  .prose b { color: var(--ink); font-weight: 500; }
  .prose ol, .prose ul { margin: 0 0 12px; padding-left: 20px; }
  .prose li { margin-bottom: 6px; }
  .prose a { border-bottom: 1px solid var(--line-strong); }

  .lb-head, .lb-row { display: grid; grid-template-columns: 34px minmax(195px, 270px) 1fr; align-items: center; gap: 14px; padding: 10px 6px; border-bottom: 1px solid var(--line); }
  .lb-head { padding: 8px 6px; font: 500 10.5px/1 var(--mono); letter-spacing: 0.08em; text-transform: uppercase; color: var(--faint); border-bottom: 1px solid var(--line-strong); }
  .lb-row { transition: background 0.12s; cursor: pointer; }
  .lb-row:hover, .lb-row.open { background: var(--row-hover); }
  .lb-detail { display: none; padding: 8px 12px 12px 54px; border-bottom: 1px solid var(--line); background: color-mix(in srgb, var(--subtle) 65%, transparent); font: 400 12px/1.6 var(--mono); color: var(--ink-2); }
  .lb-detail.open { display: flex; flex-wrap: wrap; gap: 4px 22px; }
  .lb-detail b { color: var(--ink); font-weight: 500; }
  .lb-detail .k { color: var(--faint); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em; margin-right: 5px; }
  .lb-detail .note { flex-basis: 100%; font-family: var(--sans); font-size: 12.5px; }
  .lb-rank { font: 400 13px/1 var(--mono); color: var(--faint); font-variant-numeric: tabular-nums; }
  .lb-model { display: flex; align-items: center; gap: 9px; min-width: 0; }
  .lb-icon { width: 16px; height: 16px; flex: none; display: inline-flex; align-items: center; justify-content: center; }
  .lb-name { font: 400 16.5px/1.2 var(--serif); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .micro { font: 500 9.5px/1 var(--mono); letter-spacing: 0.06em; text-transform: uppercase; color: var(--faint); white-space: nowrap; }
  .micro.pub { color: var(--pub); }
  .micro.floor { color: var(--floor); }
  .lb-bar-cell { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .lb-track { position: relative; flex: 1; height: 14px; }
  .lb-fill { position: absolute; top: 1px; bottom: 1px; left: 0; border-radius: 2px; opacity: 0.9; }
  .ci-line { position: absolute; top: 6.25px; height: 1.5px; background: var(--whisker); z-index: 2; }
  .ci-cap { position: absolute; top: 3px; width: 1.5px; height: 8px; background: var(--whisker); z-index: 2; }
  .lb-val { font: 500 13px/1 var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; min-width: 44px; }
  .lb-legend { display: flex; flex-wrap: wrap; gap: 8px 22px; margin-top: 14px; font-size: 12px; color: var(--ink-2); }

  .cap { font-size: 12.5px; color: var(--faint); max-width: 760px; margin: 0 0 22px; }
  .chart { max-width: 760px; margin: 18px 0 6px; }
  svg { display: block; width: 100%; height: auto; }

  @media (max-width: 760px) {
    .nav-links { display: none; }
    .stat-strip { grid-template-columns: repeat(2, 1fr); }
    .hero { padding: 24px 0 20px; }
    .lb-head, .lb-row { grid-template-columns: 24px 1fr; gap: 6px 10px; }
    .lb-head > div:nth-child(3) { display: none; }
    .lb-bar-cell { grid-column: 2; grid-row: 2; }
    .lb-name { font-size: 15.5px; }
    .lb-detail { padding-left: 12px; }
  }
</style>
</head>
<body>
<nav class="nav">
  <div class="nav-inner">
    <a href="#" class="wordmark">Anpaure Pretraining Index</a>
    <div class="nav-links">
      <a href="#leaderboard">Leaderboard</a>
      <a href="#accuracy">Accuracy</a>
      <a href="#method">Method</a>
      <a href="./writeup.html">Writeup</a>
      <a href="https://github.com/anpaure/pretraining-index" target="_blank" rel="noopener">GitHub</a>
    </div>
    <button class="theme-btn" id="themeBtn" title="Toggle light / dark theme" aria-label="Toggle theme">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="9"/><path d="M12 3a9 9 0 0 0 0 18z" fill="currentColor" stroke="none"/></svg>
    </button>
  </div>
</nav>

<main class="wrap">
  <header class="hero">
    <h1>Anpaure Pretraining Index (ANPI v2)</h1>
    <p class="lead">
      A black-box estimate of base-model log-perplexity. Each model takes two text-prediction tests with reasoning disabled where supported, and its result is placed on the base-model log-perplexity scale OpenAI has published. <b>Lower is better.</b>
    </p>
    <div class="hero-links">
      <a href="#accuracy">How accurate is this? &rarr;</a>
      <a href="#method">How is this calculated? &rarr;</a>
      <a href="./writeup.html">Technical writeup &rarr;</a>
      <a href="https://github.com/anpaure/pretraining-index" target="_blank" rel="noopener">GitHub repository &amp; raw traces &rarr;</a>
    </div>
  </header>

  <div class="stat-strip">
    <div class="stat"><div class="k">Models ranked</div><div class="v">%%N_MODELS%%</div><div class="s">%%N_LABS%% labs, reasoning disabled where supported</div></div>
    <div class="stat"><div class="k">OpenAI models</div><div class="v">&plusmn;%%W_OAI%%%</div><div class="s">95% interval, anchored on 10 published values</div></div>
    <div class="stat"><div class="k">Other labs</div><div class="v">&plusmn;%%W_X%%%</div><div class="s">95% interval, wider because nothing is published</div></div>
    <div class="stat"><div class="k">Held-out test</div><div class="v">%%BLIND_ALL%%%</div><div class="s">mean absolute percentage error on %%BLIND_N%% held-out open models</div></div>
  </div>

  <!-- SECTION 1: Leaderboard -->
  <section id="leaderboard">
    <h2 class="sec-title">Leaderboard</h2>
    <p class="sec-sub">Estimated base-model log-perplexity on OpenAI&rsquo;s scale. A longer bar is a stronger model; the whisker is the 95% interval. Across labs, models whose intervals overlap are not reliably ordered. Click a row for its interval and test scores.</p>
    <div class="lb-head">
      <div>#</div>
      <div>Model</div>
      <div>Estimate (lower is better)</div>
    </div>
    <div id="lbBody"></div>
    <div class="lb-legend">
      <span><span class="micro pub">PUB</span> &nbsp;OpenAI&rsquo;s published value for that model</span>
      <span><span class="micro floor">FLOOR</span> &nbsp;may understate the base model (see Method)</span>
    </div>
    <div id="subq" class="prose">
      <h3>SubQ models without a v2 rank</h3>
      <p><b>SubQ Snap 1.2</b> chose the authentic continuation on <b>%%SNAP_SCORE%%</b> of the eight-option items (random choice averages 12.5%). Its Decisions API returns a choice from a supplied list. The other half of v2 requires generating missing words. The retired Snap 1.1 and Preview IDs route to Snap 1.2. <a href="https://github.com/anpaure/pretraining-index/tree/main/runs/subq_decisions">Choice results</a> &middot; <a href="https://docs.subq.ai/using-the-api/release-notes/">Model versions</a></p>
      <p><b>SubQ Savant 1.4</b> used reasoning tokens on all ten benchmark prompts in both pilot configurations. A v2 estimate requires both tests to run with zero reasoning tokens. <a href="https://github.com/anpaure/pretraining-index/blob/main/runs/subq_decisions/savant_pilot.json">Pilot results</a> &middot; <a href="https://docs.subq.ai/endpoints/chat-completions-api/">Savant API settings</a></p>
    </div>
  </section>

  <!-- SECTION 2: Accuracy -->
  <section id="accuracy">
    <h2 class="sec-title">How accurate is this?</h2>
    <div class="prose">
      <p><b>OpenAI models.</b> The estimate is checked against the ten base-model values OpenAI has published. Holding each one out in turn, it lands within %%LOO%%% of the published value on average, and %%OAI_COV%% fall inside their interval.</p>
    </div>
    <div class="chart"><svg id="anchorChart" viewBox="0 0 760 300"></svg></div>
    <p class="cap">Filled dot: published by OpenAI. Open diamond with whisker: our estimate and its 95% interval.</p>
    <div class="prose">
      <p><b>Other labs.</b> No other lab publishes base-model perplexity, so their intervals are wider. The extra width comes from open-weight models whose perplexity we can measure directly: holding out one lab at a time, the estimate misses by %%NESTED_LO%%&ndash;%%NESTED_HI%%% on average.</p>
    </div>
    <div class="chart"><svg id="openChart" viewBox="0 0 760 420"></svg></div>
    <p class="cap">Every non-OpenAI model whose perplexity we measured directly, in bits per byte on our own 1,000-document corpus (a different scale from the leaderboard). Filled dot: measured. Open diamond with whisker: the prediction made while the model was unseen, and its 95% interval. Calibration models are predicted with their whole lab held out.</p>
    <div class="prose">
      <p><b>Held-out test.</b> After the method was frozen we measured %%BLIND_N%% more open-weight models directly, shown on the right of the chart. The estimate was off by %%BLIND_ALL%%% on average, and by %%BLIND_IN%%% for the %%BLIND_NIN%% inside the calibrated range. It was too optimistic about the smallest models, by up to %%BLIND_MAX%%%, so treat estimates for small models with more caution. Including Inkling Small, whose served weights give unusually high raw-text BPB, brings the eight-model mean error to %%BLIND_EIGHT%%%.</p>
    </div>
    <div class="prose">
      <p><b>Reading the ranking.</b> Differences within one lab are reliable to about 1%. Across labs, the order of models with overlapping intervals is not settled.</p>
    </div>
  </section>

  <!-- SECTION 3: Method -->
  <section id="method">
    <h2 class="sec-title">How is this calculated?</h2>
    <div class="prose">
      <ol>
        <li><b>Two tests, reasoning off.</b> Fill in ten blanks in each of 500 November 2026 documents. Score up to 4,694 of the 5,000 blank predictions. Separately, pick the real continuation of a passage out of eight candidates, 954 times. The runners check for reported reasoning tokens where telemetry is available.</li>
        <li><b>Scored blanks.</b> In code, exclude a blank if its answer appears elsewhere in the masked text as a whole word, ignoring case. Pool correct answers over retained blanks within each domain and average the five domain accuracies. Code contributes 20% using 694 blanks.</li>
        <li><b>One score.</b> Each test is put on a common scale using a fixed set of 29 reference models, and the two are averaged.</li>
        <li><b>One scale.</b> A straight-line fit maps that score onto the log of the base-model loss OpenAI published for ten of its models.</li>
        <li><b>Error bars.</b> OpenAI models get the fit&rsquo;s 95% prediction interval. Other labs get that plus the cross-lab error measured on %%SIGMA_N%% lab-held-out checks of open-weight models.</li>
      </ol>
      <p><b>What the estimate can miss.</b></p>
      <ul>
        <li>The tests see the served model, not the base model. On the one pair where we could measure both, post-training made raw-text perplexity %%TAX%%% worse and left ranking accuracy unchanged.</li>
        <li><span class="micro floor">FLOOR</span> &nbsp;o3, GPT-5.1 Codex and GPT-5.2 Codex always reason, so reasoning had to be forced off. Each scores below the sibling it most likely shares a base with, so read their estimates as a floor.</li>
        <li>Cross-lab intervals assume closed frontier models behave like the open-weight models the error was measured on. That cannot be checked without published values.</li>
      </ul>
      <p>The previous version of the index, with its full ledger, is kept in the <a href="./v1.html">v1 archive</a>.</p>
    </div>
  </section>
</main>

<script>
const DATA = %%DATA%%;
const H = DATA.meta.honest;
const LAB_VAR = {"Anthropic": "anthropic", "OpenAI": "openai", "Google": "google", "Moonshot": "moonshot", "DeepSeek": "deepseek", "NVIDIA": "nvidia", "Zhipu": "zhipu", "Qwen": "qwen", "Thinking Machines": "tm", "RicursiveAI": "ricursive", "Reflection": "reflection", "Meta": "meta", "xAI": "xai", "Mistral": "mistral", "MiniMax": "minimax", "Xiaomi": "xiaomi", "Tencent": "tencent", "StepFun": "stepfun", "Amazon": "amazon", "Microsoft": "microsoft", "Upstage": "upstage"};
const labColor = (lab) => `var(--lab-${LAB_VAR[lab] || "other"})`;
const ICONS = {
  Anthropic: `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2l1.6 7.1 5.6-4.7-4.7 5.6L22 12l-7.5 1.6 4.7 5.6-5.6-4.7L12 22l-1.6-7.5-5.6 4.7 4.7-5.6L2 12l7.5-1.6-4.7-5.6 5.6 4.7z"/></svg>`,
  OpenAI: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><circle cx="12" cy="12" r="3.2"/><path d="M12 3a4.5 4.5 0 0 1 4.5 4.5v4.5M19.8 7.5a4.5 4.5 0 0 1-1.6 6.1l-3.9 2.3M19.8 16.5a4.5 4.5 0 0 1-6.1 1.6L9.8 15.8M12 21a4.5 4.5 0 0 1-4.5-4.5V12M4.2 16.5a4.5 4.5 0 0 1 1.6-6.1l3.9-2.3M4.2 7.5a4.5 4.5 0 0 1 6.1-1.6l3.9 2.3"/></svg>`,
  Google: `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2c.6 5.4 4.6 9.4 10 10-5.4.6-9.4 4.6-10 10-.6-5.4-4.6-9.4-10-10 5.4-.6 9.4-4.6 10-10z"/></svg>`,
  Moonshot: `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><circle cx="12" cy="12" r="9" opacity="0.16"/><path d="M8 7h2.4v4.3L14.8 7h3l-4.7 4.8L18 17h-3.1l-3.5-4-1 1V17H8V7z"/></svg>`,
  DeepSeek: `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><path d="M4 13.5C4 8.8 7.8 5 12.5 5c4.2 0 7.5 2.7 7.5 6.8 0 3.7-3.1 6.7-7.4 6.7-2.6 0-4.9-.8-6.4-2.1L4 17.8v-4.3zm8.2-4.8a2.3 2.3 0 1 0 0 4.6 2.3 2.3 0 0 0 0-4.6z"/></svg>`,
  NVIDIA: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12c2.8-4.5 6.4-6.5 10.5-6.5 3.3 0 5.8 1.7 7.5 4.3-2.1 4.4-5.9 7.2-10.4 7.2-2.7 0-5.1-1.1-7.6-5z"/><circle cx="12" cy="11.5" r="2.2" fill="currentColor" stroke="none"/></svg>`,
  Zhipu: `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><path d="M5 6h14v2.6L9.4 15.4H19V18H5v-2.6l9.6-6.8H5V6z"/></svg>`,
  Qwen: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12,3 20,7.5 20,16.5 12,21 4,16.5 4,7.5"/><circle cx="12" cy="12" r="2.8" fill="currentColor" stroke="none"/></svg>`,
  "Thinking Machines": `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="3"/><path d="M8 9h8M12 9v7"/></svg>`,
  RicursiveAI: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/></svg>`,
  Reflection: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12,3 21,12 12,21 3,12"/><line x1="12" y1="3" x2="12" y2="21"/></svg>`,
  Meta: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4.2 15.6c0-3.8 2.2-7.6 4.4-7.6 1.9 0 3.4 2.5 5 5.4 1.2 2.1 2.4 3.6 3.7 3.6 1.5 0 2.5-1.3 2.5-3.4 0-3.2-1.8-6.6-4.2-6.6-1.8 0-3.2 1.8-4.8 4.4-1.3 2.2-2.6 5.6-4.1 5.6-1.5 0-2.5-1-2.5-1.4z"/></svg>`,
  xAI: `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><path d="M4.5 4h3.2l4.4 6.1L16.7 4h2.8l-5.9 7.8L20 20h-3.2l-4.8-6.6L6.9 20H4.1l6.3-8.3L4.5 4z"/></svg>`,
  Mistral: `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><path d="M4 5h4v4H4V5zm12 0h4v4h-4V5zM4 9h8v4H4V9zm8 0h8v4h-8V9zM4 13h4v6H4v-6zm6 0h4v6h-4v-6zm6 0h4v6h-4v-6z"/></svg>`,
  MiniMax: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1"><path d="M4 18V7l4.5 6L12 8l3.5 5L20 7v11"/></svg>`,
  Xiaomi: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3.5" y="3.5" width="17" height="17" rx="4"/><path d="M8 16V9.5c0-1 .8-1.5 2-1.5h2.5c1.2 0 1.8.7 1.8 1.8V16M11 11v5M16.5 8v8"/></svg>`,
  Tencent: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M5 6h14M12 6v13M8 10h8"/></svg>`,
  StepFun: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1"><path d="M4 18h5v-5h5V8h6"/></svg>`,
  Amazon: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1"><path d="M4 16c4.5 3 11.5 3 16 0M17.5 14.5l2.5 1.5-1.5 2.5"/></svg>`,
  Microsoft: `<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="3" width="8" height="8" rx="1" opacity="0.8"/><rect x="3" y="13" width="8" height="8" rx="1" opacity="0.8"/><rect x="13" y="13" width="8" height="8" rx="1" opacity="0.65"/></svg>`,
  Upstage: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1"><path d="M5 17l7-10 7 10M8.5 17h7"/></svg>`,
  _default: `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><circle cx="12" cy="12" r="5" opacity="0.65"/></svg>`
};
const iconFor = (lab) => `<span class="lb-icon" style="color:${labColor(lab)}">${ICONS[lab] || ICONS._default}</span>`;

// Bar geometry: lower perplexity -> longer bar
const V_WEAK = 1.08, V_STRONG = 0.70;
const pos = (v) => Math.max(0, Math.min(100, (V_WEAK - v) / (V_WEAK - V_STRONG) * 100));

function renderLeaderboard() {
  const body = document.getElementById("lbBody");
  body.innerHTML = DATA.models.slice().sort((a, b) => a.rank - b.rank).map(m => {
    const col = labColor(m.lab);
    const tags = (m.oai_exact ? `<span class="micro pub" title="OpenAI's published base-model value">PUB ${m.oai_pub.toFixed(3)}</span>` : "")
      + (m.floor ? `<span class="micro floor" title="Reasoning had to be forced off; may understate the base model">FLOOR</span>` : "");
    const l = pos(m.interval[1]), r = pos(m.interval[0]);
    const notes = [
      m.oai_exact ? `OpenAI published ${m.oai_pub.toFixed(3)} for this model; the leaderboard ranks every model on its estimate.` : "",
      m.floor ? "Reasoning had to be forced off on this always-reasoning model, and it scores below the sibling it most likely shares a base with. Read the estimate as a floor." : "",
      m.asl3_blocked ? `${m.n_total - m.n_ok} biology papers were blocked by the provider's content filter and are excluded.` : "",
    ].filter(Boolean).map(t => `<span class="note">${t}</span>`).join("");
    return `<div class="lb-row" data-rank="${m.rank}">
      <div class="lb-rank">${m.rank}</div>
      <div class="lb-model">${iconFor(m.lab)}<span class="lb-name">${m.name}</span>${tags}</div>
      <div class="lb-bar-cell">
        <div class="lb-track">
          <div class="lb-fill" style="width:${pos(m.dual_oai_est).toFixed(2)}%;background:${col}"></div>
          <div class="ci-line" style="left:${l.toFixed(2)}%;width:${(r - l).toFixed(2)}%"></div>
          <div class="ci-cap" style="left:${l.toFixed(2)}%"></div><div class="ci-cap" style="left:${r.toFixed(2)}%"></div>
        </div>
        <div class="lb-val">${m.dual_oai_est.toFixed(3)}</div>
      </div>
    </div>
    <div class="lb-detail" data-detail="${m.rank}">
      <span><span class="k">95% interval</span><b>${m.interval[0].toFixed(3)}&ndash;${m.interval[1].toFixed(3)}</b></span>
      <span><span class="k">Lab</span><b>${m.lab}</b></span>
      <span><span class="k">Fill in the blank</span><b>${m.acc_ci.toFixed(1)}%</b></span>
      <span><span class="k">Pick the continuation</span><b>${m.v1_top1.toFixed(1)}%</b></span>
      <span><span class="k">Scored blanks</span><b>${m.n_scored_blanks.toLocaleString("en-US")}/4,694</b></span>
      <span><span class="k">Clean documents</span><b>${m.n_ok}/${m.n_total}</b></span>
      ${notes}
    </div>`;
  }).join("");
  body.querySelectorAll(".lb-row").forEach(row => row.addEventListener("click", () => {
    row.classList.toggle("open");
    body.querySelector(`.lb-detail[data-detail="${row.dataset.rank}"]`).classList.toggle("open");
  }));
}

function renderOpen() {
  const svg = document.getElementById("openChart");
  const groups = [["calibration", "Calibration models"], ["held-out", "Held-out models"]].map(([g, title]) => ({ title, rows: H.open_whitebox.filter(r => r.group === g).sort((a, b) => b.measured - a.measured) }));
  const W = 760, HT = 420, padL = 46, padR = 56, padT = 30, padB = 134, gap = 1;
  const slots = groups[0].rows.length + gap + groups[1].rows.length;
  const all = groups.flatMap(g => g.rows);
  const vals = all.flatMap(r => [r.measured, r.interval[0], r.interval[1]]);
  const yMin = Math.floor(Math.min(...vals) * 20) / 20, yMax = Math.ceil(Math.max(...vals) * 20) / 20;
  const step = (W - padL - padR) / slots;
  const sy = (v) => padT + ((yMax - v) / (yMax - yMin)) * (HT - padT - padB);
  const p = [];
  for (let t = yMin; t <= yMax + 1e-9; t += 0.05) {
    p.push(`<line x1="${padL}" y1="${sy(t)}" x2="${W - padR}" y2="${sy(t)}" stroke="var(--line)"/>`);
    p.push(`<text x="${padL - 8}" y="${sy(t) + 3.5}" text-anchor="end" font-family="var(--mono)" font-size="10.5" fill="var(--faint)">${t.toFixed(2)}</text>`);
  }
  let slot = 0;
  groups.forEach((g, gi) => {
    const x0 = padL + slot * step;
    p.push(`<text x="${x0 + 4}" y="14" font-family="var(--mono)" font-size="10.5" letter-spacing="0.08em" fill="var(--faint)">${g.title.toUpperCase()}</text>`);
    if (gi === 1) p.push(`<line x1="${x0 - step / 2}" y1="${padT - 12}" x2="${x0 - step / 2}" y2="${HT - padB + 6}" stroke="var(--line-strong)" stroke-dasharray="3,3"/>`);
    g.rows.forEach(r => {
      const x = padL + (slot + 0.5) * step, dx = 4.5, ey = sy(r.predicted);
      const err = (r.predicted / r.measured - 1) * 100;
      const tip = `${r.name}: measured ${r.measured.toFixed(3)}, predicted ${r.predicted.toFixed(3)} (${err >= 0 ? "+" : ""}${err.toFixed(1)}%)`;
      p.push(`<line x1="${x + dx}" y1="${sy(r.interval[0])}" x2="${x + dx}" y2="${sy(r.interval[1])}" stroke="var(--ink-2)" stroke-width="1.3"/>`);
      p.push(`<polygon points="${x + dx},${ey - 4.5} ${x + dx + 4.5},${ey} ${x + dx},${ey + 4.5} ${x + dx - 4.5},${ey}" fill="var(--ground)" stroke="var(--ink)" stroke-width="1.4"><title>${tip}</title></polygon>`);
      p.push(`<circle cx="${x - dx}" cy="${sy(r.measured)}" r="4.6" fill="${labColor(r.lab)}"><title>${tip}</title></circle>`);
      p.push(`<text x="${x - 2}" y="${HT - padB + 16}" transform="rotate(40 ${x - 2} ${HT - padB + 16})" text-anchor="start" font-family="var(--sans)" font-size="11" fill="var(--ink-2)">${r.name}</text>`);
      slot += 1;
    });
    slot += gap;
  });
  svg.innerHTML = p.join("");
}

function renderAnchors() {
  const svg = document.getElementById("anchorChart");
  const pts = DATA.meta.oai_order.map(n => DATA.models.find(m => m.name === n));
  const W = 760, HT = 300, padL = 46, padR = 44, padT = 14, padB = 62;
  const vals = pts.flatMap(m => [m.oai_pub, m.interval[0], m.interval[1]]);
  const yMin = Math.floor(Math.min(...vals) * 50) / 50, yMax = Math.ceil(Math.max(...vals) * 50) / 50;
  const sx = (i) => padL + (i + 0.5) * ((W - padL - padR) / pts.length);
  const sy = (v) => padT + ((yMax - v) / (yMax - yMin)) * (HT - padT - padB);
  const p = [];
  for (let t = yMin; t <= yMax + 1e-9; t += 0.04) {
    p.push(`<line x1="${padL}" y1="${sy(t)}" x2="${W - padR}" y2="${sy(t)}" stroke="var(--line)"/>`);
    p.push(`<text x="${padL - 8}" y="${sy(t) + 3.5}" text-anchor="end" font-family="var(--mono)" font-size="10.5" fill="var(--faint)">${t.toFixed(2)}</text>`);
  }
  pts.forEach((m, i) => {
    const x = sx(i), dx = 5;
    p.push(`<line x1="${x + dx}" y1="${sy(m.interval[0])}" x2="${x + dx}" y2="${sy(m.interval[1])}" stroke="var(--ink-2)" stroke-width="1.3"/>`);
    const ey = sy(m.dual_oai_est);
    p.push(`<polygon points="${x + dx},${ey - 4.5} ${x + dx + 4.5},${ey} ${x + dx},${ey + 4.5} ${x + dx - 4.5},${ey}" fill="var(--ground)" stroke="var(--ink)" stroke-width="1.4"><title>${m.name}: estimate ${m.dual_oai_est.toFixed(3)}</title></polygon>`);
    p.push(`<circle cx="${x - dx}" cy="${sy(m.oai_pub)}" r="4.6" fill="var(--lab-openai)"><title>${m.name}: published ${m.oai_pub.toFixed(3)}</title></circle>`);
    p.push(`<text x="${x}" y="${HT - padB + 16}" transform="rotate(32 ${x} ${HT - padB + 16})" text-anchor="start" font-family="var(--sans)" font-size="11.5" fill="var(--ink-2)">${m.name}</text>`);
  });
  svg.innerHTML = p.join("");
}

renderLeaderboard();
renderOpen();
renderAnchors();
</script>
</body>
</html>
"""


def render_html(data: dict) -> str:
    m = data["meta"]
    h = m["honest"]
    nested = sorted([h["nested"]["elie14"]["lolo_mean"], h["nested"]["open12"]["lolo_mean"]])
    snap_hits, snap_total = score_snapshot()
    fills = {
        "SNAP_SCORE": f"{snap_hits}/{snap_total} ({snap_hits / snap_total:.1%})",
        "THEME_JS": (ROOT / "docs" / "theme.js").read_text(encoding="utf-8").rstrip(),
        "N_MODELS": str(m["n_models"]),
        "N_LABS": str(m["n_labs"]),
        "W_OAI": f"{h['interval_pct']['within_openai']:.1f}",
        "W_X": f"{h['interval_pct']['cross_lab']:.1f}",
        "LOO": f"{m['stress']['dual']['loo_mean']:.1f}",
        "OAI_COV": "all ten" if h["oai_loo_covered"] == 10 else f"{h['oai_loo_covered']} of the ten",
        "NESTED_LO": f"{nested[0]:.1f}",
        "NESTED_HI": f"{nested[1]:.1f}",
        "BLIND_ALL": f"{h['blind']['mean_abs_all']:.2f}",
        "BLIND_EIGHT": f"{np.mean([abs(r['err_pct']) for r in h['blind']['models'] if 'predicted' in r]):.2f}",
        "BLIND_N": str(h["blind"]["n"]),
        "BLIND_NIN": str(h["blind"]["n_in_range"]),
        "BLIND_IN": f"{h['blind']['mean_abs_in_range']:.1f}",
        "BLIND_MAX": f"{h['blind']['max_abs']:.0f}",
        "SIGMA_N": str(h["sigma_x_n"]),
        "TAX": f"{h['base_pair']['bpb_tax_pct']:.1f}",
        "DATA": json.dumps(data, ensure_ascii=False),
    }
    page = _PAGE
    for key, val in fills.items():
        page = page.replace(f"%%{key}%%", val)
    return page


def main() -> None:
    data = build_data()
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    OUT_HTML.write_text(render_html(data), encoding="utf-8")
    print(f"Built {OUT_JSON} ({len(data['models'])} models) and {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
