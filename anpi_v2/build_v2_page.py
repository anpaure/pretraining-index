"""Build ANPI v2 calibrated JSON and the public page (`docs/v2.html`).

The JSON carries every calibration and stress-test result (OpenAI-10 hold-outs, Elie-14 and
Tinker-12 open-weight validation, nested cross-lab error, held-out blind test). The page shows
only the ranking with 95% intervals, a short accuracy section and the method.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2.calibration import ANTHROPIC_LOSS, ANTHROPIC_SOURCE, OPENAI_LOSS, PUBLISHED_SCALES, anchor_scaling, score_axes, LIVE_MIX, MIXES, OAI_ASC, eval_open12, fit_ols_log, fit_shared_slope_wls, predict_ols_log, predict_shared_log, stress_suite
from anpi_v2 import evidence, version_picker
from pplx_protocol_a.rank_stats import spearman
from anpi_v2.cloze_scoring import Score, clustered_se, domain_rates, score_rows, scoring_bank
from anpi_v2.blind_validation import BASE_PAIR, INDEXED_MODEL_ID, load_blind_inputs

from anpi_v2 import V1_CAL_PATH, V2_SUMMARY_PATH, V2_TRACE_DIR

OUT_JSON = ROOT / "runs" / "anpi_v2_calibrated.json"
OUT_HTML = ROOT / "docs" / "v2.html"

_NORM = NormalDist()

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


def compute_paired_h2h(models: list[dict]) -> list[dict]:
    def load_map(mid: str) -> dict[str, Score]:
        slug = mid.replace("/", "__").replace(":", "_")
        p = V2_TRACE_DIR / f"{slug}.jsonl"
        return score_rows(evidence.rows(p))

    by_name = {m["name"]: m for m in models}
    pairs = [
        ("GPT-6.3 Astra", "GPT-6.2 Astra"),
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
    feat = {n: score_axes(v2_by[n]["acc_ci"], v1[n]["auc"], v1[n]["top1_pct"] / 100)
            for n in all_names}
    raw_cl = {n: float(f[0]) for n, f in feat.items()}
    raw_v1 = {n: float(f[1]) for n, f in feat.items()}
    raw_t1 = {n: float(f[2]) for n, f in feat.items()}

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

    def x_code(nm: str) -> float:
        return math.log(1.0 - float(v2_by[nm]["domains"]["code"]))

    oai_names = list(OPENAI_LOSS)
    oai_ys = np.array([OPENAI_LOSS[n] for n in oai_names], dtype=float)
    ox_dual = np.array([x_dual(n) for n in oai_names], dtype=float)
    ox_cloze = np.array([x_cloze(n) for n in oai_names], dtype=float)
    ox_v1 = np.array([x_v1(n) for n in oai_names], dtype=float)

    dual_lo, dual_hi = min(ox_dual), max(ox_dual)
    cloze_lo, cloze_hi = min(ox_cloze), max(ox_cloze)
    v1_lo, v1_hi = min(ox_v1), max(ox_v1)

    # Resolve all published frontier scales from PUBLISHED_SCALES (OpenAI, Anthropic, and any future labs).
    scale_losses: dict[str, dict[str, float]] = {}
    scale_inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    scale_bounds: dict[str, tuple[float, float]] = {}
    for spec in PUBLISHED_SCALES:
        key = spec["key"]
        losses = {n: float(v1[n]["oai_bpb"]) for n in spec["order"]} if spec["losses"] is None else dict(spec["losses"])
        xs = np.array([x_dual(n) for n in spec["order"]], dtype=float)
        ys = np.array([losses[n] for n in spec["order"]], dtype=float)
        scale_losses[key] = losses
        scale_inputs[key] = (xs, ys)
        scale_bounds[key] = (float(min(xs)), float(max(xs)))

    shared_fit = fit_shared_slope_wls(scale_inputs)
    fit_oai_dual = shared_fit["ols"]["openai"]
    fit_oai_cloze = fit_ols_log(ox_cloze, oai_ys)
    fit_oai_v1 = fit_ols_log(ox_v1, oai_ys)

    # Frontier Code mode: shared-slope WLS on code-only cloze ln(1 - code_acc) across published labs
    code_inputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    code_bounds: dict[str, tuple[float, float]] = {}
    for spec in PUBLISHED_SCALES:
        key = spec["key"]
        cxs = np.array([x_code(n) for n in spec["order"]], dtype=float)
        cys = scale_inputs[key][1]
        code_inputs[key] = (cxs, cys)
        code_bounds[key] = (float(min(cxs)), float(max(cxs)))
    code_shared_fit = fit_shared_slope_wls(code_inputs)
    code_holdouts: dict[str, list[dict]] = {}
    for spec in PUBLISHED_SCALES:
        key = spec["key"]
        cxs, cys = code_inputs[key]
        c_rows = []
        for i, name in enumerate(spec["order"]):
            keep = np.arange(len(cxs)) != i
            sub_in = dict(code_inputs)
            sub_in[key] = (cxs[keep], cys[keep])
            cfit = fit_shared_slope_wls(sub_in)["labs"][key]
            cpred, civ = predict_shared_log(cfit, float(cxs[i]))
            cmeas = float(cys[i])
            c_rows.append({
                "name": name, "measured": cmeas, "predicted": round(cpred, 6), "interval": civ,
                "error_pct": round(100 * (cpred / cmeas - 1), 5),
            })
        code_holdouts[key] = c_rows

    scale_holdouts: dict[str, list[dict]] = {}
    scale_stress: dict[str, dict] = {}
    for spec in PUBLISHED_SCALES:
        key = spec["key"]
        xs, ys = scale_inputs[key]
        holdouts = []
        for i, name in enumerate(spec["order"]):
            keep = np.arange(len(xs)) != i
            sub_inputs = dict(scale_inputs)
            sub_inputs[key] = (xs[keep], ys[keep])
            fit = fit_shared_slope_wls(sub_inputs)["labs"][key]
            prediction, interval = predict_shared_log(fit, float(xs[i]))
            measured = float(ys[i])
            holdouts.append({
                "name": name, "measured": measured, "predicted": round(prediction, 6), "interval": interval,
                "error_pct": round(100 * (prediction / measured - 1), 5),
            })
        scale_holdouts[key] = holdouts
        scale_stress[key] = {
            "dual": stress_suite(xs, ys),
            "cloze": stress_suite(np.array([x_cloze(n) for n in spec["order"]], dtype=float), ys),
            "v1": stress_suite(np.array([x_v1(n) for n in spec["order"]], dtype=float), ys),
        }

    oai_holdouts = scale_holdouts["openai"]
    ant_holdouts = scale_holdouts["anthropic"]
    ant_fit_ols = shared_fit["ols"]["anthropic"]
    ant_stress = scale_stress["anthropic"]
    stress = scale_stress["openai"]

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
    lab_of = {nm: v1[nm]["lab"] for nm in all_names}
    w_live = np.array(MIXES[LIVE_MIX])

    def z_params(*excluded_labs: str) -> tuple[np.ndarray, np.ndarray]:
        return anchor_scaling(feat, anch29, lab_of, *excluded_labs)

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
            inner_scaling = {lab: z_params(hl, lab) for lab in {lab_of[n] for n in tr}}
            best = min(MIXES, key=lambda k: pct_abs(lolo_fixed(tr, ys, np.array(MIXES[k]), inner_scaling.__getitem__)))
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
        row = {"name": b_in["name"], "lab": b_in["lab"], "kind": b_in["kind"], "measured": round(b_in["wb_bpb"], 4)}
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
    # Cross-lab scatter in code-cloze x units (lab-held-out across Elie-14 + Open-12)
    code_rx = []
    for ds_names, ds_y in ((elie14_names, elie_y), (open12_names, open_y)):
        for hl in sorted(set(lab_of[n] for n in ds_names)):
            tr = [n for n in ds_names if lab_of[n] != hl]
            fold_c = fit_ols_log(np.array([x_code(n) for n in tr]), np.array([ds_y[n] for n in tr]))
            for n in ds_names:
                if lab_of[n] == hl:
                    pred_c, _ = predict_ols_log(fold_c, x_code(n))
                    code_rx.append((math.log(pred_c) - math.log(ds_y[n])) / fold_c["b"])
    sigma_x_code = float(np.sqrt(np.mean(np.square(code_rx))))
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
        },
    }

    honest["oai_loo_covered"] = sum(
        r["interval"][0] <= r["measured"] <= r["interval"][1] for r in oai_holdouts
    )
    honest["oai_loo_mape_shared"] = round(float(np.mean([abs(r["error_pct"]) for r in oai_holdouts])), 5)

    # Assemble all models
    models_out = []
    for r in v2_raw["models"]:
        nm = r["name"]
        m1 = v1[nm]
        xd = x_dual(nm)
        xc = x_cloze(nm)
        xv = x_v1(nm)
        xdt = x_dual_t1(nm)
        per_scale = {}
        per_code_scale = {}
        xcd = x_code(nm)
        for spec in PUBLISHED_SCALES:
            key = spec["key"]
            same = m1["lab"] == spec["lab"]
            est, iv = predict_shared_log(shared_fit["labs"][key], xd, None if same else sigma_x)
            lo_s, hi_s = scale_bounds[key]
            per_scale[key] = {
                "est": round(est, spec["digits"] + 1 if spec["digits"] < 4 else 4),
                "pub": scale_losses[key].get(nm),
                "extrap": not (lo_s <= xd <= hi_s),
                "interval": iv,
                "interval_kind": f"within-{key}" if same else "cross-lab",
            }
            cest, civ = predict_shared_log(code_shared_fit["labs"][key], xcd, None if same else sigma_x_code)
            clo_s, chi_s = code_bounds[key]
            per_code_scale[key] = {
                "est": round(cest, spec["digits"] + 1 if spec["digits"] < 4 else 4),
                "pub": scale_losses[key].get(nm),
                "extrap": not (clo_s <= xcd <= chi_s),
                "interval": civ,
                "interval_kind": f"within-{key}" if same else "cross-lab",
            }
        oai_dual_est, oai_interval = per_scale["openai"]["est"], per_scale["openai"]["interval"]
        ant_est, ant_interval = per_scale["anthropic"]["est"], per_scale["anthropic"]["interval"]
        same_oai = m1["lab"] == "OpenAI"
        same_ant = m1["lab"] == "Anthropic"
        _, oai_dual_ci = predict_ols_log(fit_oai_dual, xd)
        oai_cloze_est, oai_cloze_ci = predict_ols_log(fit_oai_cloze, xc)
        oai_v1_est, oai_v1_ci = predict_ols_log(fit_oai_v1, xv)
        is_oai_pub = nm in OPENAI_LOSS
        pub_oai = float(OPENAI_LOSS[nm]) if is_oai_pub else None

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
            "x_code": round(xcd, 4),
            "scales": per_scale,
            "code_scales": per_code_scale,
            "ant_pub": ANTHROPIC_LOSS.get(nm),
            "dual_ant_est": round(ant_est, 4),
            "dual_ant_extrap": per_scale["anthropic"]["extrap"],
            "ant_interval": ant_interval,
            "ant_interval_kind": "within-anthropic" if same_ant else "cross-lab",
            "oai_pub": pub_oai,
            "oai_exact": is_oai_pub,
            "dual_oai": round(pub_oai if is_oai_pub else oai_dual_est, 4),
            "dual_oai_est": round(oai_dual_est, 4),
            "dual_oai_ci": oai_dual_ci,
            "dual_oai_extrap": not (dual_lo <= xd <= dual_hi),
            "interval": oai_interval,
            "interval_kind": "within-openai" if same_oai else "cross-lab",
            "floor": nm in FLOOR_MODELS,
            "cloze_oai": round(pub_oai if is_oai_pub else oai_cloze_est, 4),
            "cloze_oai_est": round(oai_cloze_est, 4),
            "cloze_oai_ci": oai_cloze_ci,
            "cloze_oai_extrap": not (cloze_lo <= xc <= cloze_hi),
            "v1_oai": round(pub_oai if is_oai_pub else oai_v1_est, 4),
            "v1_oai_est": round(oai_v1_est, 4),
            "v1_oai_ci": oai_v1_ci,
            "v1_oai_extrap": not (v1_lo <= xv <= v1_hi),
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
    half_pct = lambda iv: (iv[1] / iv[0]) ** 0.5 * 100.0 - 100.0
    scales_meta = []
    for spec in PUBLISHED_SCALES:
        key = spec["key"]
        h_rows = scale_holdouts[key]
        w_within = round(float(np.median([half_pct(mo["scales"][key]["interval"]) for mo in models_out if mo["scales"][key]["interval_kind"] == f"within-{key}"])), 1)
        w_cross = round(float(np.median([half_pct(mo["scales"][key]["interval"]) for mo in models_out if mo["scales"][key]["interval_kind"] == "cross-lab"])), 1)
        scales_meta.append({
            "key": key,
            "lab": spec["lab"],
            "label": spec["label"],
            "source": spec["source"],
            "digits": spec["digits"],
            "bar_weak": spec["bar_weak"],
            "bar_strong": spec["bar_strong"],
            "chart_step": spec["chart_step"],
            "chart_tick": spec["chart_tick"],
            "fit": shared_fit["labs"][key],
            "fit_ols": shared_fit["ols"][key],
            "holdouts": h_rows,
            "stress": scale_stress[key],
            "loo_mape": round(float(np.mean([abs(r["error_pct"]) for r in h_rows])), 5),
            "loo_mape_ols": scale_stress[key]["dual"]["loo_mean"],
            "loo_covered": sum(r["interval"][0] <= r["measured"] <= r["interval"][1] for r in h_rows),
            "interval_within_pct": w_within,
            "interval_cross_pct": w_cross,
        })
    code_scales_meta = []
    for spec in PUBLISHED_SCALES:
        key = spec["key"]
        ch_rows = code_holdouts[key]
        cw_within = round(float(np.median([half_pct(mo["code_scales"][key]["interval"]) for mo in models_out if mo["code_scales"][key]["interval_kind"] == f"within-{key}"])), 1)
        cw_cross = round(float(np.median([half_pct(mo["code_scales"][key]["interval"]) for mo in models_out if mo["code_scales"][key]["interval_kind"] == "cross-lab"])), 1)
        code_scales_meta.append({
            "key": key,
            "lab": spec["lab"],
            "label": spec["label"],
            "source": spec["source"],
            "digits": spec["digits"],
            "bar_weak": spec["bar_weak"],
            "bar_strong": spec["bar_strong"],
            "chart_step": spec["chart_step"],
            "chart_tick": spec["chart_tick"],
            "fit": code_shared_fit["labs"][key],
            "fit_ols": code_shared_fit["ols"][key],
            "holdouts": ch_rows,
            "loo_mape": round(float(np.mean([abs(r["error_pct"]) for r in ch_rows])), 5),
            "loo_covered": sum(r["interval"][0] <= r["measured"] <= r["interval"][1] for r in ch_rows),
            "interval_within_pct": cw_within,
            "interval_cross_pct": cw_cross,
        })
    code_scales_meta[0]["additional_source"] = "https://x.com/_aidan_clark_/status/2129076217538367724"
    honest["interval_pct"] = {
        "within_openai": scales_meta[0]["interval_within_pct"],
        "cross_lab": scales_meta[0]["interval_cross_pct"],
        "within_anthropic": scales_meta[1]["interval_within_pct"],
        "cross_lab_anthropic": scales_meta[1]["interval_cross_pct"],
    }

    # Global v1 vs v2 correlation
    v1_aucs = np.array([m["v1_auc"] for m in models_out])
    v2_accs = np.array([m["acc_ci"] for m in models_out])
    global_corr = {
        "r": round(float(np.corrcoef(v1_aucs, v2_accs)[0, 1]), 4),
        "rho": round(spearman(v1_aucs, v2_accs), 4),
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
            "scales": scales_meta,
            "code_scales": code_scales_meta,
            "shared_frontier_fit": shared_fit,
            "code_shared_fit": code_shared_fit,
            "oai_holdouts": oai_holdouts,
            "anthropic": {
                "source": ANTHROPIC_SOURCE, "fit": shared_fit["ant"], "fit_ols": ant_fit_ols,
                "holdouts": ant_holdouts, "stress": ant_stress,
                "loo_mape": round(float(np.mean([abs(r["error_pct"]) for r in ant_holdouts])), 5),
                "loo_mape_ols": ant_stress["dual"]["loo_mean"],
            },
            "oai_order": oai_names,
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


def render_html(data: dict) -> str:
    m = data["meta"]
    h = m["honest"]
    nested = sorted([h["nested"]["elie14"]["lolo_mean"], h["nested"]["open12"]["lolo_mean"]])
    fills = {
        "ICON": "",
        "VERSION": 'v2',
        "CITE_CSS": "",
        "CITE_LINK": "",
        "CITATION": "",
        "FLOOR_MODELS": "o3, GPT-5.1 Codex and GPT-5.2 Codex",
        "HARD_CHART": "",
        "GENERAL_CORPUS": "the 1,000-document corpus",
        "SENSITIVITY": "",
        "RANK_COUNT": "",
        "DEFAULT_MODE": 'general',
        "SCALES": 'scales',
        "SIGMA": '(H.sigma_x || 0.2408)',
        "WRITEUP_LABEL": 'Writeup',
        "TECHNICAL": 'Technical writeup',
        "STAT_COLUMNS": "4",
        "V2_TRIAL_CARD": (
            '    <div class="stat"><div class="k">Held-out test</div><div class="v">%%BLIND_ALL%%%</div>'
            '<div class="s">mean absolute percentage error on %%BLIND_N%% held-out open models</div></div>\n'
        ),
        "V2_HOLDOUT": (Path(__file__).with_name("templates") / "v2_holdout.html").read_text(encoding="utf-8"),
        "V2_CHART": ', ["openHeldOutChart", "held-out"]',
        "CODE_COUNT": '694',
        "CODE_METRIC": " and ".join(f"{v['loo_mape']:.2f}% {v['label']}" for v in m["code_scales"]) + " leave-one-model-out error",
        "LOLO_STAT": f"{nested[0]:.1f}&ndash;{nested[1]:.1f}%",
        "LOLO_COHORTS": 'Elie-14 &amp; Tinker-12',
        "CALIBRATION": 'On open-weight models whose general-text perplexity we can measure directly, holding out one entire lab at a time misses by %%NESTED_LO%%&ndash;%%NESTED_HI%%% on average.',
        "DOCS": '500 November 2026 documents. Score up to 4,694 of the 5,000 blank predictions.',
        "BANK": 'Pool correct answers over retained blanks within each domain and average the five domain accuracies. Code contributes 20% using 694 blanks.',
        "UNCERTAINTY": 'Other labs add the cross-lab error measured on %%SIGMA_N%% lab-held-out checks of open-weight models.',
        "BLOCKED": 'm.n_total - m.n_ok',
        "HARD_NOTE": '',
        "READING": 'Differences within one lab are reliable to about 1%. Across labs, the order of models with overlapping intervals is not settled.',
        "MAX_BLANKS": '4,694',
        "OAI_N": str(m["oai_fits"]["dual"]["n"]),
        "ANT_COV": str(sum(r["interval"][0] <= r["measured"] <= r["interval"][1]
                           for r in m["anthropic"]["holdouts"])),
        "ANT_SOURCE": m["anthropic"]["source"],
        "ANT_N": str(m["anthropic"]["fit"]["n"]),
        "ANT_LOO": f"{m['anthropic']['loo_mape']:.2f}",
        "THEME_JS": (ROOT / "docs" / "theme.js").read_text(encoding="utf-8").rstrip(),
        "N_MODELS": str(m["n_models"]),
        "N_LABS": str(m["n_labs"]),
        "N_SCALES": str(len(m["scales"])),
        "W_OAI": f"{h['interval_pct']['within_openai']:.1f}",
        "W_X": f"{h['interval_pct']['cross_lab']:.1f}",
        "LOO": f"{h['oai_loo_mape_shared']:.2f}",
        "OAI_COV": str(h["oai_loo_covered"]),
        "NESTED_LO": f"{nested[0]:.1f}",
        "NESTED_HI": f"{nested[1]:.1f}",
        "BLIND_ALL": f"{h['blind']['mean_abs_all']:.2f}",
        "BLIND_EIGHT": f"{np.mean([abs(r['err_pct']) for r in h['blind']['models'] if 'predicted' in r]):.2f}",
        "BLIND_N": str(h["blind"]["n"]),
        "BLIND_NIN": str(h["blind"]["n_in_range"]),
        "BLIND_IN": f"{h['blind']['mean_abs_in_range']:.1f}",
        "BLIND_MAX": f"{h['blind']['max_abs']:.0f}",
        "SIGMA_N": str(h["sigma_x_n"]),
        "SERVED_LIMIT": (
            "These tests measure the served model. On full documents, the served Qwen3.5-9B had "
            f"{h['base_pair']['bpb_tax_pct']:.1f}% higher BPB than its base model."
        ),
        "DATA": json.dumps(data, ensure_ascii=False),
    }
    return render_template(fills)


def render_template(fills: dict[str, str]) -> str:
    page = (Path(__file__).with_name("templates") / "leaderboard.html").read_text(encoding="utf-8")
    for key, val in (version_picker(fills["VERSION"]) | fills).items():
        page = page.replace(f"%%{key}%%", val)
    return page


def main() -> None:
    data = build_data()
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    OUT_HTML.write_text(render_html(data), encoding="utf-8")
    print(f"Built {OUT_JSON} ({len(data['models'])} models) and {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
