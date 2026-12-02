"""Every number quoted in WRITEUP.md that is not already in `runs/anpi_v2_calibrated.json`.

Recomputed from saved traces and white-box files under the official 4,694-blank scoring rule:
mix comparison on each validation set, OpenAI hold-outs including o3, same-base pairs, frontier
sampling noise and axis disagreement, and the white-box floor analysis.

    python3 -m anpi_v2.writeup_numbers   ->  runs/anpi_v2_writeup_numbers.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from anpi_v2.blind_validation import WB_DIR, load_blind_inputs
from anpi_v2.build_v2_page import MIXES, OAI_ASC, V1_CAL_PATH, V2_SUMMARY_PATH, V2_TRACE_DIR, fit_ols_log, predict_ols_log
from anpi_v2.cloze_scoring import score_rows

ROOT = Path(__file__).resolve().parent.parent
CAL_PATH = ROOT / "runs" / "anpi_v2_calibrated.json"
OUT_PATH = ROOT / "runs" / "anpi_v2_writeup_numbers.json"
V1_TRACE_DIR = ROOT / "runs" / "anpaure_v1_traces"
WB_ANCHOR_DIR = ROOT / "runs" / "bpb_tinker"
N, S2, LN2 = NormalDist(), math.sqrt(2.0), math.log(2.0)
DOMAINS = ("code", "essays", "news", "papers", "reference")
O3_BASE = 0.902  # OpenAI states o3 shares the GPT-4.1 base

# (reference, variant, how the shared base is known)
SAME_BASE_PAIRS = [
    ("GPT-5", "GPT-5.1", "both published at 0.893"),
    ("GPT-4.1", "o3", "both published at 0.902; o3 run with forced no-reasoning"),
    ("GPT-5.4", "GPT-5.3 Codex", "presumed same generation"),
    ("GPT-5.2", "GPT-5.2 Codex", "presumed; Codex run with forced no-reasoning"),
    ("GPT-5.1", "GPT-5.1 Codex", "presumed; Codex run with forced no-reasoning"),
]
FRONTIER_PAIRS = [
    ("Claude Fable 5.2", "Gemini 4 Carbon"), ("Claude Fable 5.2", "GPT-6.2 Astra"), ("Gemini 4 Carbon", "GPT-6.2 Astra"),
    ("GPT-6.2 Astra", "Gemini 4 Argon"), ("GPT-6.2 Astra", "GPT-6 Astra"), ("Gemini 4 Carbon", "Gemini 4 Neon"),
    ("Claude Fable 5.2", "Claude Opus 5.5"), ("GPT-6 Astra", "GPT-6.1 Sol"),
]
WB_NAME = {  # white-box calibration files -> index names
    "Qwen__Qwen3.8-27B": "Qwen3.8-27B", "deepseek-ai__DeepSeek-V4.1-Flash-1017_peft_262144": "DeepSeek V4.1 Flash (1017)",
    "moonshotai__Kimi-K2.6": "Kimi K2.6", "moonshotai__Kimi-K3.1-Pro_peft_262144": "Kimi K3.1 Pro",
    "nvidia__NVIDIA-Nemotron-3-Super-120B-A12B-BF16": "Nemotron 3 Super Base", "nvidia__NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "Nemotron 3 Ultra Base",
    "nvidia__NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemotron 3.5 Lightning", "thinkingmachines__Inkling-2-Mini_peft_65536_free": "Inkling 2 Mini",
    "thinkingmachines__Inkling-2-Small": "Inkling 2 Small", "thinkingmachines__Inkling": "Inkling",
    "zai-org__GLM-5.3-Flash_peft_262144": "GLM-5.3 Flash", "zai-org__GLM-5.3_peft_262144": "GLM-5.3",
}
BLIND_SLUG = {
    "DeepSeek V4.1 Flash": "deepseek-ai__DeepSeek-V4.1-Flash_peft_262144", "Qwen3.5-397B": "Qwen__Qwen3.5-397B-A17B",
    "Qwen3.6-35B": "Qwen__Qwen3.6-35B-A3B", "Qwen3.5-9B": "Qwen__Qwen3.5-9B", "Qwen3.5-4B": "Qwen__Qwen3.5-4B", "Qwen3-8B": "Qwen__Qwen3-8B",
    "Nemotron 3.5 Super VL": "nvidia__NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
    "Qwen3.5-9B Base": "Qwen__Qwen3.5-9B-Base", "Qwen3.5-35B Base": "Qwen__Qwen3.5-35B-A3B-Base",
}


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def _mape(pred_ln: np.ndarray, true_ln: np.ndarray) -> float:
    return float(np.mean(np.abs(np.exp(pred_ln - true_ln) - 1.0)) * 100.0)


def _loo(x: np.ndarray, ly: np.ndarray) -> np.ndarray:
    """Leave-one-out signed ln residuals of a straight-line fit."""
    out = np.zeros(len(x))
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        b, a = np.polyfit(x[keep], ly[keep], 1)
        out[i] = a + b * x[i] - ly[i]
    return out


def compute() -> dict:
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    by = {m["name"]: m for m in cal["models"]}
    v1 = {m["name"]: m for m in json.loads(V1_CAL_PATH.read_text(encoding="utf-8"))["models"]}
    summ = {}
    for r in json.loads(V2_SUMMARY_PATH.read_text(encoding="utf-8"))["models"]:
        summ[r["name"] if r["name"] in v1 else r["name"].replace(" Base", "")] = r
    names = [m["name"] for m in cal["models"]]
    lab = {n: by[n]["lab"] for n in names}
    feat = {n: np.array([math.log(1.0 - summ[n]["acc_ci"]), -S2 * N.inv_cdf(v1[n]["auc"]), -N.inv_cdf(v1[n]["top1_pct"] / 100.0)]) for n in names}

    elie = [n for n in names if by[n]["is_elie"]]
    open12 = [n for n in names if by[n]["anpi_exact"] and "gpt-oss" not in n]
    anch29 = sorted(set(OAI_ASC) | set(elie) | {n for n in names if by[n]["anpi_exact"] and not by[n]["template_bypass"]})
    y_elie = {n: by[n]["elie_bpb"] for n in elie}
    y_open = {n: by[n]["anpi_bpb"] for n in open12}
    oai_ly = np.log([by[n]["oai_pub"] for n in OAI_ASC])

    def z_params(excl_lab: str | None = None):
        mat = np.array([feat[n] for n in anch29 if lab[n] != excl_lab])
        return mat.mean(0), mat.std(0, ddof=1)

    frozen = z_params()

    def xval(f: np.ndarray, w, zp=frozen) -> float:
        return float(np.dot(w, (f - zp[0]) / zp[1]))

    def lolo(group: list[str], ys: dict[str, float], w) -> float:
        res = []
        for hl in sorted(set(lab[n] for n in group)):
            zp = z_params(hl)
            tr = [n for n in group if lab[n] != hl]
            b, a = np.polyfit([xval(feat[n], w, zp) for n in tr], [math.log(ys[n]) for n in tr], 1)
            res += [a + b * xval(feat[n], w, zp) - math.log(ys[n]) for n in group if lab[n] == hl]
        return _mape(np.array(res), np.zeros(len(res)))

    blind = [b for b in load_blind_inputs() if b["kind"] in ("scored", "indexed")]
    idx_by_id = {m["model_id"]: m["name"] for m in cal["models"]}
    for b in blind:
        if b["kind"] == "indexed":
            b["feat"] = feat[idx_by_id["nvidia/nemotron-3.5-super-vl"]]
        else:
            b["feat"] = np.array([math.log(1.0 - b["acc"]), -S2 * N.inv_cdf(b["auc"]), -N.inv_cdf(b["top1"])])
    lo, hi = min(y_open.values()), max(y_open.values())

    def oai_est(n: str, w, fit) -> float:
        return math.exp(fit[0] + fit[1] * xval(feat[n], w))

    # ---- 1. Every candidate mix on every validation set -------------------------------------
    mixes = {}
    for mix, w in MIXES.items():
        ox = np.array([xval(feat[n], w) for n in OAI_ASC])
        b_o, a_o = np.polyfit(ox, oai_ly, 1)
        b_u, a_u = np.polyfit(ox[:8], oai_ly[:8], 1)
        b_t, a_t = np.polyfit([xval(feat[n], w) for n in open12], [math.log(y_open[n]) for n in open12], 1)
        be = {b["name"]: (math.exp(a_t + b_t * xval(b["feat"], w)) / b["wb_bpb"] - 1.0) * 100.0 for b in blind}
        mixes[mix] = {
            "weights": list(w),
            "oai_r": round(float(np.corrcoef(ox, oai_ly)[0, 1]), 4),
            "oai_loo": round(_mape(_loo(ox, oai_ly), 0), 2),
            "oai_up2": round(_mape(a_u + b_u * ox[8:], oai_ly[8:]), 2),
            "elie_lolo": round(lolo(elie, y_elie, w), 2),
            "tinker_lolo": round(lolo(open12, y_open, w), 2),
            "blind_all": round(float(np.mean([abs(v) for v in be.values()])), 2),
            "blind_in_range": round(float(np.mean([abs(be[b["name"]]) for b in blind if lo <= b["wb_bpb"] <= hi])), 2),
            "blind_max": round(float(max(abs(v) for v in be.values())), 1),
            "same_base_published": round(float(np.mean([abs(oai_est(v, w, (a_o, b_o)) / oai_est(r, w, (a_o, b_o)) - 1.0) * 100.0 for r, v, _ in SAME_BASE_PAIRS[:2]])), 2),
        }

    # ---- 2. OpenAI hold-outs with o3 as an eleventh anchor; same-base pairs ------------------
    oai11, pairs = {}, []
    for mix in ("Dual-T1", "v1 AUC", "Cloze"):
        w = MIXES[mix]
        ox = np.array([xval(feat[n], w) for n in OAI_ASC + ["o3"]])
        res = _loo(ox, np.append(oai_ly, math.log(O3_BASE)))
        oai11[mix] = {"loo": round(_mape(res, 0), 2), "max": round(float(np.max(np.abs(np.exp(res) - 1.0))) * 100.0, 2)}
    fits = {mix: np.polyfit([xval(feat[n], MIXES[mix]) for n in OAI_ASC], oai_ly, 1)[::-1] for mix in ("Dual-T1", "v1 AUC", "Cloze")}
    for ref, var, why in SAME_BASE_PAIRS:
        row = {"reference": ref, "variant": var, "basis": why}
        for mix, key in (("Dual-T1", "dual"), ("v1 AUC", "v1"), ("Cloze", "cloze")):
            row[key] = round((oai_est(var, MIXES[mix], fits[mix]) / oai_est(ref, MIXES[mix], fits[mix]) - 1.0) * 100.0, 2)
        row.update({"cloze_ref": by[ref]["acc_ci"], "cloze_var": by[var]["acc_ci"], "top1_ref": by[ref]["v1_top1"], "top1_var": by[var]["v1_top1"]})
        pairs.append(row)

    # ---- 3. Frontier: do the two tests agree, and how large is sampling noise? ---------------
    w_dual, w_cl, w_t1 = MIXES["Dual-T1"], MIXES["Cloze"], MIXES["Top-1"]
    f_cl, f_t1 = fits["Cloze"], np.polyfit([xval(feat[n], w_t1) for n in OAI_ASC], oai_ly, 1)[::-1]
    top = names[:14]
    axis = [{"name": n, "lab": lab[n], "dual": round(by[n]["dual_oai_est"], 3), "cloze_only": round(oai_est(n, w_cl, f_cl), 3),
             "top1_only": round(oai_est(n, w_t1, f_t1), 3)} for n in top]
    for a in axis:
        a["gap_pct"] = round((a["top1_only"] / a["cloze_only"] - 1.0) * 100.0, 2)
    strong = [n for n in names if by[n]["dual_oai_est"] < 0.84]
    gap_by_lab = {}
    for n in strong:
        gap_by_lab.setdefault(lab[n], []).append((oai_est(n, w_t1, f_t1) / oai_est(n, w_cl, f_cl) - 1.0) * 100.0)
    gap_by_lab = {k: {"mean_gap_pct": round(float(np.mean(v)), 2), "n": len(v)} for k, v in gap_by_lab.items() if len(v) >= 3}

    need = sorted(set(top) | set(OAI_ASC))
    bank_docs = json.loads((ROOT / "runs" / "anpi_v2_cloze_500.json").read_text(encoding="utf-8"))["docs"]
    doc_ids = {d: [x["doc_id"] for x in bank_docs if x["domain"] == d] for d in DOMAINS}
    hits, blanks, first = {}, {}, {}
    item_ids = sorted({r["item_id"] for n in need for r in _jsonl(V1_TRACE_DIR / f"{_slug(by[n]['model_id'])}.jsonl")})
    for n in need:
        sc = score_rows(_jsonl(V2_TRACE_DIR / f"{_slug(by[n]['model_id'])}.jsonl"))
        hits[n] = {d: np.array([sc[i].hits if i in sc else 0 for i in doc_ids[d]], float) for d in DOMAINS}
        blanks[n] = {d: np.array([sc[i].blanks if i in sc else 0 for i in doc_ids[d]], float) for d in DOMAINS}
        t1 = {r["item_id"]: float(r["gold_rank"] == 1) for r in _jsonl(V1_TRACE_DIR / f"{_slug(by[n]['model_id'])}.jsonl") if r.get("ok") and r.get("gold_rank")}
        first[n] = np.array([t1.get(i, np.nan) for i in item_ids])
    rng = np.random.default_rng(7)
    draws = {n: [] for n in top}
    for _ in range(2000):
        ix = {d: rng.integers(0, len(doc_ids[d]), len(doc_ids[d])) for d in DOMAINS}
        it = rng.integers(0, len(item_ids), len(item_ids))
        fb = {}
        for n in need:
            acc = float(np.mean([hits[n][d][ix[d]].sum() / blanks[n][d][ix[d]].sum() for d in DOMAINS]))
            p1 = float(np.nanmean(first[n][it]))
            fb[n] = np.array([math.log(1.0 - acc), feat[n][1], -N.inv_cdf(min(max(p1, 1e-4), 1 - 1e-4))])
        b, a = np.polyfit([xval(fb[n], w_dual) for n in OAI_ASC], oai_ly, 1)  # anchors are re-fit on every draw
        for n in top:
            draws[n].append(a + b * xval(fb[n], w_dual))
    draws = {n: np.array(v) for n, v in draws.items()}
    sampling = {n: round(float(np.std(draws[n])) * 100.0, 2) for n in top}
    head = []
    for a_, b_ in FRONTIER_PAIRS:
        d = (draws[b_] - draws[a_]) * 100.0
        head.append({"a": a_, "b": b_, "same_lab": lab[a_] == lab[b_], "gap_pct": round((by[b_]["dual_oai_est"] / by[a_]["dual_oai_est"] - 1.0) * 100.0, 2),
                     "paired_sd_pct": round(float(d.std()), 2), "p_a_better": round(float(np.mean(d > 0)) * 100.0, 1)})

    # ---- 4. Lab-level bias on the open-weight sets -------------------------------------------
    lab_bias = {}
    for key, group, ys in (("elie14", elie, y_elie), ("tinker12", open12, y_open)):
        x = np.array([xval(feat[n], w_dual) for n in group]); ly = np.log([ys[n] for n in group])
        b, a = np.polyfit(x, ly, 1); res = (ly - (a + b * x)) * 100.0
        means = {l: float(np.mean([r for r, n in zip(res, group) if lab[n] == l])) for l in sorted(set(lab[n] for n in group))}
        within = [r - means[lab[n]] for r, n in zip(res, group)]
        lab_bias[key] = {"lab_mean_sd_pct": round(float(np.std(list(means.values()), ddof=1)), 2),
                         "within_lab_sd_pct": round(math.sqrt(float(np.sum(np.square(within))) / max(1, len(group) - len(means))), 2),
                         "lab_means_pct": {l: round(v, 1) for l, v in means.items()}}

    # ---- 5. White-box floor: what the test items could tell a perfect reader -----------------
    wb = []
    for slug, name in WB_NAME.items():
        j = json.loads((WB_ANCHOR_DIR / f"{slug}__tinker.json").read_text(encoding="utf-8"))
        wb.append({"name": name, "lab": lab[name], "j": j, "bb_top1": v1[name]["top1_pct"], "acc": summ[name]["acc_ci"]})
    for b in load_blind_inputs():
        if b["kind"] == "collapse":
            continue
        j = json.loads((WB_DIR / f"{BLIND_SLUG[b['name']]}__tinker.json").read_text(encoding="utf-8"))
        rec = {"name": b["name"], "lab": b["lab"], "j": j, "bb_top1": None, "acc": None}
        if b["kind"] == "scored":
            rec.update({"bb_top1": b["top1"] * 100.0, "acc": b["acc"]})
        elif b["kind"] == "indexed":
            n = idx_by_id["nvidia/nemotron-3.5-super-vl"]
            rec.update({"bb_top1": v1[n]["top1_pct"], "acc": summ[n]["acc_ci"]})
        wb.append(rec)
    ids = [it["item_id"] for it in wb[0]["j"]["per_item"]]
    nll, gbytes, wtop = [], [], []
    for r in wb:
        d = {it["item_id"]: it for it in r["j"]["per_item"]}
        nll.append([-d[i]["cand_logprobs"][d[i]["gold_idx"]] for i in ids])
        gbytes.append([d[i]["gold_bytes"] for i in ids])
        wtop.append([float(int(np.argmax(d[i]["cand_logprobs"])) == d[i]["gold_idx"]) for i in ids])
    nll, gbytes, wtop = np.array(nll), np.array(gbytes, float), np.array(wtop)
    ly = np.log([r["j"]["summary"]["bpb"] for r in wb])
    rng = np.random.default_rng(3)
    curve = []
    for k in (60, 119, 238, 477, len(ids)):
        eg, et = [], []
        for _ in range(1 if k == len(ids) else 300):
            ix = np.arange(len(ids)) if k == len(ids) else rng.choice(len(ids), k, replace=False)
            eg.append(_mape(_loo(np.log(nll[:, ix].sum(1) / (LN2 * gbytes[:, ix].sum(1))), ly), 0))
            et.append(_mape(_loo(wtop[:, ix].mean(1), ly), 0))
        curve.append({"items": k, "graded_pct": round(float(np.mean(eg)), 2), "top1_pct": round(float(np.mean(et)), 2)})
    floors = {}
    for key in ("graded_pct", "top1_pct"):
        c, s2 = np.polyfit(1.0 / np.array([r["items"] for r in curve], float), np.array([r[key] for r in curve]) ** 2, 1)
        floors[key] = round(math.sqrt(max(s2, 0.0)), 2)
    both = [i for i, r in enumerate(wb) if r["bb_top1"] is not None]
    lyb = ly[both]
    cl = np.array([math.log(1.0 - wb[i]["acc"]) for i in both])
    bb = np.array([-N.inv_cdf(wb[i]["bb_top1"] / 100.0) for i in both])
    wt = np.array([-N.inv_cdf(float(wtop[i].mean())) for i in both])

    def loo2(cols: list[np.ndarray]) -> float:
        res = []
        for i in range(len(lyb)):
            keep = np.arange(len(lyb)) != i
            A = np.column_stack([np.ones(keep.sum())] + [c[keep] for c in cols])
            co = np.linalg.lstsq(A, lyb[keep], rcond=None)[0]
            res.append(co[0] + sum(k * c[i] for k, c in zip(co[1:], cols)) - lyb[i])
        return round(_mape(np.array(res), 0), 2)

    gap = {}
    for i in both:
        gap.setdefault(wb[i]["lab"], []).append(float(wtop[i].mean()) * 100.0 - wb[i]["bb_top1"])
    z = lambda v: (v - v.mean()) / v.std()
    whitebox = {
        "n_models": len(wb), "n_items": len(ids), "gold_bytes": int(gbytes[0].sum()), "curve": curve, "floor": floors,
        "n_both": len(both),
        "loo_blackbox_top1_plus_cloze": loo2([bb, cl]), "loo_whitebox_top1_plus_cloze": loo2([wt, cl]),
        "loo_whitebox_top1": loo2([wt]), "loo_blackbox_top1": loo2([bb]), "loo_cloze": loo2([cl]),
        "corr_gap_vs_axis_disagreement": round(float(np.corrcoef(wt - bb, z(bb) - z(cl))[0, 1]), 2),
        "top1_gap_by_lab": {k: {"mean_points": round(float(np.mean(v)), 1), "n": len(v)} for k, v in sorted(gap.items())},
    }

    def spearman(x: np.ndarray, y: np.ndarray) -> float:
        def ranks(v):  # average ranks, so the tied published values of GPT-5 and GPT-5.1 are handled
            order = np.argsort(v); r = np.empty(len(v)); r[order] = np.arange(len(v), dtype=float)
            for u in np.unique(v):
                r[v == u] = r[v == u].mean()
            return r
        return float(np.corrcoef(ranks(x), ranks(y))[0, 1])

    for mix, w in MIXES.items():
        mixes[mix]["oai_rho"] = round(spearman(np.array([xval(feat[n], w) for n in OAI_ASC]), oai_ly), 3)
    v1_meta = json.loads(V1_CAL_PATH.read_text(encoding="utf-8"))["meta"]
    totals = {
        "n_models": len(names), "n_labs": len(set(lab.values())),
        "n_open": sum(1 for n in names if by[n]["access"] == "open"), "n_closed": sum(1 for n in names if by[n]["access"] != "open"),
        "cloze_docs_scored": sum(by[n]["n_ok"] for n in names), "cloze_blanks_scored": sum(by[n]["n_scored_blanks"] for n in names),
        "ranking_items_scored": sum(v1[n]["n_ok"] for n in names),
        "cloze_cost_usd": round(sum(summ[n].get("cost") or 0.0 for n in names), 2),
        "cloze_cost_top12_usd": [round(min(summ[n].get("cost") or 0.0 for n in names[:12]), 2), round(max(summ[n].get("cost") or 0.0 for n in names[:12]), 2)],
        "v1_cost_usd": v1_meta["total_eval_cost"],
        "oai_fit": {k: cal["meta"]["oai_fits"]["dual"][k] for k in ("a", "b", "s2")},
    }

    return {
        "totals": totals,
        "mixes": mixes, "oai11": oai11, "same_base": pairs, "frontier_axis": axis, "axis_gap_by_lab": gap_by_lab,
        "frontier_sampling_sd_pct": sampling, "frontier_pairs": head, "lab_bias": lab_bias, "whitebox": whitebox,
    }


def main() -> None:
    out = compute()
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
