"""Analyze ANPI v2 Hard-Blank Cloze (N=500 docs, 5,000 blanks) and Dual-Axis calibration."""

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
TRACE_DIR = ROOT / "runs" / "anpi_v2_cloze_traces"
V1_CAL_PATH = ROOT / "runs" / "anpaure_v1_calibrated.json"
TINKER_SUMMARY = ROOT / "runs" / "bpb_tinker" / "SUMMARY.json"
OUT_SUMMARY = ROOT / "runs" / "anpi_v2_summary.json"

_NORM = NormalDist()
_SQRT2 = math.sqrt(2.0)

OAI_ANCHORS = [
    "GPT-6.2 Astra", "GPT-6 Astra", "GPT-5.6 Sol", "GPT-5.5", "GPT-5.4",
    "GPT-5.2", "GPT-5.1", "GPT-5", "GPT-4.1", "GPT-4o",
]


def load_traces() -> dict[str, dict]:
    from anpi_v2.run_cloze_v2 import OPENROUTER_SPECS, TINKER_SPECS, slug_for
    try:
        from anpi_v2.run_cloze_v2_special import SPECIAL_SPECS
    except Exception:
        SPECIAL_SPECS = []

    meta_by_slug: dict[str, tuple[str, str, str]] = {}
    for mid, name, *_ in OPENROUTER_SPECS:
        meta_by_slug[slug_for(mid)] = (mid, name, "openrouter")
    for mid, name, *_ in SPECIAL_SPECS:
        meta_by_slug[slug_for(mid)] = (mid, name, "openrouter_special")
    for _, name, mid in TINKER_SPECS:
        meta_by_slug[slug_for(mid)] = (mid, name, "tinker")

    out: dict[str, dict] = {}
    if not TRACE_DIR.exists():
        return out
    for p in sorted(TRACE_DIR.glob("*.jsonl")):
        slug = p.stem
        mid, name, src = meta_by_slug.get(slug, (slug.replace("__", "/"), slug, "unknown"))
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        ok = [r for r in rows if r.get("ok")]
        if not ok:
            continue
        by_dom: dict[str, float] = {}
        for dom in ("code", "essays", "news", "papers", "reference"):
            sub = [r["acc_ci"] for r in ok if r["domain"] == dom]
            by_dom[dom] = round(float(np.mean(sub)), 5) if sub else 0.0
        # Equal-weighted 5-domain mean (exact 20% per domain even when a few docs are blocked in 1 domain)
        acc_ci = float(np.mean([by_dom[d] for d in ("code", "essays", "news", "papers", "reference")]))
        acc_cs = float(np.mean([
            float(np.mean([r["acc_cs"] for r in ok if r["domain"] == d]))
            for d in ("code", "essays", "news", "papers", "reference")
            if any(r["domain"] == d for r in ok)
        ]))
        # Doc-clustered standard error of accuracy
        doc_accs = np.array([r["acc_ci"] for r in ok], dtype=float)
        se_acc = float(np.std(doc_accs, ddof=1) / math.sqrt(len(doc_accs))) if len(doc_accs) > 1 else 0.0
        n_pos = sum(1 for r in rows if int(r.get("r_tok") or 0) > 0)
        cost = sum(float(r.get("cost") or 0.0) for r in rows)
        out[name] = {
            "model_id": mid,
            "name": name,
            "provider": src,
            "n_total": len(rows),
            "n_ok": len(ok),
            "n_pos_rtok": n_pos,
            "acc_ci": round(acc_ci, 5),
            "acc_cs": round(acc_cs, 5),
            "se_acc": round(se_acc, 5),
            "ci95_acc": round(1.96 * se_acc, 5),
            "cost": round(cost, 3),
            "domains": by_dom,
            "prose_acc": round(float(np.mean([by_dom[d] for d in ("essays", "news", "papers", "reference")])), 5),
        }
    return out


def eval_regression(xs: np.ndarray, ys: np.ndarray, labs: list[str] | None = None) -> dict:
    ly = np.log(ys)
    rv = float(np.corrcoef(xs, ly)[0, 1])
    rho = float(np.corrcoef(np.argsort(np.argsort(xs)), np.argsort(np.argsort(ly)))[0, 1])
    loo = []
    for i in range(len(xs)):
        msk = np.arange(len(xs)) != i
        s, c = np.polyfit(xs[msk], ly[msk], 1)
        loo.append(abs(math.exp(c + s * xs[i]) - ys[i]) / ys[i] * 100.0)
    res = {"r": rv, "rho": rho, "loo_mean": float(np.mean(loo)), "loo_max": float(np.max(loo))}
    if labs is not None:
        lolo = []
        for hl in sorted(set(labs)):
            msk = np.array([l != hl for l in labs])
            s, c = np.polyfit(xs[msk], ly[msk], 1)
            for i in np.where(~msk)[0]:
                lolo.append(abs(math.exp(c + s * xs[i]) - ys[i]) / ys[i] * 100.0)
        res["lolo_mean"] = float(np.mean(lolo))
        res["lolo_max"] = float(np.max(lolo))
    return res


def main() -> None:
    traces = load_traces()
    v1_models = {m["name"]: m for m in json.loads(V1_CAL_PATH.read_text(encoding="utf-8"))["models"]}
    tinker_wb = {}
    if TINKER_SUMMARY.exists():
        ts = json.loads(TINKER_SUMMARY.read_text(encoding="utf-8"))
        for row in ts.get("models", []):
            # Match by display name via runs/bpb_tinker or anpi_bpb
            if row.get("name"):
                tinker_wb[row["name"]] = row

    print(f"Loaded {len(traces)} ANPI v2 Hard-Blank Cloze traces (N=500 docs = 5,000 blanks/model).")

    # 1. OpenAI 10 Published Base Anchors
    oai_avail = [n for n in OAI_ANCHORS if n in traces and traces[n]["n_ok"] >= 450 and n in v1_models]
    if len(oai_avail) == 10:
        oy = np.array([v1_models[n]["oai_bpb"] for n in oai_avail], dtype=float)
        ly = np.log(oy)
        print("\n=== 1. OPENAI 10 PUBLISHED BASE ANCHORS (N=500 docs, 5,000 hard blanks, ZERO decoys) ===")
        for lbl, fn in [
            ("v2 HardCloze: ln(1 - acc)",         lambda n: math.log(1.0 - traces[n]["acc_ci"])),
            ("v2 HardCloze: -acc",                lambda n: -traces[n]["acc_ci"]),
            ("v2 HardCloze: -Phi^-1(acc)",        lambda n: -_NORM.inv_cdf(traces[n]["acc_ci"])),
            ("v2 HardCloze: Code only ln(1-acc)", lambda n: math.log(1.0 - traces[n]["domains"]["code"])),
            ("v2 HardCloze: Prose only ln(1-acc)",lambda n: math.log(1.0 - traces[n]["prose_acc"])),
            ("v1 ANPI K=8 AUC (-d')",             lambda n: -_SQRT2 * _NORM.inv_cdf(v1_models[n]["auc"])),
            ("DUAL-AXIS (50% v2 Cloze + 50% v1)", lambda n: 0.5 * (math.log(1.0 - traces[n]["acc_ci"]) + 0.65) / 0.14 + 0.5 * (-_SQRT2 * _NORM.inv_cdf(v1_models[n]["auc"]) + 0.80) / 0.30),
            ("DUAL-AXIS (65% v2 Cloze + 35% v1)", lambda n: 0.65 * (math.log(1.0 - traces[n]["acc_ci"]) + 0.65) / 0.14 + 0.35 * (-_SQRT2 * _NORM.inv_cdf(v1_models[n]["auc"]) + 0.80) / 0.30),
        ]:
            xs = np.array([fn(n) for n in oai_avail], dtype=float)
            m = eval_regression(xs, oy)
            # Blind upward extrap: fit 4o..5.6 Sol, predict 6 Astra & 6.2 Astra
            b_ex, a_ex = np.polyfit(xs[2:], ly[2:], 1)
            ext = [abs(math.exp(a_ex + b_ex * xs[i]) - oy[i]) / oy[i] * 100.0 for i in (0, 1)]
            print(
                f"  {lbl:37s} | r={m['r']:+.4f} rho={m['rho']:+.4f} | "
                f"LOO={m['loo_mean']:4.2f}% (max {m['loo_max']:4.2f}%) | BlindExtrap={np.mean(ext):4.2f}%"
            )

    # 2. 12 Tinker Open Models vs Exact 1,000-Doc White-Box BPB
    tk_avail = [
        (n, traces[n], v1_models[n])
        for n in traces
        if traces[n]["provider"] == "tinker" and traces[n]["n_ok"] >= 450 and n in v1_models and v1_models[n].get("anpi_exact")
    ]
    if len(tk_avail) >= 8:
        for tag, sub in [("ALL 12 OPEN MODELS (incl Inkling 2 Small)", tk_avail), ("11 NATIVE OPEN MODELS", [x for x in tk_avail if x[0] != "Inkling 2 Small"])]:
            ys = np.array([x[2]["anpi_bpb"] for x in sub], dtype=float)
            labs = [x[2]["lab"] for x in sub]
            print(f"\n=== 2. {tag} vs EXACT 1,000-DOC WHITE-BOX BPB (n={len(sub)}) ===")
            for lbl, fn in [
                ("v2 HardCloze: ln(1 - acc)",            lambda x: math.log(1.0 - x[1]["acc_ci"])),
                ("v2 HardCloze: -acc",                   lambda x: -x[1]["acc_ci"]),
                ("v2 HardCloze: Prose only ln(1-acc)",   lambda x: math.log(1.0 - x[1]["prose_acc"])),
                ("v1 ANPI K=8 AUC (-d')",                lambda x: -_SQRT2 * _NORM.inv_cdf(x[2]["auc"])),
                ("v1 ANPI K=8 Top-1 (-Phi^-1)",          lambda x: -_NORM.inv_cdf(x[2]["top1_pct"] / 100.0)),
                ("DUAL-AXIS (50% v2 Cloze + 50% v1 AUC)",lambda x: 0.5 * (math.log(1.0 - x[1]["acc_ci"]) + 0.55) / 0.14 + 0.5 * (-_SQRT2 * _NORM.inv_cdf(x[2]["auc"]) + 0.45) / 0.30),
                ("DUAL-AXIS (50% v2 Cloze + 50% v1 T1)", lambda x: 0.5 * (math.log(1.0 - x[1]["acc_ci"]) + 0.55) / 0.14 + 0.5 * (-_NORM.inv_cdf(x[2]["top1_pct"] / 100.0) + 0.15) / 0.30),
            ]:
                xs = np.array([fn(x) for x in sub], dtype=float)
                m = eval_regression(xs, ys, labs)
                print(
                    f"  {lbl:40s} | r={m['r']:+.4f} rho={m['rho']:+.4f} | "
                    f"LOO={m['loo_mean']:4.2f}% | 6-lab LOLO={m['lolo_mean']:4.2f}% (max {m['lolo_max']:4.1f}%)"
                )

    # 3. Full Leaderboard (sorted by v2 HardCloze accuracy)
    clean_all = [r for r in traces.values() if r["n_ok"] >= 450]
    clean_all.sort(key=lambda r: -r["acc_ci"])

    # Fit OAI calibration on the 10 OpenAI anchors if available
    oai_fit = None
    if len(oai_avail) == 10:
        ox = np.array([math.log(1.0 - traces[n]["acc_ci"]) for n in oai_avail])
        ly = np.log(np.array([v1_models[n]["oai_bpb"] for n in oai_avail]))
        b_o, a_o = np.polyfit(ox, ly, 1)
        oai_fit = (float(a_o), float(b_o))

    print(f"\n=== 3. ANPI v2 HARD-BLANK CLOZE LEADERBOARD ({len(clean_all)} clean models, N=500 docs = 5,000 blanks, 0 CoT) ===")
    print(f"{'#':>2s} {'Model':26s} {'Lab':12s} | {'v2 Cloze':>12s} | {'Code':>5s} {'Prose':>5s} | {'v2->OAI':>7s} {'v1->OAI':>7s} {'v1 AUC':>7s} | {'Clean':>7s}")
    print("-" * 112)
    rows_out = []
    for idx, r in enumerate(clean_all, 1):
        nm = r["name"]
        v1 = v1_models.get(nm, {})
        lab = v1.get("lab", "")
        v2_oai = math.exp(oai_fit[0] + oai_fit[1] * math.log(1.0 - r["acc_ci"])) if oai_fit else None
        v1_oai = v1.get("oai_bpb")
        v1_auc = v1.get("auc")
        r_out = dict(r, lab=lab, v2_oai_bpb=round(v2_oai, 4) if v2_oai else None, v1_oai_bpb=v1_oai, v1_auc=v1_auc)
        rows_out.append(r_out)
        print(
            f"{idx:2d} {nm:26s} {lab:12s} | {r['acc_ci']*100:5.2f}±{r['ci95_acc']*100:4.2f}% | "
            f"{r['domains']['code']*100:4.1f}% {r['prose_acc']*100:4.1f}% | "
            f"{(f'{v2_oai:.3f}' if v2_oai else '  -- '):>7s} {(f'{v1_oai:.3f}' if v1_oai else '  -- '):>7s} "
            f"{(f'{v1_auc:.4f}' if v1_auc else '   --  '):>7s} | {r['n_ok']:3d}/{r['n_total']:3d}"
        )

    # Global v1 vs v2 correlation across all clean models
    both = [r for r in rows_out if r.get("v1_auc") is not None]
    if len(both) >= 10:
        ax = np.array([r["v1_auc"] for r in both])
        cx = np.array([r["acc_ci"] for r in both])
        rv = float(np.corrcoef(ax, cx)[0, 1])
        rho = float(np.corrcoef(np.argsort(np.argsort(ax)), np.argsort(np.argsort(cx)))[0, 1])
        print(f"\nGlobal v1 ANPI AUC vs v2 Zero-Decoy HardCloze across {len(both)} models: r = {rv:+.4f}, rho = {rho:+.4f}")

    OUT_SUMMARY.write_text(json.dumps({"n_models": len(rows_out), "oai_fit": oai_fit, "models": rows_out}, indent=2))
    print(f"Saved summary -> {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
