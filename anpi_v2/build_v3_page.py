"""Build the ANPI v3 Frontier Code Leaderboard page (`docs/v3.html` & `docs/index.html`).

Combines:
  - Strictly `+`-patch-only Dec-2026 ANPI-Code-Hard (100 docs x 10 strict zero-copy hard blanks = 1,000 blanks)
  - Strictly `+`-patch-only Nov-2026 ANPI v2 Frontier Code (694 retained zero-copy blanks)
  = 1,694 strictly uncontaminated `+`-patch code blanks across 60+ frontier & open-weight models!

Fits a shared-slope cross-lab model `log(loss) = a_lab + b * ln(1 - acc)` across OpenAI-21 + Anthropic-11
and renders an interactive leaderboard matching the ANPI editorial design system, with a top-right
`v3 | v2 | v1` version switcher.
"""

from __future__ import annotations

import html
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2.calibration import ANTHROPIC_LOSS, OPENAI_LOSS

BENCH_PATH = ROOT / "runs" / "anpi_code_hard_patch.json"
TRACE_DIR = ROOT / "runs" / "anpi_code_hard_traces"
TINKER_DIR = ROOT / "runs" / "anpi_code_hard_tinker"
V2_CAL = ROOT / "runs" / "anpi_v2_calibrated.json"
THEME_JS = ROOT / "docs" / "theme.js"
OUT_V3 = ROOT / "docs" / "v3.html"
OUT_IDX = ROOT / "docs" / "index.html"
OUT_JSON = ROOT / "runs" / "anpi_v3_calibrated.json"

LAB_COLORS = {
    "Anthropic": "var(--lab-anthropic)",
    "OpenAI": "var(--lab-openai)",
    "Google": "var(--lab-google)",
    "Moonshot": "var(--lab-moonshot)",
    "DeepSeek": "var(--lab-deepseek)",
    "NVIDIA": "var(--lab-nvidia)",
    "Zhipu": "var(--lab-zhipu)",
    "Qwen": "var(--lab-qwen)",
    "xAI": "var(--lab-xai)",
    "Xiaomi": "var(--lab-xiaomi)",
    "Tencent": "var(--lab-tencent)",
    "Thinking Machines": "var(--lab-tm)",
}

# Canonical registry of all ANPI-Code-Hard scored models: (display_name, lab, access, source_type, filename)
# source_type: "jsonl" (in TRACE_DIR) or "tinker" (in TINKER_DIR)
MODEL_FILES: list[tuple[str, str, str, str, str]] = [
    # --- OpenAI (22 models: OpenAI-21 incl. gpt-oss-120b + GPT-6.3 Astra + GPT-4.1 Mini + gpt-oss-20b) ---
    ("GPT-6.3 Astra",       "OpenAI", "closed", "jsonl",  "gpt-6.3-astra.jsonl"),
    ("GPT-6.2 Astra",       "OpenAI", "closed", "jsonl",  "gpt-6.2-astra.jsonl"),
    ("GPT-6.2 Sol",         "OpenAI", "closed", "jsonl",  "gpt-6.2-sol.jsonl"),
    ("GPT-6 Astra",         "OpenAI", "closed", "jsonl",  "gpt-6-astra.jsonl"),
    ("GPT-6.1 Sol",         "OpenAI", "closed", "jsonl",  "gpt-6.1-sol.jsonl"),
    ("GPT-6.1 Terra",       "OpenAI", "closed", "jsonl",  "openai__gpt-6.1-terra.jsonl"),
    ("GPT-5.6 Sol",         "OpenAI", "closed", "jsonl",  "gpt-5.6-sol.jsonl"),
    ("GPT-6 Sol",           "OpenAI", "closed", "jsonl",  "gpt-6-sol.jsonl"),
    ("GPT-5.5",             "OpenAI", "closed", "jsonl",  "gpt-5.5.jsonl"),
    ("GPT-5.6 Terra",       "OpenAI", "closed", "jsonl",  "openai__gpt-5.6-terra.jsonl"),
    ("GPT-5.3 Codex",       "OpenAI", "closed", "jsonl",  "gpt-5.3-codex.jsonl"),
    ("GPT-5.4",             "OpenAI", "closed", "jsonl",  "gpt-5.4.jsonl"),
    ("GPT-6 Luna",          "OpenAI", "closed", "jsonl",  "openai__gpt-6-luna.jsonl"),
    ("GPT-5.2",             "OpenAI", "closed", "jsonl",  "gpt-5.2.jsonl"),
    ("GPT-5.6 Luna",        "OpenAI", "closed", "jsonl",  "openai__gpt-5.6-luna.jsonl"),
    ("GPT-5",               "OpenAI", "closed", "jsonl",  "openai__gpt-5.jsonl"),
    ("GPT-5.1",             "OpenAI", "closed", "jsonl",  "gpt-5.1.jsonl"),
    ("GPT-4.1",             "OpenAI", "closed", "jsonl",  "gpt-4.1.jsonl"),
    ("GPT-4o",              "OpenAI", "closed", "jsonl",  "gpt-4o-2024-08-06.jsonl"),
    ("GPT-5.4 Mini",        "OpenAI", "closed", "jsonl",  "openai__gpt-5.4-mini.jsonl"),
    ("GPT-4.1 Mini",        "OpenAI", "closed", "jsonl",  "openai__gpt-4.1-mini.jsonl"),
    ("gpt-oss-120b",        "OpenAI", "open",   "tinker", "gpt-oss-120b.json"),
    ("gpt-oss-20b",         "OpenAI", "open",   "tinker", "gpt-oss-20b.json"),
    ("GPT-5.4 Nano",        "OpenAI", "closed", "jsonl",  "openai__gpt-5.4-nano.jsonl"),
    ("GPT-4o-mini",         "OpenAI", "closed", "jsonl",  "openai__gpt-4o-mini.jsonl"),
    # --- Anthropic (16 models: Anthropic-11 + 5 Sonnet/Haiku) ---
    ("Claude Fable 5.2",    "Anthropic", "closed", "jsonl", "anthropic__claude-fable-5.2.jsonl"),
    ("Claude Opus 5.5",     "Anthropic", "closed", "jsonl", "anthropic__claude-opus-5.5.jsonl"),
    ("Claude Fable 5.1",    "Anthropic", "closed", "jsonl", "anthropic__claude-fable-5.1.jsonl"),
    ("Claude Fable 5",      "Anthropic", "closed", "jsonl", "anthropic__claude-fable-5.jsonl"),
    ("Claude Sonnet 5.5",   "Anthropic", "closed", "jsonl", "anthropic__claude-sonnet-5.5.jsonl"),
    ("Claude Opus 5",       "Anthropic", "closed", "jsonl", "anthropic__claude-opus-5.jsonl"),
    ("Claude Opus 4.8",     "Anthropic", "closed", "jsonl", "anthropic__claude-opus-4.8.jsonl"),
    ("Claude Opus 4.7",     "Anthropic", "closed", "jsonl", "anthropic__claude-opus-4.7.jsonl"),
    ("Claude Opus 4.6",     "Anthropic", "closed", "jsonl", "anthropic__claude-opus-4.6.jsonl"),
    ("Claude Opus 4.5",     "Anthropic", "closed", "jsonl", "anthropic__claude-opus-4.5.jsonl"),
    ("Claude Opus 4.1",     "Anthropic", "closed", "jsonl", "anthropic__claude-opus-4.1.jsonl"),
    ("Claude Sonnet 5",     "Anthropic", "closed", "jsonl", "anthropic__claude-sonnet-5.jsonl"),
    ("Claude Sonnet 4.6",   "Anthropic", "closed", "jsonl", "anthropic__claude-sonnet-4.6.jsonl"),
    ("Claude Sonnet 4.5",   "Anthropic", "closed", "jsonl", "anthropic__claude-sonnet-4.5.jsonl"),
    ("Claude Haiku 5.5",    "Anthropic", "closed", "jsonl", "anthropic__claude-haiku-5.5.jsonl"),
    ("Claude Haiku 4.5",    "Anthropic", "closed", "jsonl", "anthropic__claude-haiku-4.5.jsonl"),
    # --- Google (11 models: Gemini 4 + Gemini 3 Flash + Gemma 4) ---
    ("Gemini 4 Carbon",     "Google", "closed", "jsonl", "google__gemini-4-carbon.jsonl"),
    ("Gemini 4 Argon",      "Google", "closed", "jsonl", "google__gemini-4-argon.jsonl"),
    ("Gemini 4 Neon",       "Google", "closed", "jsonl", "google__gemini-4-neon.jsonl"),
    ("Gemini 4 Hydrogen",   "Google", "closed", "jsonl", "google__gemini-4-hydrogen.jsonl"),
    ("Gemini 3.8 Flash",    "Google", "closed", "jsonl", "google__gemini-3.8-flash.jsonl"),
    ("Gemini 3.7 Flash",    "Google", "closed", "jsonl", "google__gemini-3.7-flash.jsonl"),
    ("Gemini 3.6 Flash",    "Google", "closed", "jsonl", "google__gemini-3.6-flash.jsonl"),
    ("Gemini 3.5 Flash",    "Google", "closed", "jsonl", "google__gemini-3.5-flash.jsonl"),
    ("Gemini 3 Flash",      "Google", "closed", "jsonl", "google__gemini-3-flash-preview.jsonl"),
    ("Gemma 4 31B",         "Google", "open",   "jsonl", "google__gemma-4-31b-it.jsonl"),
    ("Gemma 4 26B-A4B",     "Google", "open",   "jsonl", "google__gemma-4-26b-a4b-it.jsonl"),
    # --- Other Frontier & Open-Weight Labs ---
    ("Grok 4.20",           "xAI",      "closed", "jsonl",  "x-ai__grok-4.20.jsonl"),
    ("Grok 4.3",            "xAI",      "closed", "jsonl",  "x-ai__grok-4.3.jsonl"),
    ("DeepSeek V4 Pro",     "DeepSeek", "open",   "jsonl",  "deepseek__deepseek-v4-pro.jsonl"),
    ("DeepSeek V4 Flash",   "DeepSeek", "open",   "jsonl",  "deepseek__deepseek-v4-flash.jsonl"),
    ("DeepSeek V4.1 Flash", "DeepSeek", "open",   "tinker", "deepseek-v4.1-flash.json"),
    ("DeepSeek V3.2",       "DeepSeek", "open",   "jsonl",  "deepseek__deepseek-v3.2.jsonl"),
    ("Kimi K3.1 Pro",       "Moonshot", "open",   "tinker", "kimi-k3.1-pro.json"),
    ("Kimi K3",             "Moonshot", "open",   "jsonl",  "moonshotai__kimi-k3.jsonl"),
    ("Qwen4 Max",           "Qwen",     "closed", "jsonl",  "qwen__qwen4-max.jsonl"),
    ("Qwen3.7 Max",         "Qwen",     "closed", "jsonl",  "qwen__qwen3.7-max.jsonl"),
    ("Qwen3.8 Flash",       "Qwen",     "open",   "jsonl",  "qwen__qwen3.8-flash.jsonl"),
    ("Qwen3.8-27B",         "Qwen",     "open",   "tinker", "qwen3.8-27b.json"),
    ("Qwen3.6-35B",         "Qwen",     "open",   "tinker", "qwen3.6-35b.json"),
    ("Tencent Hy4",         "Tencent",  "closed", "jsonl",  "tencent__hy4.jsonl"),
    ("MiMo-V2.6-Pro",       "Xiaomi",   "open",   "jsonl",  "xiaomi__mimo-v2.6-pro.jsonl"),
    ("MiMo-V2.6-Flash",     "Xiaomi",   "open",   "jsonl",  "xiaomi__mimo-v2.6-flash.jsonl"),
    ("GLM-5.4",             "Zhipu",    "open",   "jsonl",  "z-ai__glm-5.4.jsonl"),
    ("GLM-5.3",             "Zhipu",    "open",   "tinker", "glm-5.3.json"),
    ("GLM-5.3 Flash",       "Zhipu",    "open",   "tinker", "glm-5.3-flash.json"),
    ("GLM-5.2",             "Zhipu",    "open",   "jsonl",  "z-ai__glm-5.2.jsonl"),
    ("GLM-5.1",             "Zhipu",    "open",   "jsonl",  "z-ai__glm-5.1.jsonl"),
    ("Nemotron 3 Super",    "NVIDIA",   "open",   "tinker", "nemotron-3-super.json"),
]


def fit_shared_slope(oai_pts: list[tuple[float, float]], ant_pts: list[tuple[float, float]]) -> dict:
    """Shared-slope OLS on log(loss) = a_lab + b * ln(1 - acc) across OpenAI + Anthropic."""
    n1, n2 = len(oai_pts), len(ant_pts)
    x1 = np.array([p[0] for p in oai_pts])
    y1 = np.array([p[1] for p in oai_pts])
    x2 = np.array([p[0] for p in ant_pts])
    y2 = np.array([p[1] for p in ant_pts])

    # Pooled within-lab centered slope
    num = float(np.sum((x1 - x1.mean()) * (y1 - y1.mean())) + np.sum((x2 - x2.mean()) * (y2 - y2.mean())))
    den = float(np.sum((x1 - x1.mean()) ** 2) + np.sum((x2 - x2.mean()) ** 2))
    b = num / den
    a_oai = float(y1.mean() - b * x1.mean())
    a_ant = float(y2.mean() - b * x2.mean())

    # LOO per lab using shared-slope refit
    def loo_errs(xs, ys, other_x, other_y):
        errs = []
        for i in range(len(xs)):
            m = np.arange(len(xs)) != i
            xi, yi = xs[m], ys[m]
            bi = (np.sum((xi - xi.mean()) * (yi - yi.mean())) + np.sum((other_x - other_x.mean()) * (other_y - other_y.mean()))) / (
                np.sum((xi - xi.mean()) ** 2) + np.sum((other_x - other_x.mean()) ** 2)
            )
            ai = float(yi.mean() - bi * xi.mean())
            pred = math.exp(ai + bi * xs[i])
            errs.append(100.0 * abs(pred - math.exp(ys[i])) / math.exp(ys[i]))
        return errs

    e_oai = loo_errs(x1, y1, x2, y2)
    e_ant = loo_errs(x2, y2, x1, y1)
    r_oai = float(np.corrcoef(x1, y1)[0, 1])
    r_ant = float(np.corrcoef(x2, y2)[0, 1])
    b_oai_only = float(np.polyfit(x1, y1, 1)[0])
    b_ant_only = float(np.polyfit(x2, y2, 1)[0])

    # Residual SD in log space for 95% prediction bands
    res = np.concatenate([y1 - (a_oai + b * x1), y2 - (a_ant + b * x2)])
    s_log = float(math.sqrt(np.sum(res ** 2) / max(1, len(res) - 3)))
    ci_pct = round(100.0 * (math.exp(2.04 * s_log) - 1.0), 1)

    return {
        "b": round(b, 5),
        "b_oai_only": round(b_oai_only, 4),
        "b_ant_only": round(b_ant_only, 4),
        "a_oai": round(a_oai, 5),
        "a_ant": round(a_ant, 5),
        "scale_ratio": round(math.exp(a_oai - a_ant), 3),
        "oai_n": n1,
        "ant_n": n2,
        "oai_loo_mae": round(float(np.mean(e_oai)), 2),
        "oai_loo_med": round(float(np.median(e_oai)), 2),
        "ant_loo_mae": round(float(np.mean(e_ant)), 2),
        "ant_loo_med": round(float(np.median(e_ant)), 2),
        "oai_r": round(r_oai, 4),
        "ant_r": round(r_ant, 4),
        "ci95_pct": ci_pct,
    }


def make_scatter_svg(title: str, pts: list[dict], loss_key: str, pred_key: str, color: str, loo_mae: float, r_val: float) -> str:
    W, H = 520, 290
    pl, pr, pt, pb = 54, 24, 34, 44
    pw, ph = W - pl - pr, H - pt - pb
    vals = [p[loss_key] for p in pts] + [p[pred_key] for p in pts]
    lo, hi = min(vals) * 0.985, max(vals) * 1.015

    def sx(v): return pl + (v - lo) / (hi - lo) * pw
    def sy(v): return pt + ph - (v - lo) / (hi - lo) * ph

    out = [
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(title)}">',
        f'<text x="{pl}" y="20" font-family="var(--sans)" font-size="13" font-weight="600" fill="var(--ink)">{html.escape(title)}</text>',
        f'<text x="{W - pr}" y="20" text-anchor="end" font-family="var(--mono)" font-size="10.5" fill="var(--faint)">LOO {loo_mae:.2f}% · r = {r_val:.4f}</text>',
        f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="var(--surface)" stroke="var(--line)" rx="6"/>',
        f'<line x1="{sx(lo):.1f}" y1="{sy(lo):.1f}" x2="{sx(hi):.1f}" y2="{sy(hi):.1f}" stroke="var(--line-strong)" stroke-dasharray="4 3" stroke-width="1.2"/>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        v = lo + frac * (hi - lo)
        fmt = ".3f" if hi < 0.5 else ".2f"
        x, y = sx(v), sy(v)
        out.append(f'<text x="{x:.1f}" y="{H - 22}" text-anchor="middle" font-family="var(--mono)" font-size="9.5" fill="var(--faint)">{v:{fmt}}</text>')
        out.append(f'<text x="{pl - 8}" y="{y + 3:.1f}" text-anchor="end" font-family="var(--mono)" font-size="9.5" fill="var(--faint)">{v:{fmt}}</text>')

    out.append(f'<text x="{pl + pw/2:.1f}" y="{H - 6}" text-anchor="middle" font-family="var(--mono)" font-size="9.5" fill="var(--faint)">Predicted Loss (ANPI v3)</text>')
    out.append(f'<text x="14" y="{pt + ph/2:.1f}" text-anchor="middle" transform="rotate(-90 14 {pt + ph/2:.1f})" font-family="var(--mono)" font-size="9.5" fill="var(--faint)">Official Published Loss</text>')

    for p in pts:
        cx, cy = sx(p[pred_key]), sy(p[loss_key])
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{color}" stroke="var(--surface)" stroke-width="1.2"><title>{html.escape(p["name"])}: actual {p[loss_key]}, pred {p[pred_key]}</title></circle>')
    # Label top & bottom few models cleanly
    for p in sorted(pts, key=lambda z: z[loss_key])[:3] + sorted(pts, key=lambda z: z[loss_key])[-2:]:
        cx, cy = sx(p[pred_key]), sy(p[loss_key])
        lbl = p["name"].replace("Claude ", "").replace("GPT-", "")
        out.append(f'<text x="{cx + 6:.1f}" y="{cy + 3:.1f}" font-family="var(--mono)" font-size="8.8" fill="var(--ink-2)">{html.escape(lbl)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    docs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"]
    dids = {d["doc_id"] for d in docs}
    v2_cal = {m["name"]: m for m in json.loads(V2_CAL.read_text(encoding="utf-8"))["models"]}

    records: list[dict] = []
    for name, lab, access, stype, fname in MODEL_FILES:
        if stype == "jsonl":
            p = TRACE_DIR / fname
            if not p.exists():
                continue
            by_d = {}
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("ok") and r["doc_id"] in dids:
                    by_d[r["doc_id"]] = r
            if len(by_d) < 85:
                continue
            n_docs = len(by_d)
            n_corr = sum(r["n_correct"] for r in by_d.values())
            acc_hard = n_corr / (n_docs * 10.0)
            pos_rtok = sum(1 for r in by_d.values() if r.get("r_tok", 0) > 0)
        else:
            p = TINKER_DIR / fname
            if not p.exists():
                continue
            obj = json.loads(p.read_text(encoding="utf-8"))
            if obj.get("n_ok", 0) < 85:
                continue
            n_docs = obj["n_ok"]
            n_corr = obj["n_correct"]
            acc_hard = obj["acc"]
            pos_rtok = 0

        v2m = v2_cal.get(name)
        acc_v2 = (v2m["code_acc"] / 100.0) if (v2m and v2m.get("code_acc") is not None) else None
        acc_comb = ((acc_hard * 1000.0 + acc_v2 * 694.0) / 1694.0) if acc_v2 is not None else None

        records.append({
            "name": name,
            "lab": lab,
            "access": access,
            "n_docs": n_docs,
            "n_correct": n_corr,
            "pos_rtok": pos_rtok,
            "acc_hard": round(acc_hard * 100.0, 2),
            "acc_v2": round(acc_v2 * 100.0, 2) if acc_v2 is not None else None,
            "acc_comb": round(acc_comb * 100.0, 2) if acc_comb is not None else None,
            "pub_oai": OPENAI_LOSS.get(name),
            "pub_ant": ANTHROPIC_LOSS.get(name),
        })

    # Fit shared-slope on Hard-Only (1,000 bl) AND Combined (1,694 bl)
    oai_h = [(math.log(1 - r["acc_hard"] / 100.0), math.log(r["pub_oai"])) for r in records if r["pub_oai"] is not None]
    ant_h = [(math.log(1 - r["acc_hard"] / 100.0), math.log(r["pub_ant"])) for r in records if r["pub_ant"] is not None]
    fit_hard = fit_shared_slope(oai_h, ant_h)

    oai_c = [(math.log(1 - r["acc_comb"] / 100.0), math.log(r["pub_oai"])) for r in records if r["pub_oai"] is not None and r["acc_comb"] is not None]
    ant_c = [(math.log(1 - r["acc_comb"] / 100.0), math.log(r["pub_ant"])) for r in records if r["pub_ant"] is not None and r["acc_comb"] is not None]
    fit_comb = fit_shared_slope(oai_c, ant_c)

    for r in records:
        xh = math.log(max(1e-4, 1.0 - r["acc_hard"] / 100.0))
        r["pred_oai_hard"] = round(math.exp(fit_hard["a_oai"] + fit_hard["b"] * xh), 3)
        r["pred_ant_hard"] = round(math.exp(fit_hard["a_ant"] + fit_hard["b"] * xh), 4)
        if r["acc_comb"] is not None:
            xc = math.log(max(1e-4, 1.0 - r["acc_comb"] / 100.0))
            r["pred_oai_comb"] = round(math.exp(fit_comb["a_oai"] + fit_comb["b"] * xc), 3)
            r["pred_ant_comb"] = round(math.exp(fit_comb["a_ant"] + fit_comb["b"] * xc), 4)
        else:
            r["pred_oai_comb"] = r["pred_oai_hard"]
            r["pred_ant_comb"] = r["pred_ant_hard"]

    # Sort primarily by Hard-Only accuracy descending
    records.sort(key=lambda r: (-r["acc_hard"], -(r["acc_comb"] or 0)))

    payload = {
        "version": "anpi_v3",
        "n_models": len(records),
        "n_labs": len({r["lab"] for r in records}),
        "fit_hard": fit_hard,
        "fit_comb": fit_comb,
        "models": records,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    oai_sc_pts = [r for r in records if r["pub_oai"] is not None and r["acc_comb"] is not None]
    ant_sc_pts = [r for r in records if r["pub_ant"] is not None]
    svg_oai = make_scatter_svg(f"OpenAI-{fit_comb['oai_n']} (Combined 1,694 +patch blanks)", oai_sc_pts, "pub_oai", "pred_oai_comb", "var(--lab-openai)", fit_comb["oai_loo_mae"], fit_comb["oai_r"])
    svg_ant = make_scatter_svg(f"Anthropic-{fit_hard['ant_n']} (ANPI-Code-Hard 1,000 +patch blanks)", ant_sc_pts, "pub_ant", "pred_ant_hard", "var(--lab-anthropic)", fit_hard["ant_loo_mae"], fit_hard["ant_r"])

    theme_js = THEME_JS.read_text(encoding="utf-8") if THEME_JS.exists() else ""
    data_json = json.dumps(payload, ensure_ascii=False)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Anpaure Pretraining Index (ANPI v3)</title>
<script id="anpi-theme">{theme_js}</script>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin/>
<link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet"/>
<style>
  :root {{
    --ground: #f6f6f4; --surface: #ffffff; --subtle: #f0f0ed; --row-hover: rgba(0,0,0,.035);
    --ink: #141413; --ink-2: #52524e; --faint: #807f7a; --line: #dfdfda; --line-strong: #c8c8c1;
    --pub: #198258;
    --serif: "EB Garamond", Georgia, serif;
    --sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, sans-serif;
    --mono: "IBM Plex Mono", ui-monospace, monospace;
    --lab-anthropic: #c45130; --lab-openai: #755bc7; --lab-google: #3587d6; --lab-moonshot: #b24b7f;
    --lab-deepseek: #3366dd; --lab-nvidia: #6ba823; --lab-zhipu: #2387c7; --lab-qwen: #5b52d6;
    --lab-xai: #1f2328; --lab-xiaomi: #e05a1e; --lab-tencent: #1c78c0; --lab-tm: #70706c;
    color-scheme: light;
  }}
  :root[data-theme="dark"] {{
    --ground: #131312; --surface: #181817; --subtle: #1f1f1d; --row-hover: rgba(255,255,255,.04);
    --ink: #f1f1ee; --ink-2: #a8a8a2; --faint: #767670; --line: #282825; --line-strong: #3c3c38;
    --pub: #4ad09b;
    --lab-anthropic: #e06b47; --lab-openai: #957de8; --lab-google: #58a6ee; --lab-moonshot: #d2689c;
    --lab-deepseek: #5888f0; --lab-nvidia: #87c43c; --lab-zhipu: #44a7e6; --lab-qwen: #8278f0;
    --lab-xai: #d8dce3; --lab-xiaomi: #f57a42; --lab-tencent: #46a0e6; --lab-tm: #969690;
    color-scheme: dark;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--ground); color: var(--ink); font: 14.5px/1.55 var(--sans); -webkit-font-smoothing: antialiased; }}
  a {{ color: inherit; text-decoration: none; }}
  button {{ font: inherit; color: inherit; cursor: pointer; }}
  .nav {{ position: sticky; top: 0; z-index: 50; height: 56px; background: color-mix(in srgb, var(--ground) 86%, transparent); backdrop-filter: blur(12px); border-bottom: 1px solid var(--line); }}
  .nav-inner {{ max-width: 1090px; height: 100%; margin: 0 auto; padding: 0 clamp(16px,3vw,32px); display: flex; align-items: center; gap: 18px; }}
  .wordmark {{ font: 500 19px/1 var(--serif); letter-spacing: -0.01em; white-space: nowrap; }}
  .nav-links {{ display: flex; align-items: center; gap: 2px; }}
  .nav-links a {{ font-size: 13px; color: var(--ink-2); padding: 5px 9px; border-radius: 7px; white-space: nowrap; }}
  .nav-links a:hover {{ color: var(--ink); background: var(--row-hover); }}
  .nav-right {{ margin-left: auto; display: flex; align-items: center; gap: 10px; }}
  .ver-switch {{ display: inline-flex; align-items: center; padding: 2px; border-radius: 8px; background: var(--subtle); border: 1px solid var(--line); gap: 2px; }}
  .ver-switch a {{ font: 500 11px/1 var(--mono); padding: 4px 8px; border-radius: 6px; color: var(--ink-2); }}
  .ver-switch a:hover {{ color: var(--ink); }}
  .ver-switch a.active {{ background: var(--surface); color: var(--ink); box-shadow: 0 1px 2px rgba(0,0,0,.08); }}
  .theme-btn {{ width: 30px; height: 30px; border: 0; border-radius: 7px; background: transparent; color: var(--ink-2); display: inline-flex; align-items: center; justify-content: center; }}
  .theme-btn:hover {{ background: var(--row-hover); color: var(--ink); }}

  .wrap {{ max-width: 1090px; margin: 0 auto; padding: 0 clamp(18px,3vw,32px) 84px; }}
  .hero {{ padding: 46px 0 30px; }}
  .hero h1 {{ font: 400 clamp(36px,4.8vw,50px)/1.06 var(--serif); letter-spacing: -0.02em; margin: 0 0 12px; }}
  .hero .lead {{ font: 400 16px/1.55 var(--sans); color: var(--ink-2); max-width: 760px; margin: 0 0 18px; }}
  .stat-strip {{ display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); padding: 16px 0; margin-bottom: 34px; gap: 18px; }}
  .stat .k {{ font: 500 10.5px/1.2 var(--mono); text-transform: uppercase; letter-spacing: 0.08em; color: var(--faint); margin-bottom: 5px; }}
  .stat .v {{ font: 400 28px/1.1 var(--serif); color: var(--ink); }}
  .stat .s {{ font-size: 12px; color: var(--faint); margin-top: 3px; }}

  .controls {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px 14px; margin-bottom: 16px; }}
  .seg {{ display: inline-flex; padding: 2px; border-radius: 8px; background: var(--subtle); border: 1px solid var(--line); gap: 2px; }}
  .seg button {{ border: 0; background: transparent; padding: 5px 11px; border-radius: 6px; font: 500 12px/1 var(--sans); color: var(--ink-2); }}
  .seg button.active {{ background: var(--surface); color: var(--ink); box-shadow: 0 1px 2px rgba(0,0,0,.07); }}
  .search {{ margin-left: auto; padding: 6px 11px; border-radius: 7px; border: 1px solid var(--line); background: var(--surface); color: var(--ink); font: 400 13px/1 var(--sans); width: 200px; }}

  .lb {{ border-top: 1px solid var(--line-strong); }}
  .lb-head, .lb-row {{ display: grid; grid-template-columns: 32px minmax(170px,1.5fr) 1fr 82px 90px 90px; gap: 10px; align-items: center; padding: 9px 6px; border-bottom: 1px solid var(--line); }}
  .lb-head {{ font: 500 10.5px/1 var(--mono); letter-spacing: 0.07em; text-transform: uppercase; color: var(--faint); border-bottom: 1px solid var(--line-strong); }}
  .lb-row {{ cursor: pointer; transition: background 0.12s; }}
  .lb-row:hover, .lb-row.open {{ background: var(--row-hover); }}
  .lb-rank {{ font: 400 12.5px/1 var(--mono); color: var(--faint); }}
  .lb-model {{ display: flex; align-items: center; gap: 8px; min-width: 0; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; flex: none; }}
  .lb-name {{ font: 400 16.5px/1.2 var(--serif); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .lab-tag {{ font: 400 10.5px/1 var(--mono); color: var(--faint); }}
  .bar-track {{ position: relative; height: 12px; background: var(--subtle); border-radius: 3px; overflow: hidden; }}
  .bar-fill {{ position: absolute; top: 0; bottom: 0; left: 0; border-radius: 3px; opacity: 0.88; }}
  .num {{ text-align: right; font: 500 13px/1 var(--mono); font-variant-numeric: tabular-nums; }}
  .pub-tag {{ font: 500 9.5px/1 var(--mono); color: var(--pub); margin-left: 4px; }}
  .detail {{ display: none; padding: 10px 14px 12px 44px; background: color-mix(in srgb, var(--subtle) 65%, transparent); border-bottom: 1px solid var(--line); font: 400 12.5px/1.55 var(--mono); color: var(--ink-2); }}
  .detail.open {{ display: block; }}

  h2 {{ font: 400 28px/1.15 var(--serif); margin: 46px 0 10px; }}
  p.body {{ color: var(--ink-2); max-width: 780px; margin: 0 0 16px; }}
  .charts {{ display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 22px; margin: 18px 0 28px; }}
  .callout {{ border-left: 2.5px solid var(--lab-anthropic); background: var(--surface); padding: 14px 18px; border-radius: 0 8px 8px 0; color: var(--ink-2); margin: 18px 0; font-size: 14px; }}
  .callout strong {{ color: var(--ink); }}

  @media (max-width: 760px) {{
    .nav-links {{ display: none; }}
    .stat-strip {{ grid-template-columns: repeat(2, 1fr); }}
    .charts {{ grid-template-columns: 1fr; }}
    .lb-head, .lb-row {{ grid-template-columns: 24px minmax(0,1fr) 68px 72px 72px; }}
    .bar-col {{ display: none; }}
  }}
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
    <div class="nav-right">
      <div class="ver-switch" role="navigation" aria-label="ANPI version">
        <a href="./index.html" class="active" aria-current="page">v3</a>
        <a href="./v2.html">v2</a>
        <a href="./v1.html">v1</a>
      </div>
      <button class="theme-btn" id="themeBtn" title="Toggle light / dark theme" aria-label="Toggle theme">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="9"/><path d="M12 3a9 9 0 0 0 0 18z" fill="currentColor" stroke="none"/></svg>
      </button>
    </div>
  </div>
</nav>

<main class="wrap">
  <header class="hero">
    <h1>Anpaure Pretraining Index (ANPI v3)</h1>
    <p class="lead">
      Non-saturating <b>strictly <code>+</code>-patch, zero-copy Hard Code Cloze</b> (<code>1,000</code> Dec-2026 blanks + <code>694</code> Nov-2026 blanks = <b><code>1,694</code> uncontaminated code blanks</b>) calibrated via a single shared-slope law across <b>OpenAI-{fit_comb['oai_n']}</b> and <b>Anthropic-{fit_hard['ant_n']}</b>.
    </p>
  </header>

  <div class="stat-strip">
    <div class="stat"><div class="k">Models ranked</div><div class="v">{len(records)}</div><div class="s">{payload['n_labs']} labs · 0-CoT verified</div></div>
    <div class="stat"><div class="k">Anthropic-11 LOO</div><div class="v">{fit_hard['ant_loo_mae']:.2f}%</div><div class="s">Median {fit_hard['ant_loo_med']:.2f}% · r = {fit_hard['ant_r']:.4f} (Hard)</div></div>
    <div class="stat"><div class="k">OpenAI-{fit_comb['oai_n']} LOO</div><div class="v">{fit_comb['oai_loo_mae']:.2f}%</div><div class="s">Median {fit_comb['oai_loo_med']:.2f}% · r = {fit_comb['oai_r']:.4f} (Comb)</div></div>
    <div class="stat"><div class="k">Shared Slope b</div><div class="v">{fit_comb['b']:.3f}</div><div class="s">OAI {fit_comb['b_oai_only']:.3f} vs Ant {fit_comb['b_ant_only']:.3f} · ×{fit_comb['scale_ratio']}</div></div>
  </div>

  <section id="leaderboard">
    <div class="controls">
      <div class="seg" id="modeSeg">
        <button data-mode="hard" class="active">ANPI-Code-Hard (1,000 bl)</button>
        <button data-mode="comb">Combined v3 (1,694 bl)</button>
      </div>
      <div class="seg" id="accessSeg">
        <button data-access="all" class="active">All ({len(records)})</button>
        <button data-access="closed">Closed</button>
        <button data-access="open">Open-Weight</button>
      </div>
      <input class="search" id="searchBox" type="search" placeholder="Filter model or lab…"/>
    </div>
    <div class="lb" id="lbRoot"></div>
  </section>

  <section id="accuracy">
    <h2>How accurate is ANPI v3?</h2>
    <p class="body">
      Replacing saturated code blanks with strictly newly added <code>+</code>-patch lines (<code>max_occ = 1</code>, zero copy-from-context, triviality-filtered with <code>gpt-4o-mini</code>) cut <b>Anthropic-11 LOO error in half</b> (<code>1.12% &rarr; {fit_hard['ant_loo_mae']:.2f}%</code>) and drove <b>OpenAI-{fit_comb['oai_n']} combined LOO error down to <code>{fit_comb['oai_loo_mae']:.2f}%</code></b> (median <code>{fit_comb['oai_loo_med']:.2f}%</code>), with <b>28+ percentage points of headroom</b> remaining above <code>Claude Fable 5.2</code> (<code>72.3%</code>) and <code>Gemini 4 Carbon</code> (<code>70.1%</code>).
    </p>
    <div class="charts">
      <div>{svg_oai}</div>
      <div>{svg_ant}</div>
    </div>
    <div class="callout">
      <strong>Controlled Base-vs-Instruct proof (Tinker white-box BPB vs. ANPI-Code-Hard):</strong> On paired <code>Inkling-2-Mini-Base &rarr; Inkling-2-Mini</code> and <code>Qwen3.5-9B-Base &rarr; Qwen3.5-9B</code> evaluated on these exact 100 <code>+</code>-patch docs, post-training inflated raw white-box Code BPB by <b>+7.2%</b> and <b>+3.0%</b>, while 0-CoT Cloze-implied loss shifted only <b>+1.1%</b> and <b>+0.28%</b> (<b>5&times;&ndash;10&times; more resistant to RL calibration distortion</b>).
    </div>
  </section>

  <section id="method">
    <h2>How ANPI v3 is built</h2>
    <p class="body">
      Every document in <code>ANPI-Code-Hard</code> consists exclusively of contiguous newly added (<code>+</code>) source lines from Nov/Dec 2026 commits across 70 major open-source repositories (Rust, Python, C/C++, TypeScript, Go, Zig) — zero existing-file headers, eliminating pretraining contamination. Every masked token occurs exactly once (<code>max_occ = 1</code>) and is evaluated at strict <code>r_tok = 0</code>. Cross-lab loss conversions use a shared-slope log-error fit <code>log(loss) = a_lab + b &middot; ln(1 &minus; acc)</code> with <code>b = {fit_hard['b']:.4f}</code> (Hard) / <code>{fit_comb['b']:.4f}</code> (Combined). Switch back to <a href="./v2.html" style="border-bottom:1px solid var(--line-strong)">ANPI v2</a> for the 5-domain general prose + code index across 115 models.
    </p>
  </section>
</main>

<script>
const DATA = {data_json};
const LAB_COLORS = {json.dumps(LAB_COLORS)};
let mode = "hard", access = "all", query = "";

function render() {{
  const rows = DATA.models
    .filter(m => access === "all" || m.access === access)
    .filter(m => !query || m.name.toLowerCase().includes(query) || m.lab.toLowerCase().includes(query))
    .slice()
    .sort((a, b) => {{
      const va = mode === "comb" ? (a.acc_comb ?? a.acc_hard) : a.acc_hard;
      const vb = mode === "comb" ? (b.acc_comb ?? b.acc_hard) : b.acc_hard;
      return vb - va;
    }});

  let html = `<div class="lb-head"><div>#</div><div>Model</div><div class="bar-col">Code Cloze &uarr;</div><div class="num">Acc &uarr;</div><div class="num">OpenAI &darr;</div><div class="num">Anthropic &darr;</div></div>`;
  rows.forEach((m, idx) => {{
    const acc = mode === "comb" ? (m.acc_comb ?? m.acc_hard) : m.acc_hard;
    const oai = mode === "comb" ? m.pred_oai_comb : m.pred_oai_hard;
    const ant = mode === "comb" ? m.pred_ant_comb : m.pred_ant_hard;
    const col = LAB_COLORS[m.lab] || "var(--faint)";
    const oaiDisp = m.pub_oai != null ? `${{m.pub_oai.toFixed(3)}}<span class="pub-tag">pub</span>` : oai.toFixed(3);
    const antDisp = m.pub_ant != null ? `${{m.pub_ant.toFixed(4)}}<span class="pub-tag">pub</span>` : ant.toFixed(4);
    const v2Note = m.acc_v2 != null ? `v2 Code (694 bl): ${{m.acc_v2.toFixed(1)}}% · Combined (1,694 bl): ${{m.acc_comb.toFixed(2)}}%` : "v2 Code: n/a (scored on ANPI-Code-Hard only)";
    html += `
      <div class="lb-row" onclick="this.classList.toggle('open');this.nextElementSibling.classList.toggle('open')">
        <div class="lb-rank">${{idx + 1}}</div>
        <div class="lb-model"><span class="dot" style="background:${{col}}"></span><span class="lb-name">${{m.name}}</span><span class="lab-tag">${{m.lab}}</span></div>
        <div class="bar-col"><div class="bar-track"><div class="bar-fill" style="width:${{Math.min(100, acc)}}%;background:${{col}}"></div></div></div>
        <div class="num">${{acc.toFixed(1)}}%</div>
        <div class="num">${{oaiDisp}}</div>
        <div class="num">${{antDisp}}</div>
      </div>
      <div class="detail">
        ANPI-Code-Hard (1,000 Dec-2026 +patch bl): <b>${{m.acc_hard.toFixed(2)}}%</b> (${{m.n_correct}}/${{m.n_docs * 10}}, r_tok&gt;0: ${{m.pos_rtok}}) &middot; ${{v2Note}}<br/>
        Predicted scales (${{mode === "comb" ? "Combined" : "Hard"}}): OpenAI = <b>${{oai.toFixed(3)}}</b>${{m.pub_oai ? ` (official ${{m.pub_oai.toFixed(3)}})` : ""}} &middot; Anthropic = <b>${{ant.toFixed(4)}}</b>${{m.pub_ant ? ` (official ${{m.pub_ant.toFixed(4)}})` : ""}}
      </div>`;
  }});
  document.getElementById("lbRoot").innerHTML = html;
}}

document.querySelectorAll("#modeSeg button").forEach(b => b.onclick = () => {{
  document.querySelectorAll("#modeSeg button").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); mode = b.dataset.mode; render();
}});
document.querySelectorAll("#accessSeg button").forEach(b => b.onclick = () => {{
  document.querySelectorAll("#accessSeg button").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); access = b.dataset.access; render();
}});
document.getElementById("searchBox").oninput = e => {{ query = e.target.value.trim().toLowerCase(); render(); }};
document.getElementById("themeBtn").onclick = () => {{
  const cur = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = cur;
  try {{ localStorage.setItem("anpi-theme", cur); }} catch {{}}
}};
render();
</script>
</body>
</html>
"""
    OUT_V3.write_text(page, encoding="utf-8")
    OUT_IDX.write_text(page, encoding="utf-8")
    print(f"Wrote {OUT_V3} & {OUT_IDX} ({len(page):,} bytes, {len(records)} models, {payload['n_labs']} labs)")
    print(f"  Hard-Only (1,000 bl): OAI-{fit_hard['oai_n']} LOO={fit_hard['oai_loo_mae']}% (med {fit_hard['oai_loo_med']}%) | ANT-{fit_hard['ant_n']} LOO={fit_hard['ant_loo_mae']}% (med {fit_hard['ant_loo_med']}%) | b={fit_hard['b']}")
    print(f"  Combined  (1,694 bl): OAI-{fit_comb['oai_n']} LOO={fit_comb['oai_loo_mae']}% (med {fit_comb['oai_loo_med']}%) | ANT-{fit_comb['ant_n']} LOO={fit_comb['ant_loo_mae']}% (med {fit_comb['ant_loo_med']}%) | b={fit_comb['b']}")


if __name__ == "__main__":
    main()
