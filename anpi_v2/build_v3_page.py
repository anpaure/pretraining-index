"""Build ANPI v3 (`docs/v3.html` & `docs/index.html`) using the EXACT same `templates/leaderboard.html`
design system as ANPI v2 (identical icons, CI whiskers, expandable drawers, scatter plots, and styling).

Upgrades Frontier Code on all 71 models scored on strictly `+`-patch `ANPI-Code-Hard` (1,000 Dec-2026
zero-copy hard blanks + 694 Nov-2026 `+`-patch blanks = 1,694 uncontaminated code blanks), refits
the exact same shared-slope WLS cross-lab calibration (`calibration.py`), and defaults to Frontier Code
mode while preserving the `General (ANPI)` toggle and the top-right `v3 | v2 | v1` version switcher.
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2 import build_v2_page as v2p
from anpi_v2.calibration import (
    ANTHROPIC_LOSS,
    OPENAI_LOSS,
    fit_shared_slope_wls,
    predict_shared_log,
)

BENCH_PATH = ROOT / "runs" / "anpi_code_hard_patch.json"
TRACE_DIR = ROOT / "runs" / "anpi_code_hard_traces"
TINKER_DIR = ROOT / "runs" / "anpi_code_hard_tinker"
OUT_V3 = ROOT / "docs" / "v3.html"
OUT_IDX = ROOT / "docs" / "index.html"
OUT_JSON = ROOT / "runs" / "anpi_v3_calibrated.json"

# (display_name, source_type, filename)
HARD_FILES: list[tuple[str, str, str]] = [
    ("GPT-6.3 Astra",       "jsonl",  "gpt-6.3-astra.jsonl"),
    ("GPT-6.2 Astra",       "jsonl",  "gpt-6.2-astra.jsonl"),
    ("GPT-6.2 Sol",         "jsonl",  "gpt-6.2-sol.jsonl"),
    ("GPT-6 Astra",         "jsonl",  "gpt-6-astra.jsonl"),
    ("GPT-6.1 Sol",         "jsonl",  "gpt-6.1-sol.jsonl"),
    ("GPT-6.1 Terra",       "jsonl",  "openai__gpt-6.1-terra.jsonl"),
    ("GPT-5.6 Sol",         "jsonl",  "gpt-5.6-sol.jsonl"),
    ("GPT-6 Sol",           "jsonl",  "gpt-6-sol.jsonl"),
    ("GPT-5.5",             "jsonl",  "gpt-5.5.jsonl"),
    ("GPT-5.6 Terra",       "jsonl",  "openai__gpt-5.6-terra.jsonl"),
    ("GPT-5.3 Codex",       "jsonl",  "gpt-5.3-codex.jsonl"),
    ("GPT-5.4",             "jsonl",  "gpt-5.4.jsonl"),
    ("GPT-6 Luna",          "jsonl",  "openai__gpt-6-luna.jsonl"),
    ("GPT-5.2",             "jsonl",  "gpt-5.2.jsonl"),
    ("GPT-5.6 Luna",        "jsonl",  "openai__gpt-5.6-luna.jsonl"),
    ("GPT-5",               "jsonl",  "openai__gpt-5.jsonl"),
    ("GPT-5.1",             "jsonl",  "gpt-5.1.jsonl"),
    ("GPT-4.1",             "jsonl",  "gpt-4.1.jsonl"),
    ("GPT-4o",              "jsonl",  "gpt-4o-2024-08-06.jsonl"),
    ("GPT-5.4 Mini",        "jsonl",  "openai__gpt-5.4-mini.jsonl"),
    ("GPT-4.1 Mini",        "jsonl",  "openai__gpt-4.1-mini.jsonl"),
    ("gpt-oss-120b",        "tinker", "gpt-oss-120b.json"),
    ("gpt-oss-20b",         "tinker", "gpt-oss-20b.json"),
    ("GPT-5.4 Nano",        "jsonl",  "openai__gpt-5.4-nano.jsonl"),
    ("GPT-4o-mini",         "jsonl",  "openai__gpt-4o-mini.jsonl"),
    ("Claude Fable 5.2",    "jsonl",  "anthropic__claude-fable-5.2.jsonl"),
    ("Claude Opus 5.5",     "jsonl",  "anthropic__claude-opus-5.5.jsonl"),
    ("Claude Fable 5.1",    "jsonl",  "anthropic__claude-fable-5.1.jsonl"),
    ("Claude Fable 5",      "jsonl",  "anthropic__claude-fable-5.jsonl"),
    ("Claude Sonnet 5.5",   "jsonl",  "anthropic__claude-sonnet-5.5.jsonl"),
    ("Claude Opus 5",       "jsonl",  "anthropic__claude-opus-5.jsonl"),
    ("Claude Opus 4.8",     "jsonl",  "anthropic__claude-opus-4.8.jsonl"),
    ("Claude Opus 4.7",     "jsonl",  "anthropic__claude-opus-4.7.jsonl"),
    ("Claude Opus 4.6",     "jsonl",  "anthropic__claude-opus-4.6.jsonl"),
    ("Claude Opus 4.5",     "jsonl",  "anthropic__claude-opus-4.5.jsonl"),
    ("Claude Opus 4.1",     "jsonl",  "anthropic__claude-opus-4.1.jsonl"),
    ("Claude Sonnet 5",     "jsonl",  "anthropic__claude-sonnet-5.jsonl"),
    ("Claude Sonnet 4.6",   "jsonl",  "anthropic__claude-sonnet-4.6.jsonl"),
    ("Claude Sonnet 4.5",   "jsonl",  "anthropic__claude-sonnet-4.5.jsonl"),
    ("Claude Haiku 5.5",    "jsonl",  "anthropic__claude-haiku-5.5.jsonl"),
    ("Claude Haiku 4.5",    "jsonl",  "anthropic__claude-haiku-4.5.jsonl"),
    ("Gemini 4 Carbon",     "jsonl",  "google__gemini-4-carbon.jsonl"),
    ("Gemini 4 Argon",      "jsonl",  "google__gemini-4-argon.jsonl"),
    ("Gemini 4 Neon",       "jsonl",  "google__gemini-4-neon.jsonl"),
    ("Gemini 4 Hydrogen",   "jsonl",  "google__gemini-4-hydrogen.jsonl"),
    ("Gemini 3.8 Flash",    "jsonl",  "google__gemini-3.8-flash.jsonl"),
    ("Gemini 3.7 Flash",    "jsonl",  "google__gemini-3.7-flash.jsonl"),
    ("Gemini 3.6 Flash",    "jsonl",  "google__gemini-3.6-flash.jsonl"),
    ("Gemini 3.5 Flash",    "jsonl",  "google__gemini-3.5-flash.jsonl"),
    ("Gemini 3 Flash",      "jsonl",  "google__gemini-3-flash-preview.jsonl"),
    ("Gemma 4 31B",         "jsonl",  "google__gemma-4-31b-it.jsonl"),
    ("Gemma 4 26B-A4B",     "jsonl",  "google__gemma-4-26b-a4b-it.jsonl"),
    ("DeepSeek V4 Pro",     "jsonl",  "deepseek__deepseek-v4-pro.jsonl"),
    ("DeepSeek V4 Flash",   "jsonl",  "deepseek__deepseek-v4-flash.jsonl"),
    ("DeepSeek V4.1 Flash", "tinker", "deepseek-v4.1-flash.json"),
    ("DeepSeek V3.2",       "jsonl",  "deepseek__deepseek-v3.2.jsonl"),
    ("Kimi K3.1 Pro",       "tinker", "kimi-k3.1-pro.json"),
    ("Kimi K3",             "jsonl",  "moonshotai__kimi-k3.jsonl"),
    ("Qwen4 Max",           "jsonl",  "qwen__qwen4-max.jsonl"),
    ("Qwen3.7 Max",         "jsonl",  "qwen__qwen3.7-max.jsonl"),
    ("Qwen3.8 Flash",       "jsonl",  "qwen__qwen3.8-flash.jsonl"),
    ("Qwen3.8-27B",         "tinker", "qwen3.8-27b.json"),
    ("Qwen3.6-35B",         "tinker", "qwen3.6-35b.json"),
    ("Tencent Hy4",         "jsonl",  "tencent__hy4.jsonl"),
    ("MiMo-V2.6-Pro",       "jsonl",  "xiaomi__mimo-v2.6-pro.jsonl"),
    ("MiMo-V2.6-Flash",     "jsonl",  "xiaomi__mimo-v2.6-flash.jsonl"),
    ("GLM-5.3",             "tinker", "glm-5.3.json"),
    ("GLM-5.3 Flash",       "tinker", "glm-5.3-flash.json"),
    ("GLM-5.2",             "jsonl",  "z-ai__glm-5.2.jsonl"),
    ("GLM-5.1",             "jsonl",  "z-ai__glm-5.1.jsonl"),
    ("Nemotron 3 Super",    "tinker", "nemotron-3-super.json"),
]


def load_hard_accs() -> dict[str, float]:
    docs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"]
    dids = {d["doc_id"] for d in docs}
    out: dict[str, float] = {}
    for name, stype, fname in HARD_FILES:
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
            if len(by_d) >= 85:
                out[name] = sum(r["n_correct"] for r in by_d.values()) / (len(by_d) * 10.0)
        else:
            p = TINKER_DIR / fname
            if not p.exists():
                continue
            obj = json.loads(p.read_text(encoding="utf-8"))
            if obj.get("n_ok", 0) >= 85:
                out[name] = float(obj["acc"])
    return out


def main() -> None:
    hard_accs = load_hard_accs()
    data = copy.deepcopy(v2p.build_data())

    # Filter to models scored on ANPI-Code-Hard (preserving exact v2 schema & fields)
    # Handle name aliases between v2 and HARD_FILES
    alias_to_hard = {
        "DeepSeek V4 Pro Base": "DeepSeek V4 Pro",
        "DeepSeek V4 Flash Base": "DeepSeek V4 Flash",
        "DeepSeek V4.1 Flash (1017)": "DeepSeek V4.1 Flash",
        "Nemotron 3 Super Base": "Nemotron 3 Super",
    }
    models_v3: list[dict] = []
    for m in data["models"]:
        hkey = m["name"] if m["name"] in hard_accs else alias_to_hard.get(m["name"])
        if hkey is None or hkey not in hard_accs:
            continue
        a_hard = hard_accs[hkey]
        a_v2 = m["code_acc"] / 100.0
        a_comb = (a_hard * 1000.0 + a_v2 * 694.0) / 1694.0
        m["code_acc_v2"] = m["code_acc"]
        m["code_acc_hard"] = round(a_hard * 100.0, 2)
        m["code_acc"] = round(a_comb * 100.0, 2)
        m["domains"]["code"] = m["code_acc"]
        models_v3.append(m)

    # Refit shared-slope Frontier Code calibration on the upgraded 1,694-blank combined code_acc!
    oai_code_m = [m for m in models_v3 if m["name"] in OPENAI_LOSS]
    ant_code_m = [m for m in models_v3 if m["name"] in ANTHROPIC_LOSS]
    x_code = lambda m: float(np.log(max(1e-4, 1.0 - m["code_acc"] / 100.0)))

    code_shared_fit = fit_shared_slope_wls({
        "openai": (np.array([x_code(m) for m in oai_code_m]), np.array([OPENAI_LOSS[m["name"]] for m in oai_code_m])),
        "anthropic": (np.array([x_code(m) for m in ant_code_m]), np.array([ANTHROPIC_LOSS[m["name"]] for m in ant_code_m])),
    })
    sigma_x_code = float(data["meta"]["code_shared_fit"].get("sigma_x", 0.0))
    code_shared_fit["sigma_x"] = sigma_x_code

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

    # Recompute exact LOO holdouts for both OpenAI & Anthropic on upgraded 1,694-blank code_acc
    def compute_code_holdouts(lab_models: list[dict], loss_map: dict[str, float], other_models: list[dict], other_loss: dict[str, float], lab_key: str) -> list[dict]:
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
            rows.append({
                "name": m["name"],
                "measured": meas,
                "predicted": round(est, 4),
                "interval": [round(ilo, 4), round(ihi, 4)],
                "error_pct": round(100.0 * (est - meas) / meas, 2),
            })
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
        within_w = [100.0 * (m["code_scales"][key]["interval"][1] - m["code_scales"][key]["interval"][0]) / (2.0 * m["code_scales"][key]["est"]) for m in models_v3 if m["lab"] == lab_name]
        cross_w = [100.0 * (m["code_scales"][key]["interval"][1] - m["code_scales"][key]["interval"][0]) / (2.0 * m["code_scales"][key]["est"]) for m in models_v3 if m["lab"] != lab_name]
        sm["interval_within_pct"] = round(float(np.median(within_w)), 1)
        sm["interval_cross_pct"] = round(float(np.median(cross_w)), 1)

    data["models"] = models_v3
    data["meta"]["version"] = "ANPI v3 (1,694-Blank Strictly +Patch Frontier Code + General ANPI)"
    data["meta"]["n_models"] = len(models_v3)
    data["meta"]["n_labs"] = len({m["lab"] for m in models_v3})
    data["meta"]["code_shared_fit"] = code_shared_fit
    data["meta"]["honest"]["interval_pct"]["within_openai"] = data["meta"]["code_scales"][0]["interval_within_pct"]
    data["meta"]["honest"]["interval_pct"]["cross_lab"] = data["meta"]["code_scales"][0]["interval_cross_pct"]

    OUT_JSON.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    # Render through the EXACT SAME leaderboard.html template as ANPI v2!
    page = v2p.render_html(data)
    page = page.replace("<title>Anpaure Pretraining Index (ANPI v2)</title>", "<title>Anpaure Pretraining Index (ANPI v3)</title>")
    page = page.replace("<h1>Anpaure Pretraining Index (ANPI v2)</h1>", "<h1>Anpaure Pretraining Index (ANPI v3)</h1>")
    page = page.replace('<a href="./index.html">v3</a>', '<a href="./index.html" class="active" aria-current="page">v3</a>')
    page = page.replace('<a href="./v2.html" class="active" aria-current="page">v2</a>', '<a href="./v2.html">v2</a>')
    # Default v3 to Frontier Code mode so the upgraded 1,694-blank Frontier Code leaderboard is front-and-center
    page = page.replace('let activeModeKey = "general";', 'let activeModeKey = "code";')
    page = page.replace(
        'Code-only fill-in-the-blank (694 code blanks), mapped onto OpenAI\\u2019s and Anthropic\\u2019s published codebase loss scales via one shared slope (<1.0% LOO on both labs). Lower is better on lab columns.',
        'Strictly +patch Frontier Code fill-in-the-blank (1,694 uncontaminated code blanks: 1,000 Dec-2026 zero-copy hard blanks + 694 Nov-2026 blanks), mapped onto OpenAI\\u2019s and Anthropic\\u2019s published codebase loss scales via one shared slope. Lower is better on lab columns.',
    )

    OUT_V3.write_text(page, encoding="utf-8")
    OUT_IDX.write_text(page, encoding="utf-8")
    print(f"Built pixel-identical ANPI v3 from leaderboard.html: {len(models_v3)} models, {data['meta']['n_labs']} labs ({len(page):,} bytes)")
    print(f"  OpenAI-{len(oai_ch)} LOO: {data['meta']['code_scales'][0]['loo_mape']}% ({data['meta']['code_scales'][0]['loo_covered']}/{len(oai_ch)} covered)")
    print(f"  Anthropic-{len(ant_ch)} LOO: {data['meta']['code_scales'][1]['loo_mape']}% ({data['meta']['code_scales'][1]['loo_covered']}/{len(ant_ch)} covered)")


if __name__ == "__main__":
    main()
