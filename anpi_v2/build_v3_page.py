"""Build ANPI v3 (`docs/v3.html` & `docs/index.html`) using the EXACT same `templates/leaderboard.html`
design system as ANPI v2 (identical icons, CI whiskers, expandable drawers, scatter plots, and styling).

Upgrades Frontier Code AND General (ANPI) on all models with verifiable per-doc JSONL traces on
strictly unique non-colliding `+`-patch `ANPI-Code-Hard` (`runs/anpi_code_hard_clean82.json`:
82 unique Dec-2026 zero-copy hard docs = 820 blanks + 694 Nov-2026 `+`-patch blanks = 1,514 blanks),
refits the exact same shared-slope WLS cross-lab calibration (`calibration.py`), and defaults to
Frontier Code mode while preserving the `General (ANPI)` toggle and the top-right `v3 | v2 | v1` switcher.
"""

from __future__ import annotations

import copy
import json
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

BENCH_PATH = ROOT / "runs" / "anpi_code_hard_clean82.json"
TRACE_DIR = ROOT / "runs" / "anpi_code_hard_traces"
OUT_V3 = ROOT / "docs" / "v3.html"
OUT_IDX = ROOT / "docs" / "index.html"
OUT_JSON = ROOT / "runs" / "anpi_v3_calibrated.json"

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
        by_d = {}
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("ok") and r["doc_id"] in dids:
                by_d[r["doc_id"]] = r
        if len(by_d) >= 78:
            accs[name] = sum(r["n_correct"] for r in by_d.values()) / (len(by_d) * 10.0)
            counts[name] = len(by_d)
    return accs, counts


def main() -> None:
    hard_accs, hard_counts = load_hard_accs()
    data = copy.deepcopy(v2p.build_data())

    models_v3: list[dict] = []
    for m in data["models"]:
        hkey = m["name"] if m["name"] in hard_accs else ALIAS_TO_HARD.get(m["name"])
        if hkey is None or hkey not in hard_accs:
            continue
        a_hard = hard_accs[hkey]
        a_v2 = m["code_acc"] / 100.0
        a_comb = (a_hard * 820.0 + a_v2 * 694.0) / 1514.0
        m["code_acc_v2"] = m["code_acc"]
        m["code_acc_hard"] = round(a_hard * 100.0, 2)
        m["n_hard_ok"] = hard_counts[hkey]
        m["code_acc"] = round(a_comb * 100.0, 2)
        m["domains"]["code"] = m["code_acc"]
        # Recompute 5-domain equal-weight Cloze accuracy with the upgraded 1,514-blank code domain!
        acc_5dom = (
            m["domains"]["code"]
            + m["domains"]["essays"]
            + m["domains"]["news"]
            + m["domains"]["papers"]
            + m["domains"]["reference"]
        ) / 5.0
        m["acc_ci"] = round(acc_5dom, 2)
        m["x_cloze"] = round(float(np.log(max(1e-4, 1.0 - acc_5dom / 100.0))), 4)
        models_v3.append(m)

    # Recompute General (ANPI) x_dual using the upgraded 5-domain x_cloze + v1 continuation
    xc_arr = np.array([m["x_cloze"] for m in models_v3], dtype=float)
    xv_arr = np.array([m["x_v1"] for m in models_v3], dtype=float)
    zc = (xc_arr - xc_arr.mean()) / xc_arr.std()
    zv = (xv_arr - xv_arr.mean()) / xv_arr.std()
    xd_arr = 0.5 * zc + 0.5 * zv
    for i, m in enumerate(models_v3):
        m["x_dual"] = round(float(xd_arr[i]), 4)

    # Refit shared-slope Frontier Code calibration on the upgraded 1,514-blank combined code_acc!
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

    # Recompute exact LOO holdouts for both OpenAI & Anthropic on upgraded 1,514-blank code_acc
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
    data["meta"]["version"] = "ANPI v3 (1,514-Blank Strictly +Patch Frontier Code + General ANPI)"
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
    # Default v3 to Frontier Code mode so the upgraded 1,514-blank Frontier Code leaderboard is front-and-center
    page = page.replace('let activeModeKey = "general";', 'let activeModeKey = "code";')
    page = page.replace(
        'Code-only fill-in-the-blank (694 code blanks), anchored to GPT-4o\\u00a0=\\u00a0100 / Opus\\u00a04.5\\u00a0=\\u00a0125 and mapped onto OpenAI & Anthropic codebase losses (lower is better).',
        'Strictly +patch Frontier Code (1,514 unique blanks), anchored to GPT-4o\\u00a0=\\u00a0100 / Opus\\u00a04.5\\u00a0=\\u00a0125 and mapped onto OpenAI & Anthropic codebase losses (lower is better).',
    )

    OUT_V3.write_text(page, encoding="utf-8")
    OUT_IDX.write_text(page, encoding="utf-8")
    n82 = sum(1 for m in models_v3 if m["n_hard_ok"] == 82)
    print(f"Built pixel-identical ANPI v3: {len(models_v3)} models ({n82} at 82/82), {data['meta']['n_labs']} labs ({len(page):,} bytes)")
    print(f"  OpenAI-{len(oai_ch)} LOO: {data['meta']['code_scales'][0]['loo_mape']}% ({data['meta']['code_scales'][0]['loo_covered']}/{len(oai_ch)} covered)")
    print(f"  Anthropic-{len(ant_ch)} LOO: {data['meta']['code_scales'][1]['loo_mape']}% ({data['meta']['code_scales'][1]['loo_covered']}/{len(ant_ch)} covered)")


if __name__ == "__main__":
    main()
