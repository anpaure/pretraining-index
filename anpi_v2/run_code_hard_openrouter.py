"""Strict 0-CoT OpenRouter runner + Cross-Lab Shared-Slope LOO evaluator for ANPI-Code-Hard (+patch only).

Runs Anthropic-11, Gemini 4 (4 models), and remaining OpenAI-21 models on `runs/anpi_code_hard_patch.json`
(100 strictly `+`-patch Nov/Dec-2026 code docs = 1,000 zero-copy hard blanks), merges with our already-scored
OpenAI direct & Tinker traces, and evaluates standalone + cross-lab shared-slope LOO accuracy.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2.run_code_hard_openai import SYS_P, parse_10

BENCH_PATH = ROOT / "runs" / "anpi_code_hard_patch.json"
TRACE_DIR = ROOT / "runs" / "anpi_code_hard_traces"

# (openrouter_id, display_name, lab, rcfg, max_tok, workers, official_loss_or_None)
OR_SPECS: list[tuple[str, str, str, dict | None, int, int, float | None]] = [
    # --- Anthropic-11 (Dec 4 official losses) ---
    ("anthropic/claude-fable-5.2",    "Claude Fable 5.2",   "Anthropic", {"effort": "minimal"}, 160, 14, 0.2367),
    ("anthropic/claude-opus-5.5",     "Claude Opus 5.5",    "Anthropic", {"effort": "minimal"}, 160, 14, 0.2429),
    ("anthropic/claude-fable-5.1",    "Claude Fable 5.1",   "Anthropic", {"effort": "minimal"}, 160, 14, 0.2481),
    ("anthropic/claude-fable-5",      "Claude Fable 5",     "Anthropic", {"effort": "minimal"}, 160, 14, 0.2502),
    ("anthropic/claude-opus-5",       "Claude Opus 5",      "Anthropic", {"enabled": False},    160, 14, 0.2551),
    ("anthropic/claude-opus-4.8",     "Claude Opus 4.8",    "Anthropic", {"enabled": False},    160, 14, 0.2579),
    ("anthropic/claude-opus-4.7",     "Claude Opus 4.7",    "Anthropic", {"enabled": False},    160, 14, 0.2590),
    ("anthropic/claude-opus-4.6",     "Claude Opus 4.6",    "Anthropic", {"enabled": False},    160, 14, 0.2639),
    ("anthropic/claude-opus-4.5",     "Claude Opus 4.5",    "Anthropic", {"enabled": False},    160, 14, 0.2639),
    ("anthropic/claude-opus-4.1",     "Claude Opus 4.1",    "Anthropic", {"enabled": False},    160, 14, 0.2693),
    ("anthropic/claude-sonnet-4.5",   "Claude Sonnet 4.5",  "Anthropic", {"enabled": False},    160, 16, 0.2697),
    # --- Google Gemini 4 (4 frontier models) ---
    ("google/gemini-4-carbon",        "Gemini 4 Carbon",    "Google",    {"effort": "minimal"}, 256, 18, None),
    ("google/gemini-4-argon",         "Gemini 4 Argon",     "Google",    {"effort": "minimal"}, 256, 18, None),
    ("google/gemini-4-neon",          "Gemini 4 Neon",      "Google",    {"effort": "minimal"}, 256, 18, None),
    ("google/gemini-4-hydrogen",      "Gemini 4 Hydrogen",  "Google",    {"effort": "minimal"}, 256, 18, None),
    # --- Remaining OpenAI-21 published-loss models ---
    ("openai/gpt-5",                  "GPT-5",              "OpenAI",    {"effort": "minimal"}, 256, 20, 0.893),
    ("openai/gpt-5.6-luna",           "GPT-5.6 Luna",       "OpenAI",    {"effort": "none"},    160, 20, 0.889),
    ("openai/gpt-6-luna",             "GPT-6 Luna",         "OpenAI",    {"effort": "none"},    160, 20, 0.884),
    ("openai/gpt-5.6-terra",          "GPT-5.6 Terra",      "OpenAI",    {"effort": "none"},    160, 20, 0.862),
    ("openai/gpt-6.1-terra",          "GPT-6.1 Terra",      "OpenAI",    {"effort": "none"},    160, 20, 0.813),
    ("openai/gpt-5.4-mini",           "GPT-5.4 Mini",       "OpenAI",    {"effort": "none"},    160, 22, 0.913),
    ("openai/gpt-5.4-nano",           "GPT-5.4 Nano",       "OpenAI",    {"effort": "none"},    160, 22, 0.945),
    ("openai/gpt-4o-mini",            "GPT-4o-mini",        "OpenAI",    None,                  160, 22, 0.982),
    ("openai/gpt-4.1-mini",           "GPT-4.1 Mini",       "OpenAI",    None,                  160, 22, None),
    # --- Remaining Anthropic Sonnet & Haiku ---
    ("anthropic/claude-sonnet-5.5",   "Claude Sonnet 5.5",  "Anthropic", {"effort": "minimal"}, 160, 16, None),
    ("anthropic/claude-sonnet-5",     "Claude Sonnet 5",    "Anthropic", {"enabled": False},    160, 16, None),
    ("anthropic/claude-sonnet-4.6",   "Claude Sonnet 4.6",  "Anthropic", {"enabled": False},    160, 16, None),
    ("anthropic/claude-haiku-5.5",    "Claude Haiku 5.5",   "Anthropic", {"enabled": False},    160, 18, None),
    ("anthropic/claude-haiku-4.5",    "Claude Haiku 4.5",   "Anthropic", {"enabled": False},    160, 20, None),
    # --- Google Gemini 3 Flash & Gemma 4 ---
    ("google/gemini-3.8-flash",       "Gemini 3.8 Flash",   "Google",    {"effort": "minimal"}, 256, 20, None),
    ("google/gemini-3.7-flash",       "Gemini 3.7 Flash",   "Google",    {"effort": "minimal"}, 256, 20, None),
    ("google/gemini-3.6-flash",       "Gemini 3.6 Flash",   "Google",    {"effort": "minimal"}, 256, 20, None),
    ("google/gemini-3.5-flash",       "Gemini 3.5 Flash",   "Google",    {"effort": "minimal"}, 256, 20, None),
    ("google/gemini-3-flash-preview", "Gemini 3 Flash",     "Google",    {"enabled": False},    160, 20, None),
    ("google/gemma-4-31b-it",         "Gemma 4 31B",        "Google",    {"enabled": False},    160, 20, None),
    ("google/gemma-4-26b-a4b-it",     "Gemma 4 26B-A4B",    "Google",    {"enabled": False},    160, 20, None),
    # --- Top Other Frontier & Open-Weight Labs (skipping flaky x-ai Grok endpoints) ---
    ("deepseek/deepseek-v4-pro",      "DeepSeek V4 Pro",    "DeepSeek",  {"enabled": False},    160, 18, None),
    ("deepseek/deepseek-v4-flash",    "DeepSeek V4 Flash",  "DeepSeek",  {"enabled": False},    160, 18, None),
    ("deepseek/deepseek-v3.2",        "DeepSeek V3.2",      "DeepSeek",  {"enabled": False},    160, 20, None),
    ("moonshotai/kimi-k3",            "Kimi K3",            "Moonshot",  {"enabled": False},    160, 18, None),
    ("qwen/qwen4-max",                "Qwen4 Max",          "Qwen",      {"enabled": False},    160, 18, None),
    ("qwen/qwen3.7-max",              "Qwen3.7 Max",        "Qwen",      {"enabled": False},    160, 18, None),
    ("qwen/qwen3.8-flash",            "Qwen3.8 Flash",      "Qwen",      {"enabled": False},    160, 20, None),
    ("tencent/hy4",                   "Tencent Hy4",        "Tencent",   {"enabled": False},    160, 18, None),
    ("xiaomi/mimo-v2.6-pro",          "MiMo-V2.6-Pro",      "Xiaomi",    {"enabled": False},    160, 18, None),
    ("xiaomi/mimo-v2.6-flash",        "MiMo-V2.6-Flash",    "Xiaomi",    {"enabled": False},    160, 20, None),
    ("z-ai/glm-5.2",                  "GLM-5.2",            "Zhipu",     {"enabled": False},    160, 18, None),
    ("z-ai/glm-5.1",                  "GLM-5.1",            "Zhipu",     {"enabled": False},    160, 18, None),
]


def call_or(api_key: str, mid: str, rcfg: dict | None, max_tok: int, doc: dict) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://anpaure.github.io/pretraining-index/",
        "X-Title": "ANPI-Code-Hard",
    }
    tot_cost = 0.0
    last_err = ""
    for att in range(5):
        body: dict = {
            "model": mid,
            "messages": [
                {"role": "system", "content": SYS_P},
                {"role": "user", "content": doc["masked_text"]},
            ],
            "temperature": 0,
            "max_tokens": max_tok,
        }
        if rcfg is not None:
            body["reasoning"] = rcfg
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            msg = obj["choices"][0]["message"]
            raw = (msg.get("content") or "").strip()
            usage = obj.get("usage") or {}
            tot_cost += float(usage.get("cost") or 0.0)
            r_tok = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
            preds = parse_10(raw)
            if preds is not None:
                hits = sum(p.lower() == g.lower() for p, g in zip(preds, doc["answers"]))
                return {
                    "doc_id": doc["doc_id"],
                    "ok": True,
                    "preds": preds,
                    "n_correct": hits,
                    "r_tok": r_tok,
                    "cost": round(tot_cost, 6),
                }
            last_err = f"parse:{raw[:60]}"
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}: {e.read().decode('utf-8', errors='ignore')[:160]}"
            time.sleep(1.5 * (2 ** att))
        except Exception as e:
            last_err = str(e)[:120]
            time.sleep(1.5 * (2 ** att))
    return {"doc_id": doc["doc_id"], "ok": False, "error": last_err, "cost": round(tot_cost, 6)}


def run_one_model(api_key: str, mid: str, name: str, rcfg: dict | None, max_tok: int, workers: int, docs: list[dict]) -> tuple[list[dict], float]:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    p = TRACE_DIR / f"{mid.replace('/', '__')}.jsonl"
    done: dict[str, dict] = {}
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("ok"):
                done[r["doc_id"]] = r
    todo = [d for d in docs if d["doc_id"] not in done]
    t0 = time.time()
    spend = 0.0
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(call_or, api_key, mid, rcfg, max_tok, d) for d in todo]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                spend += float(r.get("cost") or 0.0)
                if r.get("ok"):
                    done[r["doc_id"]] = r
        p.write_text("\n".join(json.dumps(r) for r in done.values()) + "\n", encoding="utf-8")
    rows = [done[d["doc_id"]] for d in docs if d["doc_id"] in done]
    tot_c = sum(r["n_correct"] for r in rows)
    tot_b = len(rows) * 10
    pos_r = sum(1 for r in rows if r.get("r_tok", 0) > 0)
    acc = 100.0 * tot_c / max(1, tot_b)
    dt = time.time() - t0 if todo else 0.0
    print(f"  {name:18s} ({mid:28s}): {len(rows):3d}/100 ok | acc={acc:5.2f}% | r_tok>0:{pos_r:2d} | ${spend:5.2f} | {dt:4.1f}s", flush=True)
    return rows, spend


def loo_summary(label: str, pts: list[tuple[str, float, float]]) -> None:
    xs = np.array([math.log(max(1e-4, 1.0 - a)) for _, a, _ in pts])
    ys = np.array([math.log(l) for _, _, l in pts])
    errs = []
    for i in range(len(pts)):
        m = np.arange(len(pts)) != i
        b, a = np.polyfit(xs[m], ys[m], 1)
        pred = math.exp(a + b * xs[i])
        errs.append(100.0 * abs(pred - pts[i][2]) / pts[i][2])
    def rank(arr):
        order = np.argsort(arr)
        r = np.empty_like(order, dtype=float)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            r[order[i:j+1]] = 0.5 * (i + j)
            i = j + 1
        return r
    rho = float(np.corrcoef(rank(xs), rank(ys))[0, 1])
    b_full, _ = np.polyfit(xs, ys, 1)
    print(f"\n=== {label} (n={len(pts)}, slope b={b_full:.4f}) ===")
    print(f"LOO MAE = {np.mean(errs):.2f}% | Median = {np.median(errs):.2f}% | Max = {np.max(errs):.2f}% | Pearson r = {np.corrcoef(xs, ys)[0,1]:.4f} | Spearman = {rho:.4f}")
    for (nm, acc, loss), err in zip(pts, errs):
        print(f"  {nm:18s} | acc={acc*100:5.2f}% | actual={loss:.4f} | LOO err={err:4.2f}%")


def main() -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in env.")
    docs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"]
    dids = {d["doc_id"] for d in docs}
    print(f"Running {len(OR_SPECS)} OpenRouter models on {len(docs)} strictly +patch ANPI-Code-Hard docs (1,000 blanks)...", flush=True)

    tot_spend = 0.0
    ant_pts: list[tuple[str, float, float]] = []
    oai_pts: list[tuple[str, float, float]] = []
    goog_pts: list[tuple[str, float]] = []

    for mid, name, lab, rcfg, max_tok, workers, loss in OR_SPECS:
        rows, sp = run_one_model(api_key, mid, name, rcfg, max_tok, workers, docs)
        tot_spend += sp
        if len(rows) >= 90:
            acc = sum(r["n_correct"] for r in rows) / (len(rows) * 10.0)
            if lab == "Anthropic" and loss is not None:
                ant_pts.append((name, acc, loss))
            elif lab == "OpenAI" and loss is not None:
                oai_pts.append((name, acc, loss))
            elif lab == "Google":
                goog_pts.append((name, acc))

    # Add the 13 OpenAI-direct published models we already scored
    direct_oai = [
        ("gpt-4o-2024-08-06", "GPT-4o", 0.904),
        ("gpt-4.1", "GPT-4.1", 0.902),
        ("gpt-5.1", "GPT-5.1", 0.893),
        ("gpt-5.2", "GPT-5.2", 0.888),
        ("gpt-5.3-codex", "GPT-5.3 Codex", 0.871),
        ("gpt-5.4", "GPT-5.4", 0.871),
        ("gpt-5.5", "GPT-5.5", 0.848),
        ("gpt-5.6-sol", "GPT-5.6 Sol", 0.828),
        ("gpt-6-sol", "GPT-6 Sol", 0.838),
        ("gpt-6-astra", "GPT-6 Astra", 0.783),
        ("gpt-6.1-sol", "GPT-6.1 Sol", 0.788),
        ("gpt-6.2-sol", "GPT-6.2 Sol", 0.772),
        ("gpt-6.2-astra", "GPT-6.2 Astra", 0.761),
    ]
    for mid, nm, loss in direct_oai:
        p = TRACE_DIR / f"{mid}.jsonl"
        if p.exists():
            rs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            rs = [r for r in rs if r["doc_id"] in dids]
            oai_pts.append((nm, sum(r["n_correct"] for r in rs) / (len(rs) * 10.0), loss))
    # Plus gpt-oss-120b (0.950) from Tinker
    tink_120 = ROOT / "runs" / "anpi_code_hard_tinker" / "gpt-oss-120b.json"
    if tink_120.exists():
        oai_pts.append(("gpt-oss-120b", json.loads(tink_120.read_text())["acc"], 0.950))

    print(f"\nTotal OpenRouter spend: ${tot_spend:.2f}")
    if len(ant_pts) >= 5:
        loo_summary("Anthropic-11 on ANPI-Code-Hard (1,000 +patch blanks)", sorted(ant_pts, key=lambda x: x[2]))
    if len(oai_pts) >= 5:
        loo_summary(f"OpenAI-{len(oai_pts)} on ANPI-Code-Hard (1,000 +patch blanks)", sorted(oai_pts, key=lambda x: x[2]))
    if goog_pts:
        print("\n=== Gemini 4 Frontier on ANPI-Code-Hard ===")
        for nm, acc in sorted(goog_pts, key=lambda x: -x[1]):
            print(f"  {nm:18s} | acc={acc*100:5.2f}%")


if __name__ == "__main__":
    main()
