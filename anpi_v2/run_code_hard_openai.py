"""Strict 0-CoT OpenAI direct runner + LOO loss evaluator for ANPI-Code-Hard (300 docs, 3,000 strict zero-copy hard blanks).

Runs the OpenAI published-loss ladder (plus GPT-6.3 Astra) directly via OpenAI's API with strict r_tok == 0,
caches per-model traces to `runs/anpi_code_hard_traces/`, and compares LOO accuracy against OpenAI's Dec 5
official pretraining losses vs. ANPI v2's 694-blank Frontier Code.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2.calibration import OPENAI_LOSS

BENCH_PATH = ROOT / "runs" / "anpi_code_hard_patch.json"
TRACE_DIR = ROOT / "runs" / "anpi_code_hard_traces"

# (api_model_id, display_name, mode, official_loss_or_None)
# mode: "chat4" (max_tokens), "chat5" (max_completion_tokens + reasoning_effort), "responses" (/v1/responses)
OPENAI_LADDER: list[tuple[str, str, str, float | None]] = [
    ("gpt-4o-2024-08-06", "GPT-4o",        "chat4",     0.904),
    ("gpt-4.1",           "GPT-4.1",       "chat4",     0.902),
    ("gpt-5.1",           "GPT-5.1",       "chat5",     0.893),
    ("gpt-5.2",           "GPT-5.2",       "chat5",     0.888),
    ("gpt-5.3-codex",     "GPT-5.3 Codex", "responses", 0.871),
    ("gpt-5.4",           "GPT-5.4",       "chat5",     0.871),
    ("gpt-5.5",           "GPT-5.5",       "chat5",     0.848),
    ("gpt-5.6-sol",       "GPT-5.6 Sol",   "chat5",     0.828),
    ("gpt-6-sol",         "GPT-6 Sol",     "chat5",     0.838),
    ("gpt-6-astra",       "GPT-6 Astra",   "chat5",     0.783),
    ("gpt-6.1-sol",       "GPT-6.1 Sol",   "chat5",     0.788),
    ("gpt-6.2-sol",       "GPT-6.2 Sol",   "chat5",     0.772),
    ("gpt-6.2-astra",     "GPT-6.2 Astra", "chat5",     0.761),
    ("gpt-6.3-astra",     "GPT-6.3 Astra", "chat5",     None),
]

SYS_P = (
    "You are filling in 10 missing tokens (___1___ through ___10___) in a source code excerpt. "
    "CRITICAL: Do NOT think, reason, or explain. "
    "Output ONLY a numbered list 1..10, one token per line (`1: token` ... `10: token`), "
    "with no markdown, no quotes, and no explanation."
)


def parse_10(raw: str) -> list[str] | None:
    preds = [""] * 10
    for ln in (raw or "").splitlines():
        m = re.match(r"^\s*(\d+)[\.\)\:\-\s]+([A-Za-z_][A-Za-z0-9_]*)", ln.strip())
        if m:
            k = int(m.group(1))
            if 1 <= k <= 10 and not preds[k - 1]:
                preds[k - 1] = m.group(2)
    return preds if sum(bool(x) for x in preds) >= 8 else None


def call_one(api_key: str, model: str, mode: str, doc: dict) -> dict:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    efforts = ["none", "minimal", "low"] if mode in ("chat5", "responses") else [None]
    eff_idx = 0
    last_err = ""
    for att in range(6):
        if mode == "responses":
            url = "https://api.openai.com/v1/responses"
            body: dict = {
                "model": model,
                "instructions": SYS_P,
                "input": doc["masked_text"],
                "reasoning": {"effort": efforts[eff_idx]},
                "max_output_tokens": 180,
            }
        else:
            url = "https://api.openai.com/v1/chat/completions"
            body = {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYS_P},
                    {"role": "user", "content": doc["masked_text"]},
                ],
            }
            if mode == "chat5":
                body["max_completion_tokens"] = 180
                if efforts[eff_idx] is not None:
                    body["reasoning_effort"] = efforts[eff_idx]
            else:
                body["max_tokens"] = 180
                body["temperature"] = 0

        data = json.dumps(body).encode("utf-8")
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            if mode == "responses":
                raw = obj.get("output_text") or ""
                if not raw:
                    for item in obj.get("output") or []:
                        for c in item.get("content") or []:
                            if c.get("text"):
                                raw += c["text"]
                usage = obj.get("usage") or {}
                r_tok = ((usage.get("output_tokens_details") or {}).get("reasoning_tokens")) or 0
                ptok = usage.get("input_tokens", 0)
                ctok = usage.get("output_tokens", 0)
            else:
                raw = (obj["choices"][0]["message"].get("content") or "").strip()
                usage = obj.get("usage") or {}
                r_tok = ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0
                ptok = usage.get("prompt_tokens", 0)
                ctok = usage.get("completion_tokens", 0)
            preds = parse_10(raw)
            if preds is not None:
                hits = [p.lower() == g.lower() for p, g in zip(preds, doc["answers"])]
                return {
                    "doc_id": doc["doc_id"],
                    "ok": True,
                    "preds": preds,
                    "n_correct": sum(hits),
                    "r_tok": int(r_tok),
                    "effort_used": efforts[eff_idx],
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                }
            last_err = f"parse_fail:{raw[:80]}"
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="ignore")[:240]
            last_err = f"HTTP {e.code}: {err_txt}"
            if e.code == 400 and "effort" in err_txt and eff_idx + 1 < len(efforts):
                eff_idx += 1
                continue
            time.sleep(1.5 * (2 ** att))
        except Exception as e:
            last_err = str(e)[:180]
            time.sleep(1.5 * (2 ** att))
    return {"doc_id": doc["doc_id"], "ok": False, "error": last_err}


def run_model(api_key: str, model: str, name: str, mode: str, docs: list[dict], workers: int = 24) -> list[dict]:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    p = TRACE_DIR / f"{model.replace('/', '__')}.jsonl"
    done: dict[str, dict] = {}
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("ok"):
                done[r["doc_id"]] = r
    todo = [d for d in docs if d["doc_id"] not in done]
    if todo:
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(call_one, api_key, model, mode, d) for d in todo]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                if r.get("ok"):
                    done[r["doc_id"]] = r
        # Preserve all ok rows (both old and new doc_ids)
        all_rows = list(done.values())
        p.write_text("\n".join(json.dumps(r) for r in all_rows) + "\n", encoding="utf-8")
        dt = time.time() - t0
    else:
        dt = 0.0
    rows = [done[d["doc_id"]] for d in docs if d["doc_id"] in done]
    tot_c = sum(r["n_correct"] for r in rows)
    tot_b = len(rows) * 10
    pos_r = sum(1 for r in rows if r.get("r_tok", 0) > 0)
    acc = 100.0 * tot_c / max(1, tot_b)
    print(f"  {name:15s} ({model:18s}): {len(rows):3d}/{len(docs)} ok | acc = {acc:5.2f}% ({tot_c:4d}/{tot_b}) | r_tok>0: {pos_r} | {dt:4.1f}s", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="Optional subset of model API IDs to run")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY in environment.")

    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    docs = bench["docs"]
    print(f"Loaded {len(docs)} docs ({len(docs)*10} strict zero-copy hard blanks) from {BENCH_PATH}", flush=True)

    ladder = OPENAI_LADDER
    if args.models:
        wanted = set(args.models)
        ladder = [x for x in ladder if x[0] in wanted]

    results = []
    for mid, name, mode, loss in ladder:
        rows = run_model(api_key, mid, name, mode, docs, workers=args.workers)
        if len(rows) >= 0.9 * len(docs):
            acc = sum(r["n_correct"] for r in rows) / (len(rows) * 10.0)
            results.append((name, mid, acc, loss, rows))

    # LOO evaluation on log(loss) = a + b * ln(1 - acc)
    pub = [(nm, acc, loss) for nm, _, acc, loss, _ in results if loss is not None]
    if len(pub) >= 5:
        xs = np.array([math.log(max(1e-4, 1.0 - a)) for _, a, _ in pub])
        ys = np.array([math.log(l) for _, _, l in pub])
        errs = []
        print("\n=== ANPI-Code-Hard (3,000 strict zero-copy blanks) — OpenAI LOO vs. Official Dec 5 Losses ===")
        for i in range(len(pub)):
            mask = np.arange(len(pub)) != i
            b, a = np.polyfit(xs[mask], ys[mask], 1)
            pred = math.exp(a + b * xs[i])
            err_pct = 100.0 * abs(pred - pub[i][2]) / pub[i][2]
            errs.append(err_pct)
            print(f"  {pub[i][0]:15s} | acc={pub[i][1]*100:5.2f}% | actual={pub[i][2]:.3f} | LOO pred={pred:.3f} | err={err_pct:4.2f}%")
        r = float(np.corrcoef(xs, ys)[0, 1])
        print(f"\nLOO MAE = {np.mean(errs):.2f}% | Median = {np.median(errs):.2f}% | Max = {np.max(errs):.2f}% | Pearson r = {r:.4f} (n={len(pub)})")


if __name__ == "__main__":
    main()
