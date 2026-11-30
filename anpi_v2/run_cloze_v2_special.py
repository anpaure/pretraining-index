"""Strict zero-CoT runner for ANPI v2 Hard-Blank Cloze on special always-think models.

Uses verified strict 0-CoT protocols on OpenRouter:
  - google/gemini-3.1-pro-preview : response_format json_schema + reasoning effort=minimal (r_tok=0)
  - google/gemini-2.5-pro         : assistant prefill "1: " + reasoning effort=minimal (r_tok=0)
  - qwen/qwen3.8-2.4t-a95b        : /api/v1/completions Fireworks ChatML <think>\\n</think>\\n bypass (r_tok=0)
  - optional additional special models added as verified
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2.run_cloze_v2 import (
    BENCH_PATH,
    CLOZE_SYS,
    TRACE_DIR,
    load_existing_ok,
    make_user_prompt,
    parse_cloze_output,
    score_preds,
    slug_for,
)

SCHEMA_10 = {
    "type": "json_schema",
    "json_schema": {
        "name": "cloze_10",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {f"b{i}": {"type": "string"} for i in range(1, 11)},
            "required": [f"b{i}" for i in range(1, 11)],
            "additionalProperties": False,
        },
    },
}

SPECIAL_SPECS: list[tuple[str, str, str, int]] = [
    ("google/gemini-3.1-pro-preview", "Gemini 3.1 Pro",    "json_schema_minimal", 16),
    ("google/gemini-2.5-pro",         "Gemini 2.5 Pro",    "prefill_1_minimal",   16),
    ("qwen/qwen3.8-2.4t-a95b",        "Qwen3.8 2.4T-A95B", "chatml_completions",  18),
]


def _call_special_one(key: str, mid: str, mode: str, cd: dict) -> dict:
    usr = make_user_prompt(cd)
    last_err = None
    for att in range(6):
        temp = 0.0 if att < 2 else 0.05
        try:
            if mode == "json_schema_minimal":
                url = "https://openrouter.ai/api/v1/chat/completions"
                body: dict[str, Any] = {
                    "model": mid,
                    "messages": [
                        {"role": "system", "content": CLOZE_SYS},
                        {"role": "user", "content": usr},
                    ],
                    "temperature": temp,
                    "max_tokens": 256,
                    "reasoning": {"effort": "minimal"},
                    "response_format": SCHEMA_10,
                }
            elif mode == "prefill_1_minimal":
                url = "https://openrouter.ai/api/v1/chat/completions"
                body = {
                    "model": mid,
                    "messages": [
                        {"role": "system", "content": CLOZE_SYS},
                        {"role": "user", "content": usr},
                        {"role": "assistant", "content": "1: "},
                    ],
                    "temperature": temp,
                    "max_tokens": 256,
                    "reasoning": {"effort": "minimal"},
                }
            elif mode == "chatml_completions":
                url = "https://openrouter.ai/api/v1/completions"
                prompt = (
                    f"<|im_start|>system\n{CLOZE_SYS}<|im_end|>\n"
                    f"<|im_start|>user\n{usr}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\n</think>\n"
                )
                body = {
                    "model": mid,
                    "prompt": prompt,
                    "temperature": temp,
                    "max_tokens": 160,
                    "stop": ["<|im_end|>", "<|endoftext|>"],
                }
            else:
                raise ValueError(f"Unknown mode: {mode}")

            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=75) as resp:
                j = json.loads(resp.read().decode("utf-8"))
            ch = (j.get("choices") or [{}])[0]
            u = j.get("usage") or {}
            cost = float(u.get("cost") or 0.0)

            if mode == "chatml_completions":
                raw = (ch.get("text") or "").strip()
                rtok = 0
                cot_leak = "<think" in raw.lower()
                preds = {} if cot_leak else parse_cloze_output(raw, 10)
            else:
                msg = ch.get("message") or {}
                raw_part = (msg.get("content") or "").strip()
                rtok = int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
                if mode == "json_schema_minimal":
                    raw = raw_part
                    try:
                        obj = json.loads(raw)
                        preds = {
                            i: str(obj.get(f"b{i}", "")).strip().split()[0]
                            for i in range(1, 11)
                            if str(obj.get(f"b{i}", "")).strip()
                        }
                    except Exception:
                        preds = parse_cloze_output(raw, 10)
                else:
                    raw = ("1: " + raw_part) if not raw_part.startswith("1:") else raw_part
                    preds = parse_cloze_output(raw, 10)
                cot_leak = False

            ok = (not cot_leak) and rtok == 0 and len(preds) >= 8
            if ok:
                ci, cs, np_ = score_preds(preds, cd["answers"])
                return {
                    "doc_id": cd["doc_id"], "domain": cd["domain"], "url": cd.get("url"),
                    "ok": True, "n_parsed": np_, "acc_ci": ci, "acc_cs": cs,
                    "r_tok": rtok, "cost": round(cost, 6), "zero_cot_mode": mode,
                    "preds": [preds.get(i, "") for i in range(1, 11)], "raw_head": "",
                }
            # Retry if stochastic r_tok > 0 or parse miss
            last_err = f"r_tok={rtok}, parsed={len(preds)}, head={raw[:60]!r}"
            time.sleep(0.8 * (att + 1))
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(min(20.0, 1.5 * (2 ** att)))

    return {
        "doc_id": cd["doc_id"], "domain": cd["domain"], "url": cd.get("url"),
        "ok": False, "n_parsed": 0, "acc_ci": 0.0, "acc_cs": 0.0,
        "r_tok": 0, "cost": 0.0, "zero_cot_mode": mode, "err": last_err,
    }


def run_special_model(spec: tuple[str, str, str, int], docs: list[dict], key: str) -> dict:
    mid, name, mode, workers = spec
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRACE_DIR / f"{slug_for(mid)}.jsonl"
    existing = load_existing_ok(out_path)
    todo = [d for d in docs if d["doc_id"] not in existing]
    t0 = time.time()
    new_recs: list[dict] = []
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            new_recs = list(ex.map(lambda cd: _call_special_one(key, mid, mode, cd), todo))
    by_id = dict(existing)
    for r in new_recs:
        if r.get("ok") or r["doc_id"] not in by_id:
            by_id[r["doc_id"]] = r
    ordered = [by_id[d["doc_id"]] for d in docs if d["doc_id"] in by_id]
    with out_path.open("w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = [r for r in ordered if r.get("ok")]
    cost = sum(float(r.get("cost") or 0.0) for r in ordered)
    ci = float(np.mean([r["acc_ci"] for r in ok])) if ok else 0.0
    print(f"[SP] {name:20s} ({mode:20s}) | acc={ci*100:5.2f}% | clean={len(ok):3d}/{len(docs)} | ${cost:.2f} | {time.time()-t0:.1f}s", flush=True)
    return {"model_id": mid, "name": name, "n_ok": len(ok), "acc_ci": round(ci, 5), "cost": round(cost, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", default=[])
    args = ap.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY in shell env.")
    docs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"]
    specs = SPECIAL_SPECS
    if args.only:
        specs = [s for s in specs if any(q.lower() in s[0].lower() or q.lower() in s[1].lower() for q in args.only)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(lambda sp: run_special_model(sp, docs, key), specs))
    print(f"SPECIAL DONE ({len(res)} models, total ${sum(r['cost'] for r in res):.2f})")


if __name__ == "__main__":
    main()
