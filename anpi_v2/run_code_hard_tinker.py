"""White-box Code BPB + Strict 0-CoT Black-Box ANPI-Code-Hard evaluator on Tinker hosted weights.

Evaluates 11 diverse open-weight models across 6 labs on the exact same 100 strictly `+`-patch
Nov/Dec-2026 code docs (`runs/anpi_code_hard_patch.json`, 1,000 strict zero-copy hard blanks):
  1. Exact teacher-forced white-box Code BPB (nats / (ln2 * utf8_bytes)) on the unmasked docs.
  2. Strict 0-CoT black-box Cloze accuracy on the 1,000 masked blanks.
  3. Zero-corpus-mismatch LOO error predicting exact white-box Code BPB from black-box Cloze!
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2.run_code_hard_openai import SYS_P, parse_10
from real_bpb.tinker_bpb import TINKER_PRESETS

BENCH_PATH = ROOT / "runs" / "anpi_code_hard_patch.json"
OUT_DIR = ROOT / "runs" / "anpi_code_hard_tinker"

LN2 = math.log(2.0)

MODELS: list[tuple[str, str]] = [
    ("gpt-oss-20b",         "gpt-oss-20b"),
    ("gpt-oss-120b",        "gpt-oss-120b"),
    ("qwen3.6-35b",         "Qwen3.6-35B"),
    ("qwen3.8-27b",         "Qwen3.8-27B"),
    ("nemotron-3-super",    "Nemotron 3 Super"),
    ("glm-5.3-flash",       "GLM-5.3 Flash"),
    ("deepseek-v4.1-flash", "DeepSeek V4.1 Flash"),
    ("glm-5.3",             "GLM-5.3"),
    ("kimi-k3.1-pro",       "Kimi K3.1 Pro"),
]


def unmask_doc(doc: dict) -> str:
    txt = doc["masked_text"]
    for i, ans in enumerate(doc["answers"], 1):
        txt = txt.replace(f"___{i}___", ans, 1)
    return txt


def render_zero_cot_cloze(tok: Any, mid: str, user_prompt: str) -> str:
    msgs = [
        {"role": "system", "content": SYS_P},
        {"role": "user", "content": user_prompt},
    ]
    mid_l = mid.lower()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        if "kimi" in mid_l:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking=False)
        elif "glm-5.3" in mid_l:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
            if s.endswith("<think>"):
                s = s + "</think>\n"
        elif "inkling" in mid_l:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="none")
            if not s.endswith("<|message_model|>"):
                s = s + "<|message_model|>"
            s = s + "<|content_text|>"
        elif "gpt-oss" in mid_l:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            s = s + "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
        else:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return s


def stop_seqs_for(mid: str) -> list[str]:
    mid_l = mid.lower()
    if "inkling" in mid_l:
        return ["<|end_message|>", "<|content_model_end_sampling|>"]
    if "kimi-k3" in mid_l:
        return ["<|close|>", "<|end_of_msg|>"]
    if "gpt-oss" in mid_l:
        return ["<|return|>", "<|end|>"]
    if "glm" in mid_l:
        return ["<|user|>", "<|endoftext|>"]
    if "deepseek" in mid_l:
        return ["<｜end▁of▁sentence｜>"]
    return ["<|im_end|>"]


async def eval_one_model(service: Any, preset: str, label: str, docs: list[dict], unmasked: list[str]) -> dict | None:
    import tinker
    from tinker import types

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = OUT_DIR / f"{preset}.json"
    if cache_p.exists():
        res = json.loads(cache_p.read_text(encoding="utf-8"))
        print(f"  [cached] {label:20s} | BPB = {res['bpb']:.4f} | Cloze = {res['acc']*100:5.2f}% ({res['n_ok']}/{len(docs)} ok)", flush=True)
        return res

    t0 = time.time()
    mid = TINKER_PRESETS[preset]
    try:
        client = await service.create_sampling_client(base_model=mid)
        tok = client.get_tokenizer()
    except Exception as e:
        print(f"  [skip] {label:20s}: connect error {e}", flush=True)
        return None

    sem = asyncio.Semaphore(16)

    # 1. Exact White-Box Code BPB on the 100 unmasked +patch docs
    async def score_bpb(txt: str) -> tuple[float, int] | None:
        ids = tok.encode(txt, add_special_tokens=True)
        if len(ids) < 8:
            return None
        for att in range(3):
            async with sem:
                try:
                    lps = list(await asyncio.wait_for(client.compute_logprobs(types.ModelInput.from_ints(ids)), timeout=45))
                    nll = -sum(float(x) for x in lps[1:] if x is not None)
                    scored_txt = tok.decode(ids[1:], skip_special_tokens=True)
                    nbytes = max(1, len(scored_txt.encode("utf-8")))
                    return nll, nbytes
                except Exception:
                    await asyncio.sleep(1.0 * (2 ** att))
        return None

    # 2. Strict 0-CoT Black-Box Cloze on the 100 masked docs
    stops = stop_seqs_for(mid)
    sp = types.SamplingParams(max_tokens=160, temperature=0.0, stop=stops)

    async def score_cloze(doc: dict) -> dict:
        prompt = render_zero_cot_cloze(tok, mid, doc["masked_text"])
        ids = tok.encode(prompt, add_special_tokens=False)
        for att in range(3):
            async with sem:
                try:
                    out = await asyncio.wait_for(
                        client.sample_async(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=sp),
                        timeout=45,
                    )
                    seq = out.sequences[0]
                    raw = tok.decode(seq.tokens, skip_special_tokens=True).strip()
                    preds = parse_10(raw)
                    if preds is not None:
                        hits = sum(p.lower() == g.lower() for p, g in zip(preds, doc["answers"]))
                        return {"doc_id": doc["doc_id"], "ok": True, "n_correct": hits, "preds": preds}
                except Exception:
                    await asyncio.sleep(1.0 * (2 ** att))
        return {"doc_id": doc["doc_id"], "ok": False}

    bpb_rows, cloze_rows = await asyncio.gather(
        asyncio.gather(*(score_bpb(t) for t in unmasked)),
        asyncio.gather(*(score_cloze(d) for d in docs)),
    )

    valid_bpb = [x for x in bpb_rows if x is not None]
    tot_nll = sum(x[0] for x in valid_bpb)
    tot_bytes = sum(x[1] for x in valid_bpb)
    bpb = tot_nll / (LN2 * max(1, tot_bytes))

    ok_cloze = [r for r in cloze_rows if r.get("ok")]
    acc = sum(r["n_correct"] for r in ok_cloze) / max(1, len(ok_cloze) * 10.0)

    res = {
        "preset": preset,
        "label": label,
        "tinker_id": mid,
        "n_bpb_docs": len(valid_bpb),
        "bpb": round(bpb, 5),
        "n_ok": len(ok_cloze),
        "acc": round(acc, 5),
        "n_correct": sum(r["n_correct"] for r in ok_cloze),
        "elapsed_s": round(time.time() - t0, 1),
    }
    cache_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  {label:20s} | BPB = {bpb:.4f} ({len(valid_bpb)}/100) | Cloze = {acc*100:5.2f}% ({len(ok_cloze)}/100 ok) | {res['elapsed_s']}s", flush=True)
    return res


async def main() -> None:
    import tinker

    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("Set TINKER_API_KEY in env.")
    docs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"]
    unmasked = [unmask_doc(d) for d in docs]
    print(f"Loaded {len(docs)} strictly +patch docs ({len(docs)*10} zero-copy hard blanks).", flush=True)

    service = tinker.ServiceClient()
    results = []
    for preset, label in MODELS:
        r = await eval_one_model(service, preset, label, docs, unmasked)
        if r is not None and r["n_ok"] >= 80:
            results.append(r)

    if len(results) >= 5:
        xs = np.array([math.log(max(1e-4, 1.0 - r["acc"])) for r in results])
        ys = np.array([math.log(r["bpb"]) for r in results])
        errs = []
        print("\n=== ZERO-CORPUS-MISMATCH VALIDATION: Black-Box ANPI-Code-Hard -> Exact White-Box Code BPB ===")
        for i, r in enumerate(results):
            m = np.arange(len(results)) != i
            b, a = np.polyfit(xs[m], ys[m], 1)
            pred = math.exp(a + b * xs[i])
            err = 100.0 * abs(pred - r["bpb"]) / r["bpb"]
            errs.append(err)
            print(f"  {r['label']:20s} | Cloze={r['acc']*100:5.2f}% | True BPB={r['bpb']:.4f} | LOO pred={pred:.4f} | err={err:4.2f}%")
        rx = np.argsort(np.argsort(xs)); ry = np.argsort(np.argsort(ys))
        print(f"\nLOO MAE = {np.mean(errs):.2f}% | Median = {np.median(errs):.2f}% | Max = {np.max(errs):.2f}% | Pearson r = {np.corrcoef(xs, ys)[0,1]:.4f} | Spearman = {np.corrcoef(rx, ry)[0,1]:.4f} (n={len(results)})")


if __name__ == "__main__":
    asyncio.run(main())
