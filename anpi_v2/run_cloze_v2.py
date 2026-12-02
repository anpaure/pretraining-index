"""Resumable, high-concurrency strict zero-CoT runner for ANPI v2 Hard-Blank Cloze (N=500 docs, 5,000 blanks).

Supports both:
  - `--provider openrouter` (closed frontier + OpenAI 10 published base anchors + Kimi K3 / Qwen4 Max / Gemma 4)
  - `--provider tinker`     (12 open-weight models with exact 1,000-doc white-box BPB ground truth)

Saves per-doc JSONL traces under `runs/anpi_v2_cloze_traces/<slug>.jsonl` with full
`r_tok`, `cost`, `acc_ci`, `acc_cs`, and raw blank predictions. Per-document accuracies describe all ten presented blanks. Model summaries apply the official scoring mask. Zero API keys on disk.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from typing import Any


warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2.cloze_scoring import mean_accuracy
from anpi_v2.models import OPENROUTER_SPECS, TINKER_SPECS, slug_for
from anpi_v2.trace_store import load_existing_ok, merge_results

from real_bpb.tinker_bpb import TINKER_PRESETS
from real_bpb.tinker_blackbox_anpi import _stop_tokens_for

BENCH_PATH = ROOT / "runs" / "anpi_v2_cloze_500.json"
TRACE_DIR = ROOT / "runs" / "anpi_v2_cloze_traces"

CLOZE_SYS = (
    "Do NOT think, reason, or use any internal scratchpad. "
    "Fill in each numbered blank (___1___ through ___10___) with the single exact missing word from this real unseen document. "
    "Output ONLY 10 plain lines in the format `1: word` through `10: word` (one single word per blank, no markdown, no quotes, no explanations)."
)

# Resilient line parser: handles `1: word`, `**1:** word`, `1. `word``, `___1___: word`, etc.
LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*{1,2})?(?:_{0,3})(\d{1,2})(?:_{0,3})(?:\*{1,2})?\s*[:.)\-=→]+\s*(?:\*{1,2}|`|\"|')*([A-Za-z_][A-Za-z0-9_]*)"
)



def visible_reasoning(raw: str, message: dict) -> bool:
    # Some completion templates echo an empty closing tag before the first answer.
    body = raw.lstrip().lower().removeprefix("</think>")
    return bool((message.get("reasoning") or "").strip()) or any(
        marker in body for marker in ("<think", "</think>", "content_thinking")
    )


def parse_cloze_output(raw: str, n_blanks: int = 10) -> dict[int, str]:
    s = raw.strip()
    if s.startswith("</think>"):
        s = s[len("</think>") :].strip()
    preds: dict[int, str] = {}
    for ln in s.splitlines():
        m = LINE_RE.match(ln)
        if m:
            k = int(m.group(1))
            if 1 <= k <= n_blanks and k not in preds:
                preds[k] = m.group(2)
    # Fill missing positions even when the first pass already met the scoring threshold.
    # Some endpoints put several numbered answers on one line.
    if len(preds) < n_blanks:
        for m in re.finditer(r"(?:^|[\s,;])(?:_{0,3})(\d{1,2})(?:_{0,3})\s*[:.)\-=]+\s*(?:`|\"|')*([A-Za-z_][A-Za-z0-9_]*)", s):
            k = int(m.group(1))
            if 1 <= k <= n_blanks and k not in preds:
                preds[k] = m.group(2)
    # Fallback 2: strict whole-line `1 word` (no colon/dot, e.g. small models omitting punctuation)
    if len(preds) < n_blanks:
        for ln in s.splitlines():
            m = re.match(r"^\s*(\d{1,2})\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", ln)
            if m:
                k = int(m.group(1))
                if 1 <= k <= n_blanks and k not in preds:
                    preds[k] = m.group(2)
    return preds


def make_user_prompt(cd: dict) -> str:
    return (
        f"Document ({cd['domain']}):\n{cd['masked_text']}\n\n"
        "Fill in blanks 1 through 10 (`1: word` ... `10: word`):"
    )


def score_preds(preds: dict[int, str], answers: list[str]) -> tuple[float, float, int]:
    n = len(answers)
    ci = sum(1 for i, a in enumerate(answers, 1) if preds.get(i, "").lower() == a.lower()) / n
    cs = sum(1 for i, a in enumerate(answers, 1) if preds.get(i, "") == a) / n
    return round(ci, 4), round(cs, 4), len(preds)


# ---- OpenRouter Runner ----

def _call_openrouter_one(key: str, mid: str, rcfg: dict | None, max_tok: int, cd: dict) -> dict:
    body: dict[str, Any] = {
        "model": mid,
        "messages": [
            {"role": "system", "content": CLOZE_SYS},
            {"role": "user", "content": make_user_prompt(cd)},
        ],
        "temperature": 0.0,
        "max_tokens": max_tok,
    }
    if rcfg is not None:
        body["reasoning"] = rcfg
    data = json.dumps(body).encode("utf-8")
    last_err = None
    for att in range(5):
        try:
            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=data,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=75) as resp:
                j = json.loads(resp.read().decode("utf-8"))
            ch = (j.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            raw = (msg.get("content") or "").strip()
            usage = j.get("usage") or {}
            det = usage.get("completion_tokens_details") or {}
            r_tok = int(det.get("reasoning_tokens") or 0)
            cost = float(usage.get("cost") or 0.0)
            preds = parse_cloze_output(raw, len(cd["answers"]))
            cot_leak = visible_reasoning(raw, msg)
            ok = len(preds) >= 8 and r_tok == 0 and not cot_leak
            ci, cs, n_parsed = score_preds(preds, cd["answers"])
            return {
                "doc_id": cd["doc_id"],
                "domain": cd["domain"],
                "url": cd.get("url"),
                "ok": ok,
                "n_parsed": n_parsed,
                "acc_ci": ci,
                "acc_cs": cs,
                "r_tok": r_tok, "raw_r_tok": det.get("reasoning_tokens"), "cot_leak": cot_leak,
                "cost": round(cost, 6),
                "preds": [preds.get(i, "") for i in range(1, len(cd["answers"]) + 1)],
                "raw_head": raw[:120] if not ok else "",
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(min(25.0, 1.5 * (2 ** att)))
    return {
        "doc_id": cd["doc_id"], "domain": cd["domain"], "url": cd.get("url"),
        "ok": False, "n_parsed": 0, "acc_ci": 0.0, "acc_cs": 0.0, "r_tok": 0, "cost": 0.0, "err": last_err,
    }


def run_openrouter_model(spec: tuple[str, str, dict | None, int, int], docs: list[dict], key: str) -> dict:
    mid, name, rcfg, max_tok, workers = spec
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRACE_DIR / f"{slug_for(mid)}.jsonl"
    existing = load_existing_ok(out_path)
    todo = [d for d in docs if d["doc_id"] not in existing]
    t0 = time.time()
    new_recs: list[dict] = []
    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            new_recs = list(ex.map(lambda cd: _call_openrouter_one(key, mid, rcfg, max_tok, cd), todo))
    ordered = merge_results(out_path, docs, new_recs)

    ok = [r for r in ordered if r.get("ok")]
    n_pos = sum(1 for r in ordered if int(r.get("r_tok") or 0) > 0)
    cost = sum(float(r.get("cost") or 0.0) for r in ordered)
    ci = mean_accuracy(ok)
    print(
        f"[OR] {name:20s} | acc={ci*100:5.2f}% | clean={len(ok):3d}/{len(docs)} | r_tok>0={n_pos} | ${cost:.2f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    return {"model_id": mid, "name": name, "n_ok": len(ok), "n_pos_rtok": n_pos, "acc_ci": round(ci, 5), "cost": round(cost, 3)}


# ---- Tinker Runner ----

def _render_tinker_chat(tok: Any, tid: str, usr_p: str) -> str:
    msgs = [{"role": "system", "content": CLOZE_SYS}, {"role": "user", "content": usr_p}]
    mid_l = tid.lower()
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


async def run_tinker_model(spec: tuple[str, str, str], docs: list[dict], concurrency: int = 96) -> dict:
    preset, name, canonical_mid = spec
    tid = TINKER_PRESETS[preset]
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRACE_DIR / f"{slug_for(canonical_mid)}.jsonl"
    existing = load_existing_ok(out_path)
    todo = [d for d in docs if d["doc_id"] not in existing]
    t0 = time.time()

    new_recs: list[dict] = []
    if todo:
        import tinker
        from tinker import types
        from transformers import AutoTokenizer

        svc = tinker.ServiceClient()
        cli = await svc.create_sampling_client(base_model=tid)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            tok = AutoTokenizer.from_pretrained(tid.split(":")[0], trust_remote_code=True)
        stops = [s for s in _stop_tokens_for(tok, tid) if s != "\n"]
        sp = types.SamplingParams(max_tokens=140, temperature=0.0, stop=stops)
        sem = asyncio.Semaphore(concurrency)

        async def _one(cd: dict) -> dict:
            ps = _render_tinker_chat(tok, tid, make_user_prompt(cd))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                ids = [int(x) for x in tok.encode(ps, add_special_tokens=False)]
            for att in range(4):
                async with sem:
                    try:
                        resp = await cli.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=sp)
                        break
                    except Exception:
                        if att < 3:
                            await asyncio.sleep(1.5 * (2 ** att))
            else:
                return {"doc_id": cd["doc_id"], "domain": cd["domain"], "url": cd.get("url"), "ok": False, "n_parsed": 0, "acc_ci": 0.0, "acc_cs": 0.0, "r_tok": 0}
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                raw = tok.decode(list(resp.sequences[0].tokens), skip_special_tokens=True).strip()
            for st in stops:
                if st and st in raw:
                    raw = raw.split(st, 1)[0].strip()
            cot_leak = visible_reasoning(raw, {})
            preds = {} if cot_leak else parse_cloze_output(raw, len(cd["answers"]))
            ok = (not cot_leak) and len(preds) >= 8
            ci, cs, n_parsed = score_preds(preds, cd["answers"])
            return {
                "doc_id": cd["doc_id"], "domain": cd["domain"], "url": cd.get("url"),
                "ok": ok, "n_parsed": n_parsed, "acc_ci": ci, "acc_cs": cs, "r_tok": 0, "cot_leak": cot_leak,
                "preds": [preds.get(i, "") for i in range(1, len(cd["answers"]) + 1)],
                "raw_head": raw[:120] if not ok else "",
            }

        new_recs = await asyncio.gather(*(_one(d) for d in todo))

    ordered = merge_results(out_path, docs, new_recs)

    ok = [r for r in ordered if r.get("ok")]
    ci = mean_accuracy(ok)
    print(f"[TK] {name:26s} | acc={ci*100:5.2f}% | clean={len(ok):3d}/{len(docs)} | {time.time()-t0:.1f}s", flush=True)
    return {"model_id": canonical_mid, "name": name, "n_ok": len(ok), "acc_ci": round(ci, 5)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openrouter", "tinker"], required=True)
    ap.add_argument("--only", action="append", default=[], help="Optional substring filter on model_id/preset")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--parallel-models", type=int, default=6)
    args = ap.parse_args()

    docs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"]
    if args.limit > 0:
        docs = docs[: args.limit]

    if args.provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            raise SystemExit("Set OPENROUTER_API_KEY in shell env.")
        specs = OPENROUTER_SPECS
        if args.only:
            specs = [s for s in specs if any(q.lower() in s[0].lower() or q.lower() in s[1].lower() for q in args.only)]
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel_models) as ex:
            res = list(ex.map(lambda sp: run_openrouter_model(sp, docs, key), specs))
        print(f"OPENROUTER DONE ({len(res)} models, total ${sum(r['cost'] for r in res):.2f}, {time.time()-t0:.1f}s)")
    else:
        if not os.environ.get("TINKER_API_KEY", "").strip():
            raise SystemExit("Set TINKER_API_KEY in shell env.")
        specs_t = TINKER_SPECS
        if args.only:
            specs_t = [s for s in specs_t if any(q.lower() in s[0].lower() or q.lower() in s[1].lower() for q in args.only)]
        t0 = time.time()
        async def _run_all():
            return await asyncio.gather(*(run_tinker_model(sp, docs, concurrency=96) for sp in specs_t))
        res = asyncio.run(_run_all())
        print(f"TINKER DONE ({len(res)} models, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
