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

OPENROUTER_SPECS: list[tuple[str, str, dict | None, int, int]] = [
    # --- 10 OpenAI Published Base Anchors + 4 Top GPT-6.x ---
    ("openai/gpt-6.2-astra",          "GPT-6.2 Astra",     {"effort": "minimal"}, 256, 20),
    ("openai/gpt-6-astra",            "GPT-6 Astra",       {"effort": "minimal"}, 256, 20),
    ("openai/gpt-6.1-sol",            "GPT-6.1 Sol",       {"effort": "minimal"}, 256, 20),
    ("openai/gpt-6.2-sol",            "GPT-6.2 Sol",       {"effort": "minimal"}, 256, 20),
    ("openai/gpt-6-sol",              "GPT-6 Sol",         {"effort": "none"},    160, 20),
    ("openai/gpt-6.1-terra",          "GPT-6.1 Terra",     {"effort": "none"},    160, 20),
    ("openai/gpt-5.6-sol",            "GPT-5.6 Sol",       {"effort": "none"},    160, 20),
    ("openai/gpt-5.5",                "GPT-5.5",           {"effort": "none"},    160, 20),
    ("openai/gpt-5.4",                "GPT-5.4",           {"effort": "none"},    160, 20),
    ("openai/gpt-5.2",                "GPT-5.2",           {"effort": "none"},    160, 20),
    ("openai/gpt-5.1",                "GPT-5.1",           {"effort": "none"},    160, 20),
    ("openai/gpt-5",                  "GPT-5",             {"effort": "minimal"}, 256, 20),
    ("openai/gpt-4.1",                "GPT-4.1",           None,                  160, 22),
    ("openai/gpt-4.1-mini",           "GPT-4.1 Mini",      None,                  160, 22),
    ("openai/gpt-4.1-nano",           "GPT-4.1 Nano",      None,                  160, 22),
    ("openai/gpt-4o",                 "GPT-4o",            None,                  160, 22),
    # --- 15 Normal Top Anthropic ---
    ("anthropic/claude-fable-5.2",    "Claude Fable 5.2",  {"effort": "minimal"}, 160, 14),
    ("anthropic/claude-fable-5.1",    "Claude Fable 5.1",  {"effort": "minimal"}, 160, 14),
    ("anthropic/claude-fable-5",      "Claude Fable 5",    {"effort": "minimal"}, 160, 14),
    ("anthropic/claude-opus-5.5",     "Claude Opus 5.5",   {"effort": "minimal"}, 160, 14),
    ("anthropic/claude-opus-5",       "Claude Opus 5",     {"enabled": False},    160, 14),
    ("anthropic/claude-opus-4.8",     "Claude Opus 4.8",   {"enabled": False},    160, 14),
    ("anthropic/claude-opus-4.7",     "Claude Opus 4.7",   {"enabled": False},    160, 14),
    ("anthropic/claude-opus-4.6",     "Claude Opus 4.6",   {"enabled": False},    160, 14),
    ("anthropic/claude-opus-4.5",     "Claude Opus 4.5",   {"enabled": False},    160, 14),
    ("anthropic/claude-opus-4.1",     "Claude Opus 4.1",   {"enabled": False},    160, 14),
    ("anthropic/claude-sonnet-5.5",   "Claude Sonnet 5.5", {"effort": "minimal"}, 160, 16),
    ("anthropic/claude-sonnet-5",     "Claude Sonnet 5",   {"enabled": False},    160, 16),
    ("anthropic/claude-sonnet-4.6",   "Claude Sonnet 4.6", {"enabled": False},    160, 16),
    ("anthropic/claude-sonnet-4.5",   "Claude Sonnet 4.5", {"enabled": False},    160, 16),
    ("anthropic/claude-haiku-5.5",    "Claude Haiku 5.5",  {"enabled": False},    160, 18),
    # --- 9 Normal Top Google (strict 0-CoT; always-think 3.1/2.5 Pro excluded) ---
    ("google/gemini-4-carbon",        "Gemini 4 Carbon",   {"effort": "minimal"}, 512, 18),
    ("google/gemini-4-argon",         "Gemini 4 Argon",    {"effort": "minimal"}, 512, 18),
    ("google/gemini-4-neon",          "Gemini 4 Neon",     {"effort": "minimal"}, 512, 18),
    ("google/gemini-4-hydrogen",      "Gemini 4 Hydrogen", {"effort": "minimal"}, 256, 18),
    ("google/gemini-3.8-flash",       "Gemini 3.8 Flash",  {"effort": "minimal"}, 256, 20),
    ("google/gemini-3.7-flash",       "Gemini 3.7 Flash",  {"effort": "minimal"}, 256, 20),
    ("google/gemini-3.6-flash",       "Gemini 3.6 Flash",  {"effort": "minimal"}, 256, 20),
    ("google/gemini-3.5-flash",       "Gemini 3.5 Flash",  {"effort": "minimal"}, 256, 20),
    ("google/gemini-3-flash-preview", "Gemini 3 Flash",    {"enabled": False},    160, 20),
    # --- 4 Normal Top Other Labs (Moonshot, Qwen, Tencent, Gemma) + 6 Verified Clean Runners ---
    ("moonshotai/kimi-k3",            "Kimi K3",           {"enabled": False},    160, 18),
    ("qwen/qwen4-max",                "Qwen4 Max",         {"enabled": False},    160, 18),
    ("tencent/hy4",                   "Tencent Hy4",       {"enabled": False},    160, 18),
    ("google/gemma-4-31b-it",         "Gemma 4 31B",       {"enabled": False},    160, 20),
    ("x-ai/grok-4.20",                "Grok 4.20",         {"enabled": False},    160, 18),
    ("xiaomi/mimo-v2.6-pro",          "MiMo-V2.6-Pro",     {"enabled": False},    160, 18),
    ("openai/gpt-5.6-terra",          "GPT-5.6 Terra",     {"effort": "none"},    160, 20),
    ("openai/gpt-5.3-codex",          "GPT-5.3 Codex",     {"effort": "none"},    160, 20),
    ("openai/gpt-6-luna",             "GPT-6 Luna",        {"effort": "none"},    160, 22),
    ("openai/gpt-5.6-luna",           "GPT-5.6 Luna",      {"effort": "none"},    160, 22),
    ("openai/gpt-5.4-mini",           "GPT-5.4 Mini",      {"effort": "none"},    160, 22),
    ("openai/gpt-4o-mini",            "GPT-4o-mini",       None,                  160, 22),
    ("openai/gpt-5.4-nano",           "GPT-5.4 Nano",      {"effort": "none"},    160, 22),
    ("z-ai/glm-5.1",                  "GLM-5.1",           {"enabled": False},    160, 18),
    ("qwen/qwen3.7-max",              "Qwen3.7 Max",       {"enabled": False},    160, 18),
    # --- 6 Remaining Elie Uncheatable Eval White-Box Open Anchors ---
    ("deepseek/deepseek-v4-pro",      "DeepSeek V4 Pro Base",       {"enabled": False}, 160, 18),
    ("deepseek/deepseek-v4-flash",    "DeepSeek V4 Flash Base",     {"enabled": False}, 160, 18),
    ("nvidia/nemotron-3.5-super-vl",  "Nemotron 3.5 Super VL Base", {"enabled": False}, 160, 18),
    ("ricursiveai/ripple-65b-preview","Ripple 65B Base",            {"enabled": False}, 160, 18),
    ("google/gemma-4-26b-a4b-it",     "Gemma 4 26B-A4B",            {"enabled": False}, 160, 20),
    ("nvidia/nemotron-3-nano-30b-a3b","Nemotron 3 Nano Base",       {"enabled": False}, 160, 20),
    # --- 19 Remaining Clean Zero-CoT Models from v1 ---
    ("z-ai/glm-5",                    "GLM-5",                      {"enabled": False}, 160, 18),
    ("z-ai/glm-5-turbo",              "GLM-5 Turbo",                {"enabled": False}, 160, 18),
    ("z-ai/glm-5.2",                  "GLM-5.2",                    {"enabled": False}, 160, 18),
    ("z-ai/glm-4.7",                  "GLM-4.7",                    {"enabled": False}, 160, 18),
    ("google/gemini-3.1-flash-lite",  "Gemini 3.1 Flash-Lite",      {"enabled": False}, 160, 20),
    ("google/gemini-3.5-flash-lite",  "Gemini 3.5 Flash-Lite",      {"effort": "minimal"}, 256, 20),
    ("x-ai/grok-4.3",                 "Grok 4.3",                   {"enabled": False}, 160, 18),
    ("anthropic/claude-haiku-4.5",    "Claude Haiku 4.5",           {"enabled": False}, 160, 20),
    ("qwen/qwen3.8-flash",            "Qwen3.8 Flash",              {"enabled": False}, 160, 20),
    ("qwen/qwen3.7-plus",             "Qwen3.7-Plus",               {"enabled": False}, 160, 18),
    ("qwen/qwen3.6-plus",             "Qwen3.6 Plus",               {"enabled": False}, 160, 18),
    ("qwen/qwen3.6-27b",              "Qwen3.6-27B",                {"enabled": False}, 160, 20),
    ("xiaomi/mimo-v2.6-flash",        "MiMo-V2.6-Flash",            {"enabled": False}, 160, 20),
    ("deepseek/deepseek-v3.2",        "DeepSeek V3.2",              {"enabled": False}, 160, 20),
    ("mistralai/mistral-large-2512",  "Mistral Large 3",            {"enabled": False}, 160, 18),
    ("mistralai/mistral-medium-3-5",  "Mistral Medium 3.5",         {"enabled": False}, 160, 20),
    ("mistralai/mistral-small-2603",  "Mistral Small 4",            {"enabled": False}, 160, 20),
    ("meta-llama/llama-4-maverick",   "Llama 4 Maverick",           {"enabled": False}, 160, 20),
    ("minimax/minimax-m3",            "MiniMax M3",                 {"enabled": False}, 160, 18),
    # --- 6 Expiring Dec-2026 Models (captured before sunset) ---
    ("upstage/solar-mini4",           "Solar Mini 4",               {"enabled": False}, 160, 18),
    ("openai/gpt-5-mini",             "GPT-5 Mini",                 {"effort": "minimal"}, 256, 20),
    ("openai/gpt-5-nano",             "GPT-5 Nano",                 {"effort": "minimal"}, 256, 20),
    ("microsoft/phi-4",               "Phi 4",                      None,               160, 18),
    ("z-ai/glm-4.5",                  "GLM-4.5",                    {"enabled": False}, 160, 18),
    ("moonshotai/kimi-k2-0905",       "Kimi K2 (0905)",             None,               160, 10),
]

TINKER_SPECS: list[tuple[str, str, str]] = [
    ("kimi-k3.1-pro",          "Kimi K3.1 Pro",              "moonshotai/kimi-k3.1-pro"),
    ("kimi-k2.6",              "Kimi K2.6",                  "moonshotai/kimi-k2.6"),
    ("inkling-2-small",        "Inkling 2 Small",            "thinkingmachines/inkling-2-small"),
    ("inkling",                "Inkling",                    "thinkingmachines/inkling"),
    ("inkling-2-mini-free",    "Inkling 2 Mini",             "thinkingmachines/inkling-2-mini"),
    ("nemotron-3-ultra",       "Nemotron 3 Ultra Base",      "nvidia/nemotron-3-ultra-550b-a55b"),
    ("nemotron-3-super",       "Nemotron 3 Super Base",      "nvidia/nemotron-3-super-120b-a12b"),
    ("nemotron-3.5-lightning", "Nemotron 3.5 Lightning",     "nvidia/nemotron-3.5-lightning"),
    ("deepseek-v4.1-flash",    "DeepSeek V4.1 Flash (1017)", "deepseek/deepseek-v4.1-flash-1017"),
    ("glm-5.3",                "GLM-5.3",                    "z-ai/glm-5.3"),
    ("glm-5.3-flash",          "GLM-5.3 Flash",              "z-ai/glm-5.3-flash"),
    ("qwen3.8-27b",            "Qwen3.8-27B",                "qwen/qwen3.8-27b"),
    ("gpt-oss-120b",           "gpt-oss-120b",               "openai/gpt-oss-120b"),
    ("gpt-oss-20b",            "gpt-oss-20b",                "openai/gpt-oss-20b"),
]


def slug_for(mid: str) -> str:
    return mid.strip().replace("/", "__").replace(":", "_")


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
    # Fallback: handle inline comma-separated `1: foo, 2: bar, ...` if <8 matched by line
    if len(preds) < 8:
        for m in re.finditer(r"(?:^|[\s,;])(?:_{0,3})(\d{1,2})(?:_{0,3})\s*[:.)\-=]+\s*(?:`|\"|')*([A-Za-z_][A-Za-z0-9_]*)", s):
            k = int(m.group(1))
            if 1 <= k <= n_blanks and k not in preds:
                preds[k] = m.group(2)
    # Fallback 2: strict whole-line `1 word` (no colon/dot, e.g. small models omitting punctuation)
    if len(preds) < 8:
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


def load_existing_ok(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("ok"):
            out[r["doc_id"]] = r
    return out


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
            ok = len(preds) >= 8 and r_tok == 0
            ci, cs, n_parsed = score_preds(preds, cd["answers"])
            return {
                "doc_id": cd["doc_id"],
                "domain": cd["domain"],
                "url": cd.get("url"),
                "ok": ok,
                "n_parsed": n_parsed,
                "acc_ci": ci,
                "acc_cs": cs,
                "r_tok": r_tok,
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
    by_id = dict(existing)
    for r in new_recs:
        if r.get("ok") or r["doc_id"] not in by_id:
            by_id[r["doc_id"]] = r
    ordered = [by_id[d["doc_id"]] for d in docs if d["doc_id"] in by_id]
    with out_path.open("w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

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
    import tinker
    from tinker import types
    from transformers import AutoTokenizer

    preset, name, canonical_mid = spec
    tid = TINKER_PRESETS[preset]
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TRACE_DIR / f"{slug_for(canonical_mid)}.jsonl"
    existing = load_existing_ok(out_path)
    todo = [d for d in docs if d["doc_id"] not in existing]
    t0 = time.time()

    new_recs: list[dict] = []
    if todo:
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
                        if att == 3:
                            return {"doc_id": cd["doc_id"], "domain": cd["domain"], "url": cd.get("url"), "ok": False, "n_parsed": 0, "acc_ci": 0.0, "acc_cs": 0.0, "r_tok": 0}
                        await asyncio.sleep(1.5 * (2 ** att))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                raw = tok.decode(list(resp.sequences[0].tokens), skip_special_tokens=True).strip()
            for st in stops:
                if st and st in raw:
                    raw = raw.split(st, 1)[0].strip()
            cot_leak = any(tag in raw.lower() for tag in ("<think", "content_thinking"))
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

    by_id = dict(existing)
    for r in new_recs:
        if r.get("ok") or r["doc_id"] not in by_id:
            by_id[r["doc_id"]] = r
    ordered = [by_id[d["doc_id"]] for d in docs if d["doc_id"] in by_id]
    with out_path.open("w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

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
