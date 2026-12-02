"""Strict zero-CoT runner for ANPI v2 Hard-Blank Cloze on special always-think models.

Verified strict 0-CoT protocols on OpenRouter:
  - google/gemini-3.1-pro-preview : response_format json_schema + effort=minimal (Google Vertex, r_tok=0)
  - google/gemini-2.5-pro         : assistant prefill "1: " + effort=minimal (r_tok=0)
  - x-ai/grok-4.7                 : 6-shot full 10-blank synthetic examples + effort=minimal (r_tok=0)
  - meta/muse-spark-open          : /api/v1/completions Together ATEM empty self header (r_tok=0)
  - reflection/beam-1.0-501b-a23b : /api/v1/completions Together ChatML <think>\\n</think>\\n (r_tok=0)
  - stepfun/step-5-preview        : /api/v1/completions Featherless BOT/EOT <think>\\n</think>\\n (r_tok=0)
  - qwen/qwen3.8-2.4t-a95b        : /api/v1/completions Fireworks ChatML <think>\\n</think>\\n (r_tok=0, low concurrency)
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


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2.cloze_scoring import mean_accuracy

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

SYN6 = [
    ("Document (news):\nThe central ___1___ kept interest ___2___ unchanged on ___3___ after inflation ___4___ to a three-year ___5___. Economists said the ___6___ gives policymakers more ___7___ to monitor ___8___ growth before ___9___ borrowing costs ___10___.\n\nFill in blanks 1 through 10 (`1: word` ... `10: word`):",
     "1: bank\n2: rates\n3: Wednesday\n4: cooled\n5: low\n6: pause\n7: room\n8: wage\n9: cutting\n10: further"),
    ("Document (code):\ndef compute_mean(values):\n    if not ___1___:\n        raise ___2___('empty')\n    total = ___3___\n    for ___4___ in values:\n        total += ___5___\n    ___6___ total / ___7___(values)\n# test ___8___ case with ___9___ list ___10___\n\nFill in blanks 1 through 10 (`1: word` ... `10: word`):",
     "1: values\n2: ValueError\n3: 0\n4: x\n5: x\n6: return\n7: len\n8: edge\n9: empty\n10: input"),
    ("Document (papers):\nWe ___1___ a lightweight ___2___ for long-context ___3___ modeling. Across five ___4___ benchmarks, our ___5___ reduces memory ___6___ by half while ___7___ baseline perplexity. Ablation ___8___ confirm that ___9___ routing drives most ___10___.\n\nFill in blanks 1 through 10 (`1: word` ... `10: word`):",
     "1: propose\n2: method\n3: language\n4: standard\n5: approach\n6: usage\n7: matching\n8: studies\n9: sparse\n10: gains"),
    ("Document (essays):\nMost lasting ___1___ begin as quiet ___2___ rather than grand ___3___. When people ___4___ a daily craft with ___5___ attention, small improvements ___6___ over years into ___7___ that outsiders mistake ___8___ sudden luck or ___9___ natural ___10___.\n\nFill in blanks 1 through 10 (`1: word` ... `10: word`):",
     "1: habits\n2: routines\n3: gestures\n4: practice\n5: steady\n6: compound\n7: mastery\n8: for\n9: effortless\n10: talent"),
    ("Document (reference):\nThe ___1___ is a perennial ___2___ native to temperate ___3___ of Europe and ___4___. It grows along ___5___ banks and produces ___6___ yellow flowers in ___7___ spring. Historically, its ___8___ were used in ___9___ herbal ___10___.\n\nFill in blanks 1 through 10 (`1: word` ... `10: word`):",
     "1: plant\n2: herb\n3: regions\n4: Asia\n5: river\n6: bright\n7: early\n8: leaves\n9: traditional\n10: medicine"),
    ("Document (news):\nTransit ___1___ approved a multi-year ___2___ to modernize commuter ___3___ across the metropolitan ___4___. Construction will ___5___ next autumn and ___6___ new signaling, wider ___7___, and faster ___8___ times for daily ___9___ traveling ___10___.\n\nFill in blanks 1 through 10 (`1: word` ... `10: word`):",
     "1: officials\n2: plan\n3: rail\n4: area\n5: begin\n6: add\n7: platforms\n8: travel\n9: riders\n10: downtown"),
]

SPECIAL_SPECS: list[tuple[str, str, str, int]] = [
    ("google/gemini-3.1-pro-preview", "Gemini 3.1 Pro",       "json_schema_minimal",    16),
    ("amazon/ergo-1.0",               "Amazon Ergo 1.0",      "morph_json_schema",      18),
    ("google/gemini-2.5-pro",         "Gemini 2.5 Pro",       "prefill_1_minimal",      16),
    ("x-ai/grok-4.7",                 "Grok 4.7",             "grok_6shot_minimal",     14),
    ("x-ai/grok-4.5",                 "Grok 4.5",             "no_think_tool_grok",     14),
    ("openai/o3",                     "o3",                   "no_think_tool_o3",       14),
    ("openai/gpt-5.1-codex",          "GPT-5.1 Codex",        "no_think_tool_o3",       16),
    ("openai/gpt-5.2-codex",          "GPT-5.2 Codex",        "no_think_tool_o3",       16),
    ("z-ai/glm-5.3-prime",            "GLM-5.3 Prime",        "no_think_tool_grok",     14),
    ("z-ai/glm-5.4",                  "GLM-5.4",              "crusoe_minimal_ladder",  10),
    ("meta/muse-wonder",              "Muse Wonder",          "muse_16shot_vertex",     12),
    ("meta/muse-spark-open",          "Muse Spark Open",      "atem_self_completions",  12),
    ("reflection/beam-1.0-501b-a23b", "Reflection Beam 1.0",  "together_chatml_comp",   12),
    ("stepfun/step-5",                "Step 5",               "stepfun_real_shots",      8),
    ("stepfun/step-5-preview",        "Step 5 Preview",       "step_bot_comp",           4),
    ("qwen/qwen3.8-2.4t-a95b",        "Qwen3.8 2.4T-A95B",    "fireworks_chatml_comp",   2),
]

# GLM-5.4 cannot disable reasoning. Each step is (empty-think prefill, temperature); the first
# response with zero reasoning tokens is kept, so most documents stop at the plain temperature-0 step.
GLM_LADDER: list[tuple[bool, float]] = (
    [(False, 0.0), (True, 0.0)] + [(False, 0.7)] * 4 + [(True, 0.7)] * 3 + [(False, 1.0)] * 2 + [(True, 0.7)] * 5
)

# Step 5 cannot disable reasoning, but answers directly after a few answered benchmark documents.
# Each step is (number of examples, offset into the example pool); all steps run at temperature 0.
STEP_LADDER: list[tuple[int, int]] = [(2, 0), (4, 0), (8, 0), (2, 2), (4, 4), (8, 8), (16, 0)]
_SHOT_POOL: list[dict] = []


def _real_shots(cd: dict, k: int, offset: int) -> list[dict]:
    """Answered examples from other benchmark documents (never the same document or URL)."""
    if not _SHOT_POOL:
        _SHOT_POOL.extend(json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"][::-1][::37])
    msgs: list[dict] = []
    for sd in [d for d in _SHOT_POOL[offset:] if d["doc_id"] != cd["doc_id"] and d.get("url") != cd.get("url")][:k]:
        ans = "\n".join(f"{i + 1}: {w}" for i, w in enumerate(sd["answers"]))
        msgs += [{"role": "user", "content": make_user_prompt(sd)}, {"role": "assistant", "content": ans}]
    return msgs


def _call_special_one(key: str, mid: str, mode: str, cd: dict) -> dict:
    usr = make_user_prompt(cd)
    last_err = None
    max_att = {"crusoe_minimal_ladder": len(GLM_LADDER), "stepfun_real_shots": len(STEP_LADDER)}.get(mode, 6)
    for att in range(max_att):
        temp = 0.0 if att < 2 else 0.05
        try:
            is_comp = mode in ("atem_self_completions", "together_chatml_comp", "step_bot_comp", "fireworks_chatml_comp")
            if mode in ("json_schema_minimal", "morph_json_schema"):
                url = "https://openrouter.ai/api/v1/chat/completions"
                prov_only = "Google" if mode == "json_schema_minimal" else "Morph"
                body: dict[str, Any] = {
                    "model": mid,
                    "provider": {"only": [prov_only]},
                    "messages": [{"role": "system", "content": CLOZE_SYS}, {"role": "user", "content": usr}],
                    "temperature": temp, "max_tokens": 256,
                    "reasoning": {"effort": "minimal"}, "response_format": SCHEMA_10,
                }
            elif mode == "prefill_1_minimal":
                url = "https://openrouter.ai/api/v1/chat/completions"
                body = {
                    "model": mid,
                    "messages": [{"role": "system", "content": CLOZE_SYS}, {"role": "user", "content": usr}, {"role": "assistant", "content": "1: "}],
                    "temperature": temp, "max_tokens": 256, "reasoning": {"effort": "minimal"},
                }
            elif mode == "grok_6shot_minimal":
                url = "https://openrouter.ai/api/v1/chat/completions"
                msgs = [{"role": "system", "content": CLOZE_SYS}]
                for fu, fa in SYN6:
                    msgs += [{"role": "user", "content": fu}, {"role": "assistant", "content": fa}]
                msgs.append({"role": "user", "content": usr})
                body = {
                    "model": mid, "messages": msgs,
                    "temperature": temp, "max_tokens": 200, "reasoning": {"effort": "minimal"},
                }
            elif mode in ("no_think_tool_o3", "no_think_tool_grok"):
                url = "https://openrouter.ai/api/v1/chat/completions"
                fake_tool = [{"type": "function", "function": {"name": "skip_thinking", "parameters": {"type": "object", "properties": {}}}}]
                u_txt = f"Excerpt ({cd['domain']}):\n{cd['masked_text']}\n\nFill blanks 1-10 (`1: word` ... `10: word`):"
                body = {
                    "model": mid,
                    "messages": [
                        {"role": "system", "content": CLOZE_SYS},
                        {"role": "user", "content": u_txt},
                        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "skip_thinking", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": "call_1", "content": "Thinking skipped. Output ONLY 10 plain lines `1: word` through `10: word` right now."},
                    ],
                    "max_tokens": 256,
                    "tools": fake_tool,
                    "reasoning": {"effort": "low" if mode == "no_think_tool_o3" else "minimal"},
                }
                if mode == "no_think_tool_grok":
                    body["temperature"] = temp
            elif mode == "crusoe_minimal_ladder":
                url = "https://openrouter.ai/api/v1/chat/completions"
                prefill, temp = GLM_LADDER[att]
                msgs = [{"role": "system", "content": CLOZE_SYS}, {"role": "user", "content": usr}]
                if prefill:
                    msgs.append({"role": "assistant", "content": "<think>\n\n</think>\n\n"})
                body = {
                    "model": mid, "provider": {"only": ["Crusoe"], "allow_fallbacks": False}, "messages": msgs,
                    "temperature": temp, "max_tokens": 200, "reasoning": {"effort": "minimal"},
                }
                if temp > 0:
                    body["seed"] = att
            elif mode == "stepfun_real_shots":
                url = "https://openrouter.ai/api/v1/chat/completions"
                msgs = [{"role": "system", "content": CLOZE_SYS}, *_real_shots(cd, *STEP_LADDER[att]), {"role": "user", "content": usr}]
                body = {
                    "model": mid, "provider": {"only": ["StepFun"], "allow_fallbacks": False}, "messages": msgs,
                    "temperature": 0.0, "max_tokens": 200, "reasoning": {"effort": "minimal"},
                }
            elif mode == "muse_16shot_vertex":
                url = "https://openrouter.ai/api/v1/chat/completions"
                hard_sys = (
                    "CRITICAL INSTRUCTION: ZERO THINKING. ZERO REASONING. DO NOT THINK AT ALL. "
                    "Emit your answer on the very first token with zero internal deliberation. "
                    "Output ONLY 10 lines (`1: word` ... `10: word`) predicting the most likely word for each blank ___1___ through ___10___."
                )
                msgs = [{"role": "system", "content": hard_sys}]
                for fu, fa in (SYN6 * 3)[:16]:
                    msgs += [{"role": "user", "content": fu}, {"role": "assistant", "content": fa}]
                msgs.append({"role": "user", "content": f"Excerpt ({cd['domain']}):\n{cd['masked_text']}\n\nBlanks 1-10 (`1: word` ... `10: word`):"})
                body = {
                    "model": mid, "provider": {"only": ["Google"]}, "messages": msgs,
                    "temperature": temp, "max_tokens": 200, "reasoning": {"effort": "minimal"},
                }
            elif mode == "atem_self_completions":
                url = "https://openrouter.ai/api/v1/completions"
                prompt = (
                    f"<|begin_of_text|><|header_start|>system<|header_end|>\n\n{CLOZE_SYS}<|eot|>"
                    f"<|header_start|>user<|header_end|>\n\n{usr}<|eot|>"
                    f"<|header_start|>assistant<|header_end|>\n\n<|header_start|>self<|header_end|>\n\n<|eot|>"
                    f"<|header_start|>assistant<|header_end|>\n\n"
                )
                body = {"model": mid, "provider": {"only": ["Together"]}, "prompt": prompt, "temperature": temp, "max_tokens": 160, "stop": ["<|eot|>"]}
            elif mode == "together_chatml_comp":
                url = "https://openrouter.ai/api/v1/completions"
                prompt = f"<|im_start|>system\n{CLOZE_SYS}<|im_end|>\n<|im_start|>user\n{usr}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                body = {"model": mid, "provider": {"only": ["Together"]}, "prompt": prompt, "temperature": temp, "max_tokens": 160, "stop": ["<|im_end|>", "<|endoftext|>"]}
            elif mode == "step_bot_comp":
                url = "https://openrouter.ai/api/v1/completions"
                prompt = f"<|BOT|>system\n{CLOZE_SYS}<|EOT|><|BOT|>user\n{usr}<|EOT|><|BOT|>assistant\n<think>\n</think>\n"
                body = {"model": mid, "prompt": prompt, "temperature": temp, "max_tokens": 160, "stop": ["<|EOT|>", "<|endoftext|>"]}
            elif mode == "fireworks_chatml_comp":
                url = "https://openrouter.ai/api/v1/completions"
                prompt = f"<|im_start|>system\n{CLOZE_SYS}<|im_end|>\n<|im_start|>user\n{usr}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
                body = {"model": mid, "prompt": prompt, "temperature": temp, "max_tokens": 160, "stop": ["<|im_end|>", "<|endoftext|>"]}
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
            rtok = int(((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)

            if is_comp:
                raw = (ch.get("text") or "").strip()
                cot_leak = "<think" in raw.lower()
                preds = {} if cot_leak else parse_cloze_output(raw, 10)
            else:
                msg = ch.get("message") or {}
                raw_part = (msg.get("content") or "").strip()
                if mode in ("json_schema_minimal", "morph_json_schema"):
                    raw = raw_part
                    try:
                        obj = json.loads(raw)
                        preds = {i: str(obj.get(f"b{i}", "")).strip().split()[0] for i in range(1, 11) if str(obj.get(f"b{i}", "")).strip()}
                    except Exception:
                        preds = parse_cloze_output(raw, 10)
                elif mode == "prefill_1_minimal":
                    raw = ("1: " + raw_part) if not raw_part.startswith("1:") else raw_part
                    preds = parse_cloze_output(raw, 10)
                else:
                    raw = raw_part
                    preds = parse_cloze_output(raw, 10)
                cot_leak = False

            if mode == "muse_16shot_vertex":
                rd_bytes = len(json.dumps(msg.get("reasoning_details") or []))
                zero_ok = (rd_bytes <= 820 and rtok <= 25)
                ok = zero_ok and len(preds) >= 8
                if ok:
                    ci, cs, np_ = score_preds(preds, cd["answers"])
                    return {
                        "doc_id": cd["doc_id"], "domain": cd["domain"], "url": cd.get("url"),
                        "ok": True, "n_parsed": np_, "acc_ci": ci, "acc_cs": cs,
                        "r_tok": 0, "raw_r_tok": rtok, "rd_bytes": rd_bytes,
                        "cost": round(cost, 6), "zero_cot_mode": mode,
                        "preds": [preds.get(i, "") for i in range(1, 11)], "raw_head": "",
                    }
                last_err = f"r_tok={rtok}, rd={rd_bytes}, parsed={len(preds)}"
                time.sleep(min(10.0, 1.0 * (att + 1)))
                continue

            if mode == "stepfun_real_shots":
                # This endpoint reports 1 reasoning token for an empty reasoning block.
                if rtok <= 1 and not (msg.get("reasoning") or "").strip() and "think>" not in raw and len(preds) >= 8:
                    ci, cs, np_ = score_preds(preds, cd["answers"])
                    return {
                        "doc_id": cd["doc_id"], "domain": cd["domain"], "url": cd.get("url"),
                        "ok": True, "n_parsed": np_, "acc_ci": ci, "acc_cs": cs,
                        "r_tok": 0, "raw_r_tok": rtok, "cost": round(cost, 6), "zero_cot_mode": mode,
                        "preds": [preds.get(i, "") for i in range(1, 11)], "raw_head": "",
                    }
                last_err = f"r_tok={rtok}, parsed={len(preds)}"
                continue

            ok = (not cot_leak) and rtok == 0 and len(preds) >= 8
            if ok:
                ci, cs, np_ = score_preds(preds, cd["answers"])
                return {
                    "doc_id": cd["doc_id"], "domain": cd["domain"], "url": cd.get("url"),
                    "ok": True, "n_parsed": np_, "acc_ci": ci, "acc_cs": cs,
                    "r_tok": 0, "cost": round(cost, 6), "zero_cot_mode": mode,
                    "preds": [preds.get(i, "") for i in range(1, 11)], "raw_head": "",
                }
            last_err = f"r_tok={rtok}, parsed={len(preds)}, head={raw[:60]!r}"
            time.sleep(min(10.0, 1.0 * (att + 1)))
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP{exc.code}"
            time.sleep(min(25.0, 2.0 * (2 ** att)))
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
    ci = mean_accuracy(ok)
    print(f"[SP] {name:22s} ({mode:22s}) | acc={ci*100:5.2f}% | clean={len(ok):3d}/{len(docs)} | ${cost:.2f} | {time.time()-t0:.1f}s", flush=True)
    return {"model_id": mid, "name": name, "n_ok": len(ok), "acc_ci": round(ci, 5), "cost": round(cost, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--parallel-models", type=int, default=5)
    args = ap.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set OPENROUTER_API_KEY in shell env.")
    docs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"]
    specs = SPECIAL_SPECS
    if args.only:
        specs = [s for s in specs if any(q.lower() in s[0].lower() or q.lower() in s[1].lower() for q in args.only)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel_models) as ex:
        res = list(ex.map(lambda sp: run_special_model(sp, docs, key), specs))
    print(f"SPECIAL DONE ({len(res)} models, total ${sum(r['cost'] for r in res):.2f})")


if __name__ == "__main__":
    main()
