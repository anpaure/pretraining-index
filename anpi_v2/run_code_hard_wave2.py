"""Clean-82 OpenRouter runner & top-up for ANPI-Code-Hard (strictly 82 unique non-colliding docs = 820 blanks).

1. Runs all remaining Wave 2 OpenRouter models + the 8 previously-Tinker models on `runs/anpi_code_hard_clean82.json`
   so 100% of ANPI v3 models have verifiable per-doc_id JSONL traces on the exact same 82 unique texts.
2. Runs a top-up pass on every single trace currently below 82/82.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anpi_v2.run_code_hard_openai import SYS_P, parse_10
from anpi_v2.run_cloze_v2_special import GLM_LADDER, STEP_LADDER, _special_request

BENCH_PATH = ROOT / "runs" / "anpi_code_hard_clean82.json"
TRACE_DIR = ROOT / "runs" / "anpi_code_hard_traces"

# Standard OpenRouter models to run or top up to 82/82
STANDARD_MODELS: list[tuple[str, str, dict | None, int, int]] = [
    # --- Top-up Wave 1 models < 82/82 ---
    ("google/gemini-3.8-flash",          "Gemini 3.8 Flash",           {"effort": "minimal"}, 256, 20),
    ("anthropic/claude-fable-5",         "Claude Fable 5",             {"effort": "minimal"}, 160, 14),
    # --- 8 Tinker-align models on OpenRouter so EVERY model has exact 82-doc JSONL parity ---
    ("moonshotai/kimi-k3.1-pro",         "Kimi K3.1 Pro",              {"enabled": False},    160, 18),
    ("z-ai/glm-5.3",                     "GLM-5.3",                    {"enabled": False},    160, 18),
    ("z-ai/glm-5.3-flash",               "GLM-5.3 Flash",              {"enabled": False},    160, 18),
    ("deepseek/deepseek-v4.1-flash-1017","DeepSeek V4.1 Flash (1017)", {"enabled": False},    160, 18),
    ("qwen/qwen3.8-27b",                 "Qwen3.8-27B",                {"enabled": False},    160, 20),
    ("nvidia/nemotron-3-super-120b-a12b","Nemotron 3 Super Base",      {"enabled": False},    160, 18),
    ("openai/gpt-oss-120b",              "gpt-oss-120b",               {"effort": "low"},     256, 20),
    ("openai/gpt-oss-20b",               "gpt-oss-20b",                {"effort": "low"},     256, 20),
    # --- Remaining Wave 2 standard models ---
    ("nvidia/nemotron-3-ultra-550b-a55b","Nemotron 3 Ultra Base",      {"enabled": False},    160, 18),
    ("nvidia/nemotron-3.5-super-vl",     "Nemotron 3.5 Super VL Base", {"enabled": False},    160, 18),
    ("nvidia/nemotron-3.5-lightning",    "Nemotron 3.5 Lightning",     {"enabled": False},    160, 18),
    ("nvidia/nemotron-3-nano-30b-a3b",   "Nemotron 3 Nano Base",       {"enabled": False},    160, 20),
    ("google/gemini-3.1-flash-lite",     "Gemini 3.1 Flash-Lite",      {"enabled": False},    160, 20),
    ("google/gemini-3.5-flash-lite",     "Gemini 3.5 Flash-Lite",      {"effort": "minimal"}, 256, 20),
    ("qwen/qwen3.7-plus",                "Qwen3.7-Plus",               {"enabled": False},    160, 18),
    ("qwen/qwen3.6-plus",                "Qwen3.6 Plus",               {"enabled": False},    160, 18),
    ("qwen/qwen3.6-27b",                 "Qwen3.6-27B",                {"enabled": False},    160, 20),
    ("mistralai/mistral-large-2512",     "Mistral Large 3",            {"enabled": False},    160, 18),
    ("mistralai/mistral-medium-3-5",     "Mistral Medium 3.5",         {"enabled": False},    160, 20),
    ("mistralai/mistral-small-2603",     "Mistral Small 4",            {"enabled": False},    160, 20),
    ("minimax/minimax-m3",               "MiniMax M3",                 {"enabled": False},    160, 18),
    ("meta-llama/llama-4-maverick",      "Llama 4 Maverick",           {"enabled": False},    160, 20),
    ("ricursiveai/ripple-65b-preview",   "Ripple 65B Base",            {"enabled": False},    160, 18),
    ("openai/gpt-5-mini",                "GPT-5 Mini",                 {"effort": "minimal"}, 256, 20),
    ("openai/gpt-5-nano",                "GPT-5 Nano",                 {"effort": "minimal"}, 256, 20),
    ("openai/gpt-4.1-nano",              "GPT-4.1 Nano",               None,                  160, 22),
    ("microsoft/phi-4",                  "Phi 4",                      None,                  160, 18),
    ("thinkingmachines/inkling-2-small", "Inkling 2 Small",            {"enabled": False},    160, 14),
    ("thinkingmachines/inkling",         "Inkling",                    {"enabled": False},    160, 14),
    ("thinkingmachines/inkling-2-mini",  "Inkling 2 Mini",             {"enabled": False},    160, 14),
]

# Special models to top up to 82/82
SPECIAL_TOPUP: list[tuple[str, str, str, int]] = [
    ("z-ai/glm-5.3-prime",            "GLM-5.3 Prime",       "no_think_tool_grok",    14),
    ("z-ai/glm-5.4",                  "GLM-5.4",             "crusoe_minimal_ladder", 10),
    ("meta/muse-spark-open",          "Muse Spark Open",     "atem_self_completions", 12),
    ("meta/muse-wonder",              "Muse Wonder",         "muse_16shot_vertex",    12),
    ("stepfun/step-5",                "Step 5",              "stepfun_real_shots",     8),
]


def call_std(api_key: str, mid: str, rcfg: dict | None, max_tok: int, doc: dict) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://anpaure.github.io/pretraining-index/",
        "X-Title": "ANPI-Code-Hard",
    }
    tot_cost = 0.0
    last_err = ""
    for att in range(4):
        body: dict = {
            "model": mid,
            "messages": [
                {"role": "system", "content": SYS_P},
                {"role": "user", "content": doc["masked_text"]},
            ],
            "temperature": 0 if att == 0 else 0.1,
            "max_tokens": max_tok,
        }
        if rcfg is not None:
            body["reasoning"] = rcfg
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=25) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            msg = obj["choices"][0]["message"]
            raw = (msg.get("content") or "").strip()
            usage = obj.get("usage") or {}
            tot_cost += float(usage.get("cost") or 0.0)
            r_tok = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
            preds = parse_10(raw)
            if preds is not None:
                hits = sum(p.lower() == g.lower() for p, g in zip(preds, doc["answers"]))
                return {"doc_id": doc["doc_id"], "ok": True, "preds": preds, "n_correct": hits, "r_tok": r_tok, "cost": round(tot_cost, 6)}
            last_err = f"parse:{raw[:60]}"
        except urllib.error.HTTPError as e:
            code = e.code
            last_err = f"HTTP {code}: {e.read().decode('utf-8', errors='ignore')[:120]}"
            if code in (400, 404):
                break
            time.sleep(min(6.0, 1.2 * (2 ** att)))
        except Exception as e:
            last_err = str(e)[:120]
            time.sleep(min(6.0, 1.2 * (2 ** att)))
    return {"doc_id": doc["doc_id"], "ok": False, "error": last_err, "cost": round(tot_cost, 6)}


def call_spec(api_key: str, mid: str, mode: str, doc: dict) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://anpaure.github.io/pretraining-index/",
        "X-Title": "ANPI-Code-Hard",
    }
    cd = {"doc_id": doc["doc_id"], "domain": "code", "masked_text": doc["masked_text"], "url": doc.get("url", "")}
    max_att = 6 if mode in ("crusoe_minimal_ladder", "stepfun_real_shots") else 4
    tot_cost = 0.0
    last_err = ""
    for att in range(max_att):
        url, body = _special_request(mid, mode, cd, att)
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
            with urllib.request.urlopen(req, timeout=35) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            usage = obj.get("usage") or {}
            tot_cost += float(usage.get("cost") or 0.0)
            r_tok = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
            ch = obj["choices"][0]
            raw = (ch["message"].get("content") if "message" in ch else ch.get("text") or "").strip()
            preds = parse_10(raw)
            if preds is not None:
                hits = sum(p.lower() == g.lower() for p, g in zip(preds, doc["answers"]))
                return {"doc_id": doc["doc_id"], "ok": True, "preds": preds, "n_correct": hits, "r_tok": r_tok, "cost": round(tot_cost, 6)}
            last_err = f"parse:{raw[:60]}"
        except Exception as e:
            last_err = str(e)[:120]
            time.sleep(min(6.0, 1.2 * (1.8 ** att)))
    return {"doc_id": doc["doc_id"], "ok": False, "error": last_err, "cost": round(tot_cost, 6)}


def load_done(p: Path, clean_dids: set[str]) -> tuple[dict[str, dict], list[dict]]:
    done: dict[str, dict] = {}
    extras: list[dict] = []
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("ok"):
                if r["doc_id"] in clean_dids:
                    done[r["doc_id"]] = r
                else:
                    extras.append(r)
    return done, extras


def save_done(p: Path, docs: list[dict], done: dict[str, dict], extras: list[dict]) -> None:
    with p.open("w", encoding="utf-8") as f:
        for d in docs:
            if d["doc_id"] in done:
                f.write(json.dumps(done[d["doc_id"]]) + "\n")
        for r in extras:
            f.write(json.dumps(r) + "\n")


def main() -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY")
    docs = json.loads(BENCH_PATH.read_text(encoding="utf-8"))["docs"]
    clean_dids = {d["doc_id"] for d in docs}
    assert len(docs) == len(clean_dids) == 82, "clean82 benchmark must have 82 unique doc_ids!"
    total = 0.0

    print(f"=== CLEAN-82 STANDARD MODELS & TOP-UPS ({len(STANDARD_MODELS)}) ===", flush=True)
    for mid, name, rcfg, max_tok, workers in STANDARD_MODELS:
        p = TRACE_DIR / f"{mid.replace('/', '__')}.jsonl"
        done, extras = load_done(p, clean_dids)
        todo = [d for d in docs if d["doc_id"] not in done]
        if not todo:
            acc = sum(r["n_correct"] for r in done.values()) / (len(done) * 10.0) * 100.0
            print(f"  [SKIP 82/82] {name:28s} | acc={acc:5.2f}%", flush=True)
            continue
        t0 = time.time()
        spend = 0.0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(call_std, api_key, mid, rcfg, max_tok, d) for d in todo]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                spend += float(r.get("cost") or 0.0)
                if r.get("ok"):
                    done[r["doc_id"]] = r
        save_done(p, docs, done, extras)
        total += spend
        acc = (sum(r["n_correct"] for r in done.values()) / (len(done) * 10.0) * 100.0) if done else 0.0
        print(f"  [STD] {name:28s} | ok={len(done):2d}/82 | acc={acc:5.2f}% | ${spend:.3f} | {time.time()-t0:.1f}s", flush=True)

    print(f"=== CLEAN-82 SPECIAL TOP-UPS ({len(SPECIAL_TOPUP)}) ===", flush=True)
    for mid, name, mode, workers in SPECIAL_TOPUP:
        p = TRACE_DIR / f"{mid.replace('/', '__')}.jsonl"
        done, extras = load_done(p, clean_dids)
        todo = [d for d in docs if d["doc_id"] not in done]
        if not todo:
            acc = sum(r["n_correct"] for r in done.values()) / (len(done) * 10.0) * 100.0
            print(f"  [SKIP 82/82] {name:28s} | acc={acc:5.2f}%", flush=True)
            continue
        t0 = time.time()
        spend = 0.0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(call_spec, api_key, mid, mode, d) for d in todo]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                spend += float(r.get("cost") or 0.0)
                if r.get("ok"):
                    done[r["doc_id"]] = r
        save_done(p, docs, done, extras)
        total += spend
        acc = (sum(r["n_correct"] for r in done.values()) / (len(done) * 10.0) * 100.0) if done else 0.0
        print(f"  [SPC] {name:28s} | ok={len(done):2d}/82 | acc={acc:5.2f}% | ${spend:.3f} | {time.time()-t0:.1f}s", flush=True)

    print(f"\nCLEAN-82 COMPLETE! Total spend: ${total:.3f}", flush=True)


if __name__ == "__main__":
    main()
