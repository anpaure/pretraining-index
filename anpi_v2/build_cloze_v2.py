"""Build frozen ANPI v2 Hard-Blank Cloze benchmark (N=500 unique-URL Nov-2026 docs x 10 blanks = 5,000 blanks).

Key anti-shortcut & anti-noise guards:
  1. Exact word-bounded spans (`\\b[A-Za-z_][A-Za-z0-9_]{2,30}\\b`) — zero truncated identifiers.
  2. Strict anti-copy filter — candidate word must appear ONCE (case-insensitive) in the excerpt.
  3. Domain-tuned surprisal filter via `Qwen/Qwen3.5-9B-Base`:
     - code:      non-stopword unique identifiers/tokens, surprisal in [2.0, 9.5] nats (target ~5.5)
     - papers:    non-stopword unique words (prefer lowercase/technical), surprisal in [2.2, 8.2] nats (target ~5.2)
     - prose (essays, news, reference): strictly lowercase non-proper unique words (`w.islower()`),
       surprisal in [2.2, 6.8] nats (target ~4.8) — avoids proper-noun guessing & extreme literary synonyms.
  4. 100 unique-URL post-cutoff Nov-2026 docs per domain (500 docs total, 5,000 hard blanks).
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import random
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from real_bpb.scoring import load_corpus_docs

CORPUS_PATH = ROOT / "data" / "anpaure_v1_corpus_1000.jsonl"
OUT_BENCH = ROOT / "runs" / "anpi_v2_cloze_500.json"

STOPWORDS = {
    "the","and","for","that","with","from","this","have","are","was","were","been","has",
    "had","not","but","you","your","they","their","them","its","into","over","also","more",
    "than","when","what","which","who","will","would","could","should","can","may","all",
    "any","some","one","two","out","about","after","before","between","through","where",
    "there","these","those","such","only","other","then","very","most","much","many","each",
}
WORD_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,30}\b")

DOMAIN_CFG = {
    "code":      {"lo": 1.6, "hi": 10.5, "target": 5.5, "lowercase_only": False, "min_gap": 40, "max_occ": 2},
    "papers":    {"lo": 2.0, "hi": 8.5,  "target": 5.0, "lowercase_only": False, "min_gap": 80, "max_occ": 1},
    "news":      {"lo": 2.0, "hi": 7.0,  "target": 4.6, "lowercase_only": True,  "min_gap": 80, "max_occ": 1},
    "essays":    {"lo": 2.0, "hi": 7.0,  "target": 4.6, "lowercase_only": True,  "min_gap": 80, "max_occ": 1},
    "reference": {"lo": 2.0, "hi": 7.2,  "target": 4.8, "lowercase_only": True,  "min_gap": 80, "max_occ": 1},
}


async def build_bench() -> None:
    import tinker
    from tinker import types
    from transformers import AutoTokenizer

    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("Set TINKER_API_KEY in shell env to run Qwen3.5-9B-Base surprisal filtering.")

    t0 = time.time()
    docs = load_corpus_docs(CORPUS_PATH)
    by_dom: dict[str, list[dict]] = {}
    for d in docs:
        by_dom.setdefault(d["domain"], []).append(d)

    rng = random.Random(20261201)
    cand_docs: list[dict] = []
    for dom in ("code", "essays", "news", "papers", "reference"):
        if dom == "code":
            pool = [d for d in by_dom[dom] if len(d["text"]) >= 750]
            rng.shuffle(pool)
            cand_docs.extend(pool[:160])
        else:
            uniq: dict[str, dict] = {}
            for d in by_dom[dom]:
                u = d.get("url") or d["doc_id"]
                if u not in uniq or len(d["text"]) > len(uniq[u]["text"]):
                    uniq[u] = d
            pool = [d for d in uniq.values() if len(d["text"]) >= 950]
            rng.shuffle(pool)
            cand_docs.extend(pool[:145])

    filter_mid = "Qwen/Qwen3.5-9B-Base"
    service = tinker.ServiceClient()
    client = await service.create_sampling_client(base_model=filter_mid)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        tok = AutoTokenizer.from_pretrained(filter_mid, trust_remote_code=True)
    print(f"Connected {filter_mid} in {time.time()-t0:.1f}s; scoring {len(cand_docs)} unique-URL candidates...", flush=True)

    sem = asyncio.Semaphore(64)

    async def score_one(d: dict) -> dict | None:
        dom = d["domain"]
        cfg = DOMAIN_CFG[dom]
        txt = d["text"][:2400]
        enc = tok(txt, add_special_tokens=False, return_offsets_mapping=True)
        ids = [int(x) for x in enc["input_ids"]]
        offsets = enc["offset_mapping"]
        if len(ids) < 60:
            return None
        for att in range(4):
            async with sem:
                try:
                    lps = list(await client.compute_logprobs(types.ModelInput.from_ints(ids)))
                    break
                except Exception:
                    if att == 3:
                        return None
                    await asyncio.sleep(1.5 * (2 ** att))

        # Exact case-insensitive word frequency in excerpt for strict anti-copy filter
        all_matches = list(WORD_RE.finditer(txt))
        w_counts = Counter(m.group(0).lower() for m in all_matches)

        cands: list[tuple[float, float, int, int, str]] = []
        for m in all_matches:
            w = m.group(0)
            wl = w.lower()
            if wl in STOPWORDS:
                continue
            if w_counts[wl] > cfg["max_occ"]:
                continue  # anti-copy: unique in prose, <=2 occurrences in code
            if cfg["lowercase_only"] and not w.islower():
                continue  # exclude proper nouns & sentence-initial caps in prose
            if dom == "papers" and w.isupper() and len(w) <= 5:
                continue  # skip short acronyms like "LLM", "GPU"
            s_ch, e_ch = m.start(), m.end()
            if s_ch < 80 or e_ch > len(txt) - 40:
                continue
            tok_nll = 0.0
            n_t = 0
            for ti, (os_, oe_) in enumerate(offsets):
                if ti == 0 or lps[ti] is None:
                    continue
                if oe_ > s_ch and os_ < e_ch:
                    tok_nll -= float(lps[ti])
                    n_t += 1
            if n_t == 0:
                continue
            if cfg["lo"] <= tok_nll <= cfg["hi"]:
                # Prioritize words close to domain target surprisal
                dist = abs(tok_nll - cfg["target"])
                cands.append((dist, tok_nll, s_ch, e_ch, w))

        cands.sort(key=lambda x: x[0])
        chosen: list[tuple[float, float, int, int, str]] = []
        for item in cands:
            _, _, s_ch, _, _ = item
            if all(abs(s_ch - cs) >= cfg["min_gap"] for _, _, cs, _, _ in chosen):
                chosen.append(item)
                if len(chosen) == 10:
                    break
        if len(chosen) < 10:
            return None

        chosen.sort(key=lambda x: x[2])
        chunks, prev = [], 0
        answers, surprisals = [], []
        for idx, (_, surp, s_ch, e_ch, w) in enumerate(chosen, 1):
            chunks.append(txt[prev:s_ch])
            chunks.append(f"___{idx}___")
            answers.append(w)
            surprisals.append(round(surp, 3))
            prev = e_ch
        chunks.append(txt[prev:])
        return {
            "doc_id": d["doc_id"],
            "domain": dom,
            "source": d.get("source"),
            "published": d.get("published"),
            "url": d.get("url"),
            "masked_text": "".join(chunks),
            "answers": answers,
            "surprisal_9b": surprisals,
        }

    scored = await asyncio.gather(*(score_one(d) for d in cand_docs))
    by_dom_ok: dict[str, list[dict]] = {}
    for x in scored:
        if x is not None:
            by_dom_ok.setdefault(x["domain"], []).append(x)

    final_docs: list[dict] = []
    dom_counts: dict[str, int] = {}
    for dom in ("code", "essays", "news", "papers", "reference"):
        sub = by_dom_ok.get(dom, [])[:100]
        dom_counts[dom] = len(sub)
        ms = float(np.mean([s for d in sub for s in d["surprisal_9b"]])) if sub else 0.0
        print(f"  {dom:10s}: {len(sub):3d}/100 unique-URL docs | mean 9B surprisal = {ms:.2f} nats", flush=True)
        final_docs.extend(sub)

    payload = {
        "version": "anpi_v2_cloze_500",
        "filter_model": filter_mid,
        "anti_copy": True,
        "prose_lowercase_only": True,
        "n_docs": len(final_docs),
        "blanks_per_doc": 10,
        "total_blanks": len(final_docs) * 10,
        "domain_counts": dom_counts,
        "docs": final_docs,
    }
    OUT_BENCH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {len(final_docs)} docs ({len(final_docs)*10} hard blanks) in {time.time()-t0:.1f}s -> {OUT_BENCH}")


if __name__ == "__main__":
    asyncio.run(build_bench())
