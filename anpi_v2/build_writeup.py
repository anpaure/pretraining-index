"""Build the technical report (`WRITEUP.md` and `docs/writeup.html`) from computed numbers.

Every ANPI figure in the report is read from `runs/anpi_v2_calibrated.json` and
`runs/anpi_v2_writeup_numbers.json`, so the text cannot drift from the data:

    python3 -m anpi_v2.build_v2_page       # calibration, intervals, held-out test
    python3 -m anpi_v2.writeup_numbers     # mix comparison, frontier noise, white-box floor
    python3 -m anpi_v2.build_writeup       # this file

Two kinds of figures are constants rather than computed, and the report says so where they appear:
results for external benchmarks (their per-model tables are not in this repository) and the
reasoning-off A/B checks (responses were not archived).
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAL_PATH = ROOT / "runs" / "anpi_v2_calibrated.json"
NUM_PATH = ROOT / "runs" / "anpi_v2_writeup_numbers.json"
OUT_MD = ROOT / "WRITEUP.md"
OUT_HTML = ROOT / "docs" / "writeup.html"

SITE = "https://anpaure.github.io/pretraining-index"
REPO = "https://github.com/anpaure/pretraining-index"

# External proxies, computed on November 27, 2026 from each benchmark's public results.
# Their per-model tables are not in this repository, so these were not recomputed.
EXTERNAL = {
    "AA-Omniscience": {
        "oai_r": "+0.880 / +0.997", "loo": "3.27% (6.4%)", "loo11": "3.14% (6.5%)", "up2": "8.55%", "o3": "3.44%",
        "elie": "4.72%", "reasoning": "8 to 10 points", "top": "79.1%", "cost": "not measured",
    },
    "SimpleQA-Verified": {
        "oai_r": "+0.913 / +0.900", "loo": "2.69% (6.0%)", "loo11": "2.95% (6.4%)", "up2": "7.27%", "o3": "5.18%",
        "elie": "too few shared", "reasoning": "o3 +18 points", "top": "94.0%", "cost": "not measured",
    },
    "Mercor, six exams": {
        "oai_r": "+0.852 / +0.930", "loo": "3.61% (7.0%)", "loo11": "3.73% (7.6%)", "up2": "8.68%", "o3": "6.89%",
        "elie": "not tested", "reasoning": "o3 +21 points", "top": "90.4%", "cost": "$35 to $88",
    },
}
V1_RANKING_COST = "$1 to $3"

# Reasoning-off protocols compared with a native run on the same model and documents (December 2, 2026).
# 100 documents each, all 5,000 blanks scored. The responses were not archived.
PROTOCOL_AB = [
    ("Forced tool turn", "GPT-5.2", 100, 48.40, 48.40, 0.00, 2.40),
    ("Forced tool turn", "GPT-5.4", 100, 52.30, 51.80, -0.50, 2.34),
    ("Structured output", "GPT-5.4", 100, 52.30, 51.40, -0.90, 1.91),
    ("Structured output", "Gemini 4 Carbon", 99, 59.90, 60.30, 0.40, 2.27),
]


def _signed(v: float, d: int = 1) -> str:
    return f"{'+' if v >= 0 else '−'}{abs(v):.{d}f}%"


_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def _word(n: int, cap: bool = False) -> str:
    w = _WORDS[n] if 0 <= n < len(_WORDS) else str(n)
    return w.capitalize() if cap else w


def _table(header: list[str], rows: list[list[str]], right: set[int] | None = None) -> str:
    right = set(range(1, len(header))) if right is None else right
    sep = ["---:" if i in right else "---" for i in range(len(header))]
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, sep] + rows)


def render_markdown() -> str:
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    x = json.loads(NUM_PATH.read_text(encoding="utf-8"))
    m, h, t = cal["meta"], cal["meta"]["honest"], x["totals"]
    by = {r["name"]: r for r in cal["models"]}
    st, sv = m["stress"]["dual"], m["stress"]["v1"]
    bl = h["blind"]
    scored = [r for r in bl["models"] if r["kind"] in ("scored", "indexed")]
    collapse = next(r for r in bl["models"] if r["kind"] == "collapse")
    small = sorted((r for r in scored if not r["in_interval"]), key=lambda r: r["err_pct"])
    mx = x["mixes"]
    live, v1m = mx["Dual-T1"], mx["v1 AUC"]
    nest_e, nest_t = h["nested"]["elie14"], h["nested"]["open12"]
    picks = list(nest_e["picks"].values()) + list(nest_t["picks"].values())
    top = cal["models"][:12]
    pair = {(p["a"], p["b"]): p for p in x["frontier_pairs"]}
    f52, carbon, astra, argon = (by[n] for n in ("Claude Fable 5.2", "Gemini 4 Carbon", "GPT-6.2 Astra", "Gemini 4 Argon"))
    lead = (carbon["dual_oai_est"] / f52["dual_oai_est"] - 1) * 100
    pack = (argon["dual_oai_est"] / carbon["dual_oai_est"] - 1) * 100
    axis = {a["name"]: a for a in x["frontier_axis"]}
    wb = x["whitebox"]
    sb = {(p["reference"], p["variant"]): p for p in x["same_base"]}
    o3 = sb[("GPT-4.1", "o3")]
    forced = [("GPT-4.1", "o3"), ("GPT-5.1", "GPT-5.1 Codex"), ("GPT-5.2", "GPT-5.2 Codex")]
    drops = [by[r]["acc_ci"] - by[v]["acc_ci"] for r, v in forced]
    samp = x["frontier_sampling_sd_pct"]
    kimi = by["Kimi K3.1 Pro"]
    gss = [by[n] for n in ("gpt-oss-120b", "gpt-oss-20b")]
    n_special = sum(1 for r in cal["models"] if r["provider"] == "openrouter_special")
    assert all(by[r]["code_acc"] - by[v]["code_acc"] > by[r]["prose_acc"] - by[v]["prose_acc"] for r, v in forced), "Section 6 says code drops more than prose"
    cols = [("oai_loo", "OpenAI with each value held out"), ("oai_up2", "OpenAI's two strongest"), ("elie_lolo", "Elie's set"), ("tinker_lolo", "our set"),
            ("blind_in_range", "the held-out models in range"), ("blind_all", "all seven held-out models")]
    label = {"Dual-T1": "the v2 score", "Triad": "the three-way blend", "Dual-AUC": "blanks plus the ranking score", "Cloze": "blanks alone", "Top-1": "ranked-first alone", "v1 AUC": "the v1 ranking score"}
    wins: dict[str, list[str]] = {}
    for key, name in cols:
        wins.setdefault(min(mx, key=lambda k: mx[k][key]), []).append(name)
    winners = "; ".join(f"{label[k]} is best on {' and '.join(v)}" for k, v in wins.items())
    pub = [r for r in cal["models"] if r["oai_exact"]]
    n_in = sum(r["interval"][0] <= r["oai_pub"] <= r["interval"][1] for r in pub)
    cover = (f"All ten published values fall inside their interval, and {'all ten' if h['oai_loo_covered'] == 10 else str(h['oai_loo_covered'])} still do when each is held out."
             if n_in == 10 else f"{n_in} of the ten published values fall inside their interval ({h['oai_loo_covered']} when each is held out).")

    oai_tbl = _table(
        ["Hold-out test on OpenAI's ten published values", "v2", "v1 ranking score"],
        [
            ["Each value held out in turn (worst case)", f"{st['loo_mean']:.2f}% ({st['loo_max']:.2f}%)", f"{sv['loo_mean']:.2f}% ({sv['loo_max']:.2f}%)"],
            ["Every pair held out (worst case)", f"{st['l2o_mean']:.2f}% ({st['l2o_max']:.2f}%)", f"{sv['l2o_mean']:.2f}% ({sv['l2o_max']:.2f}%)"],
            ["Every triple held out (worst case)", f"{st['l3o_mean']:.2f}% ({st['l3o_max']:.2f}%)", f"{sv['l3o_mean']:.2f}% ({sv['l3o_max']:.2f}%)"],
            ["Two strongest predicted from the other eight", f"{st['up2_mean']:.2f}%", f"{sv['up2_mean']:.2f}%"],
            ["Three strongest predicted from the other seven", f"{st['up3_mean']:.2f}%", f"{sv['up3_mean']:.2f}%"],
            ["Two weakest predicted from the other eight", f"{st['dn2_mean']:.2f}%", f"{sv['dn2_mean']:.2f}%"],
            ["Middle four predicted from the outer six", f"{st['mid4_mean']:.2f}%", f"{sv['mid4_mean']:.2f}%"],
            ["Five newest predicted from the five oldest", f"{st['fwd5_mean']:.2f}%", f"{sv['fwd5_mean']:.2f}%"],
        ],
    )
    open_tbl = _table(
        ["Open-weight ground truth, one lab held out at a time", "v1 ranking score", "v2 as published", "v2 with the mix chosen inside each fold"],
        [
            ["Elie Bakouch's BPB, 14 models, 7 labs", f"{v1m['elie_lolo']:.2f}%", f"{h['fixed']['elie14']:.2f}%", f"{nest_e['lolo_mean']:.2f}%"],
            ["Our full-document BPB, 12 models, 6 labs", f"{v1m['tinker_lolo']:.2f}%", f"{h['fixed']['open12']:.2f}%", f"{nest_t['lolo_mean']:.2f}%"],
        ],
    )
    blind_tbl = _table(
        ["Held-out model", "Predicted BPB", "Measured BPB", "Error", "Inside 95% interval"],
        [[r["name"] + ("" if r["in_range"] else " (weaker than any calibration model)"), f"{r['predicted']:.3f}", f"{r['measured']:.3f}", _signed(r["err_pct"]),
          "yes" if r["in_interval"] else "no"] for r in sorted(scored, key=lambda r: abs(r["err_pct"]))],
        right={1, 2, 3},
    )
    same_tbl = _table(
        ["Pair", "How the shared base is known", "Fill-in-the-blank", "Ranked first", "Gap in v2 estimate"],
        [[f"{p['reference']} / {p['variant']}", p["basis"], f"{p['cloze_ref']:.1f}% / {p['cloze_var']:.1f}%", f"{p['top1_ref']:.1f}% / {p['top1_var']:.1f}%",
          _signed(p["dual"], 2)] for p in x["same_base"]],
        right={2, 3, 4},
    )
    mix_names = {"Dual-T1": "**Fill-in-the-blank + ranked first (v2)**", "Triad": "Fill-in-the-blank + ranking score + ranked first", "Dual-AUC": "Fill-in-the-blank + ranking score",
                 "Cloze": "Fill-in-the-blank alone", "Top-1": "Ranked first alone", "v1 AUC": "Ranking score alone (v1)"}
    mix_tbl = _table(
        ["Score built from the two tests", "OpenAI, each held out", "OpenAI, two strongest", "Elie, lab held out", "Ours, lab held out", "Held-out, in range", "Held-out, all seven"],
        [[mix_names[k], f"{mx[k]['oai_loo']:.2f}%", f"{mx[k]['oai_up2']:.2f}%", f"{mx[k]['elie_lolo']:.2f}%", f"{mx[k]['tinker_lolo']:.2f}%",
          f"{mx[k]['blind_in_range']:.2f}%", f"{mx[k]['blind_all']:.2f}%"] for k in ("Dual-T1", "Triad", "Dual-AUC", "Cloze", "Top-1", "v1 AUC")],
    )
    ext_cols = ["ANPI v2", "ANPI v1"] + list(EXTERNAL)
    v2c = {
        "oai_r": f"{live['oai_r']:+.3f} / {live['oai_rho']:+.3f}", "loo": f"{st['loo_mean']:.2f}% ({st['loo_max']:.1f}%)",
        "loo11": f"{x['oai11']['Dual-T1']['loo']:.2f}% ({x['oai11']['Dual-T1']['max']:.1f}%)", "up2": f"{st['up2_mean']:.2f}%", "o3": f"{abs(o3['dual']):.2f}%",
        "elie": f"{h['fixed']['elie14']:.2f}%",
        "reasoning": "none", "top": f"{f52['acc_ci']:.1f}% / {f52['v1_top1']:.1f}%",
        "cost": f"${1 + t['cloze_cost_top12_usd'][0]:.0f} to ${3 + t['cloze_cost_top12_usd'][1]:.0f}",
    }
    v1c = {
        "oai_r": f"{v1m['oai_r']:+.3f} / {v1m['oai_rho']:+.3f}", "loo": f"{sv['loo_mean']:.2f}% ({sv['loo_max']:.1f}%)",
        "loo11": f"{x['oai11']['v1 AUC']['loo']:.2f}% ({x['oai11']['v1 AUC']['max']:.1f}%)", "up2": f"{sv['up2_mean']:.2f}%", "o3": f"{abs(o3['v1']):.2f}%",
        "elie": f"{v1m['elie_lolo']:.2f}%", "reasoning": "none",
        "top": f"{f52['v1_top1']:.1f}%", "cost": V1_RANKING_COST,
    }
    ext_rows = [
        ("OpenAI's ten values: Pearson / Spearman correlation", "oai_r"), ("OpenAI, each held out (worst case)", "loo"),
        ("OpenAI with o3 as an eleventh value, each held out", "loo11"), ("OpenAI, two strongest predicted from the rest", "up2"),
        ("o3 against GPT-4.1, which share a base", "o3"), ("Elie's open-weight BPB, lab held out", "elie"),
        ("Score change when reasoning is allowed", "reasoning"), ("Raw score of the strongest model", "top"), ("Cost per frontier model", "cost"),
    ]
    ext_tbl = _table(["Test"] + ext_cols, [[lbl, v2c[k], v1c[k]] + [EXTERNAL[e][k] for e in EXTERNAL] for lbl, k in ext_rows])
    ab_tbl = _table(
        ["Protocol", "Tested on", "Documents", "Native", "With protocol", "Difference (95% interval)"],
        [[p, mod, str(n), f"{a:.1f}%", f"{b:.1f}%", f"{'+' if d >= 0 else '−'}{abs(d):.1f} ± {ci:.1f} points"] for p, mod, n, a, b, d, ci in PROTOCOL_AB],
        right={2, 3, 4, 5},
    )
    top_tbl = _table(
        ["#", "Model", "Lab", "Estimate", "95% interval", "Blanks filled", "Ranked first", "Blanks alone", "Ranking alone"],
        [[str(r["rank"]), r["name"], r["lab"], f"{r['dual_oai_est']:.3f}", f"{r['interval'][0]:.3f} to {r['interval'][1]:.3f}", f"{r['acc_ci']:.1f}%", f"{r['v1_top1']:.1f}%",
          f"{axis[r['name']]['cloze_only']:.3f}", f"{axis[r['name']]['top1_only']:.3f}"] for r in top]
        + [[str(kimi["rank"]), kimi["name"] + " (strongest open-weight)", kimi["lab"], f"{kimi['dual_oai_est']:.3f}", f"{kimi['interval'][0]:.3f} to {kimi['interval'][1]:.3f}",
            f"{kimi['acc_ci']:.1f}%", f"{kimi['v1_top1']:.1f}%", "", ""]],
        right={0, 3, 4, 5, 6, 7, 8},
    )
    pair_tbl = _table(
        ["Comparison", "Same lab", "Gap", "Sampling SD of the gap", "Chance the first is ahead, sampling noise only"],
        [[f"{p['a']} over {p['b']}", "yes" if p["same_lab"] else "no", f"{p['gap_pct']:.2f}%", f"{p['paired_sd_pct']:.2f}%", "over 99%" if p["p_a_better"] > 99 else f"{p['p_a_better']:.0f}%"] for p in x["frontier_pairs"]],
        right={2, 3, 4},
    )
    gap_lab = x["axis_gap_by_lab"]
    wbgap = wb["top1_gap_by_lab"]
    wbgap_lo, wbgap_hi = min(wbgap.items(), key=lambda kv: kv[1]["mean_points"]), max(wbgap.items(), key=lambda kv: kv[1]["mean_points"])
    lb_e, lb_t = x["lab_bias"]["elie14"], x["lab_bias"]["tinker12"]
    curve = {c["items"]: c for c in wb["curve"]}

    return f"""# Measuring Pretraining Perplexity Through a Black Box

**Leaderboard:** [anpaure.github.io/pretraining-index]({SITE}/) · **Code and raw traces:** [github.com/anpaure/pretraining-index]({REPO}) · Technical report for ANPI v2, December 2, 2026

## Summary

OpenAI has published base-model log-perplexity for ten of its models and argued that it is the cleanest single measure of pretraining progress. No other lab publishes it, and frontier APIs do not expose the token probabilities needed to measure it. The Anpaure Pretraining Index (ANPI) estimates it from behaviour alone. Each model takes two text-prediction tests with reasoning switched off, and its combined score is placed on OpenAI's published scale, where lower is better.

This report describes version 2 of the method, how accurate it is, what limits that accuracy, and how it compares with other proxies.

- **Coverage.** {t['n_models']} models from {t['n_labs']} labs ({t['n_closed']} closed, {t['n_open']} open-weight). No scored response contains reasoning tokens.
- **OpenAI models.** With each published value held out in turn, the estimate is off by {st['loo_mean']:.2f}% on average and {st['loo_max']:.2f}% at worst. Predicting the two strongest models from the other eight gives {st['up2_mean']:.2f}%.
- **Other labs.** On open-weight models whose perplexity can be measured directly, holding out one lab at a time gives {h['fixed']['elie14']:.1f}% to {h['fixed']['open12']:.1f}% for the published metric, and {nest_e['lolo_mean']:.1f}% to {nest_t['lolo_mean']:.1f}% when the choice of metric is also made without the held-out lab.
- **Held-out test.** Seven open-weight models were measured after the method was frozen. The error is {bl['mean_abs_in_range']:.1f}% for the {_word(bl['n_in_range'])} inside the calibrated range and {bl['mean_abs_all']:.1f}% overall, because the two smallest were under-predicted by {abs(small[1]['err_pct']):.0f}% and {abs(small[0]['err_pct']):.0f}%.
- **Error bars.** 95% intervals are about ±{h['interval_pct']['within_openai']:.1f}% for OpenAI models and ±{h['interval_pct']['cross_lab']:.1f}% for other labs.
- **What this resolves.** Differences of about 1% within one lab are reliable. Across labs the top of the ranking is not settled: Claude Fable 5.2 is first on both tests, narrowly on ranking, but its {lead:.1f}% lead is inside the cross-lab interval, and Gemini 4 Carbon, GPT-6.2 Astra and Gemini 4 Argon are within {pack:.1f}% of each other.
- **Against other proxies.** Public exam and knowledge benchmarks miss OpenAI's published values by about 3% to 4% under the same hold-out test (Section 4).

## 1. Why a proxy is needed

Teacher-forced bits per byte (BPB) is straightforward to measure on open weights; [Elie Bakouch's Pre-training Index](https://eliebak.com/pretraining-index) does it for 27 open models. It cannot be measured on closed frontier models, for two reasons.

1. **No access.** Anthropic and Google return no token probabilities on frontier endpoints, and OpenAI no longer returns prompt-token probabilities on chat endpoints.
2. **Post-training distorts what is returned.** Where next-token probabilities are available, RL and reasoning post-training sharpen them. In our early logprob trials (`pplx_protocol_a/`), raw next-token loss on RL-tuned endpoints correlated at r = −0.14 with published pretraining quality.

Exam-style proxies avoid the access problem but have their own:

- **Saturation.** Claude Fable 5.2 already scores 90.4% on Mercor's six-exam average and 94.0% on SimpleQA-Verified.
- **Reasoning leaks in.** Run at the lowest available reasoning setting, o3 scores 21 points above GPT-4.1 on Mercor's average, although OpenAI reports the same base for both.
- **Within-lab trends flatter everything.** Inside one lab almost every capability improves over time, so a high correlation with OpenAI's values does not show that a benchmark tracks pretraining rather than the calendar. Section 4.3 gives an example.

## 2. Method

### 2.1 Two tests

**Fill in the blank.** 500 documents published in November 2026, 100 from each of five domains: code, essays, news, papers and reference. Ten words are removed from each and the model returns ten words. Blanks were chosen to be hard but guessable, using the surprisal of a small open base model (Qwen3.5-9B-Base). In prose they are lowercase words that occur only once in the excerpt, which rules out proper nouns and copying. An answer counts only if it matches the original word exactly, ignoring case. Accuracy is pooled within each domain and the five domains are averaged. In code, a blank is not scored if its answer also appears elsewhere in the passage, which leaves {m['total_blanks_per_model']:,} scored blanks.

**Pick the continuation.** 954 passages from 908 source documents, also from November 2026 and the same five domains. Each is shown with eight candidate continuations: the real one and seven written by a mid-sized open model (Mistral Small 24B). The model ranks all eight. Version 2 uses only how often the real continuation is ranked first; version 1 used the whole ranking.

Both tests use text from November 2026, chosen to postdate the training data of the models tested, and neither poses a question that reasoning could solve.

### 2.2 Reasoning off

Every request disables reasoning, and a response that reports any reasoning tokens is not scored. The index rests on {t['cloze_docs_scored']:,} scored fill-in-the-blank responses ({t['cloze_blanks_scored']:,} blanks) and {t['ranking_items_scored']:,} scored rankings. {_word(n_special, cap=True)} models on closed APIs or hosted endpoints cannot disable reasoning through a normal request and needed a special protocol: structured output, a prefilled answer, a forced tool turn, few-shot examples or a raw completion template. Section 6 covers what is known about their side effects.

### 2.3 One score, one scale

For each model, let c = ln(1 − blank accuracy) and r = −Φ⁻¹(share ranked first), where Φ⁻¹ is the inverse normal distribution function. Each is standardized using the mean and standard deviation of a fixed set of 29 reference models (OpenAI's ten and 19 open-weight models), and the two are averaged into one score x. The reference set is frozen so that adding a model never moves another model's score.

A straight line maps the score onto the scale: ln(estimate) = a + b·x, fitted by least squares to OpenAI's ten published values, with a = {str(round(t['oai_fit']['a'], 4)).replace('-', '−')} and b = {t['oai_fit']['b']:.4f}. Every model, including the ten anchors, is ranked on this fitted estimate.

### 2.4 Error bars

For OpenAI models the interval is the fit's own 95% prediction interval. For other labs that is too narrow, because the fit knows nothing about differences between labs. We add a cross-lab term: the root-mean-square miss over every lab-held-out prediction on open-weight models inside the calibrated range ({h['sigma_x_n']} of them, Section 3), expressed in units of x and carried through the OpenAI slope. The result is about ±{h['interval_pct']['within_openai']:.1f}% for OpenAI models and ±{h['interval_pct']['cross_lab']:.1f}% for other labs. This assumes closed frontier models scatter around the line as open-weight models do, which cannot be checked without published values.

## 3. Validation

### 3.1 OpenAI's published values

The score correlates with the log of OpenAI's ten published values at r = {live['oai_r']:+.3f} (Spearman {live['oai_rho']:+.3f}).

{oai_tbl}

{cover} The last row is the exception to the pattern: a line fitted to the five oldest models, which sit close together, cannot be extended across the whole range, and misses the newest model by {abs(st['fwd5_signed'][-1]):.1f}%.

### 3.2 Open-weight models, with a whole lab held out

Two sets of open-weight models have measured BPB: Elie Bakouch's (his corpus) and ours (exact BPB on our own 1,000-document corpus, measured through Tinker). For each, the score is refitted to that set's BPB with one lab left out, and the left-out lab's models are predicted.

{open_tbl}

The middle column is optimistic. The v2 score was chosen from six candidates (Section 4.1) using these same models, so its error here is partly a result of that choice. The right-hand column repeats the test with the choice made inside each fold, without the held-out lab. It picks the published v2 score in {picks.count('Dual-T1')} of {len(picks)} folds. Fitting both sets jointly (19 models, 8 labs) gives {m['joint19']['dual_t1']['joint_lolo']:.2f}% for v2 as published, against {m['joint19']['v1']['joint_lolo']:.2f}% for v1.

### 3.3 Held-out models

After the method and its calibration were frozen, we measured BPB directly for more open-weight models and compared it with what the frozen fit predicted from their black-box scores.

{blind_tbl}

The {_word(bl['n_in_range'])} models inside the range of the calibration set average {bl['mean_abs_in_range']:.2f}%, in line with Section 3.2. The method was too optimistic about every Qwen model below the largest, and the two smallest fall outside their interval. Small models should be read with more caution than the intervals suggest. An eighth model, {collapse['name']}, is not scored: its measured BPB is {collapse['measured']:.2f} against a prediction of {collapse['predicted']:.2f}, because the served weights no longer assign sensible probabilities to raw text (Section 5.4).

### 3.4 Models that share a base

If the score tracks the base model, two served models built on one base should get the same estimate.

{same_tbl}

A positive gap means the second model of the pair is estimated weaker. The two pairs with identical published values agree to within {live['same_base_published']:.2f}% on average. GPT-5.3 Codex matches GPT-5.4 almost exactly. The two Codex models that had to be forced out of reasoning sit {abs(sb[('GPT-5.2', 'GPT-5.2 Codex')]['dual']):.1f}% and {abs(sb[('GPT-5.1', 'GPT-5.1 Codex')]['dual']):.1f}% above their siblings; Section 6 discusses why that cannot be attributed cleanly.

## 4. Comparison with other methods

### 4.1 Other ways to combine the same two tests

Six scores can be built from the two tests. All were evaluated on identical data.

{mix_tbl}

Three things follow. Every score that includes fill-in-the-blank beats both ranking-only scores on the held-out models, by at least {min(mx[k]['blind_all'] for k in ('Top-1', 'v1 AUC')) - max(mx[k]['blind_all'] for k in ('Dual-T1', 'Triad', 'Dual-AUC', 'Cloze')):.1f} points. Among the scores that include it, the differences are smaller than the noise in sets of 7 to 14 models, and no score wins throughout: {winners}. And the v2 score was selected for its lab-held-out error on Elie's set and the joint fit, so those figures flatter it, which is why Section 3.2 also reports the nested figure.

### 4.2 Public benchmarks as proxies

The same tests applied to three public proxies. The ANPI columns are computed from this repository. The other three were computed on November 27, 2026 from each benchmark's public results; their per-model tables are not in this repository and were not recomputed for this report.

{ext_tbl}

Notes on the rows. The Elie figure for v2 is for the published score; with the choice of score nested it is {nest_e['lolo_mean']:.2f}% (Section 3.2). Correlation with Elie's BPB is r = {m['elie14']['dual_t1']['r']:+.3f} for v2, {m['elie14']['v1']['r']:+.3f} for v1 and +0.858 for AA-Omniscience, which shares 13 models with Elie's set; SimpleQA-Verified shares only 6. Reasoning cannot change an ANPI score because responses with reasoning tokens are not scored. The strongest model is Claude Fable 5.2 on every proxy; for v2 the two figures are blanks filled and share ranked first. ANPI costs are API spend for one frontier model: {V1_RANKING_COST} for the ranking test, plus ${t['cloze_cost_top12_usd'][0]:.2f} to ${t['cloze_cost_top12_usd'][1]:.2f} for fill-in-the-blank in v2.

Within OpenAI, v2 and v1 are close and both are roughly three to four times tighter than the exam proxies. The gain from v1 to v2 is across labs and at the top of the range.

### 4.3 Fitting a blend of public benchmarks to OpenAI's values

A tempting shortcut is to take a large table of public benchmark results and solve for the blend that best matches OpenAI's published values. We tried this on November 25, 2026 with Epoch AI's public benchmark data (eight benchmarks covering all eleven OpenAI models and seven to ten of Elie's). These figures are also carried over from that analysis.

- **The winner did not transfer.** The best subset of up to three benchmarks was ARC-AGI-2 alone, at r = +0.981 on OpenAI's models. Against Elie's measured BPB across labs it fell to r = +0.088. Chess puzzles and a mock olympiad went negative.
- **Small samples reward search.** With eleven targets, searching 25 columns of pure noise for the best three-column blend produced r = +0.81 on average.
- **What did transfer** were the two knowledge-heavy benchmarks, SimpleQA-Verified (r = +0.845 on Elie's models) and LMCA (r = +0.868).

This is the reason every ANPI design choice is tested with a lab held out, and the reason Section 3.2 reports the nested figure.

## 5. What limits the accuracy

### 5.1 Sampling noise is small

Resampling documents and ranking items, and refitting the line each time, moves a frontier model's estimate by {min(samp.values()):.2f}% to {max(samp.values()):.2f}% (one standard deviation). The gap between two models has a sampling standard deviation of about {min(p['paired_sd_pct'] for p in x['frontier_pairs']):.1f}% to {max(p['paired_sd_pct'] for p in x['frontier_pairs']):.1f}%. More documents would not change the picture much.

### 5.2 Labs differ in ways the score cannot see

- **Open-weight residuals cluster by lab.** After fitting, the average miss per lab has a standard deviation of {lb_e['lab_mean_sd_pct']:.1f}% on Elie's set and {lb_t['lab_mean_sd_pct']:.1f}% on ours.
- **The two tests disagree by lab at the top.** Each test alone can be mapped onto OpenAI's scale. For models with an estimate below 0.84, the ranking test alone gives an estimate {abs(gap_lab['Google']['mean_gap_pct']):.1f}% lower than blanks alone for Google's models and {abs(gap_lab['Anthropic']['mean_gap_pct']):.1f}% lower for Anthropic's, while for OpenAI's own models the two agree to within {abs(gap_lab['OpenAI']['mean_gap_pct']):.1f}%. On blanks alone GPT-6.2 Astra ({axis['GPT-6.2 Astra']['cloze_only']:.3f}) is ahead of Gemini 4 Carbon ({axis['Gemini 4 Carbon']['cloze_only']:.3f}); on ranking alone Carbon ({axis['Gemini 4 Carbon']['top1_only']:.3f}) is ahead of Astra ({axis['GPT-6.2 Astra']['top1_only']:.3f}). The average of the two calls it a tie.
- **Models differ in how fully they express what they know.** For {wb['n_both']} open-weight models we can score the ranking items from the model's own probabilities and compare with its black-box answers. The white-box share ranked first is higher by {wbgap_lo[1]['mean_points']:.1f} points for {wbgap_lo[0]} and {wbgap_hi[1]['mean_points']:.1f} points for {wbgap_hi[0]}. That loss cannot be measured for a closed model.

### 5.3 The test items set a floor

Using {wb['n_models']} open-weight models, we asked how well corpus BPB can be predicted from a perfect reading of the 954 ranking items, with each model held out in turn.

- From the exact probability each model gives the real continuation: {curve[wb['n_items']]['graded_pct']:.2f}%. Repeating this on random subsets of 60 to 954 items and extrapolating, the error levels off at {wb['floor']['graded_pct']:.2f}%.
- From whether the real continuation is ranked first, read from the model's probabilities: {curve[wb['n_items']]['top1_pct']:.2f}%, levelling off at {wb['floor']['top1_pct']:.2f}%.
- From the black-box share ranked first plus fill-in-the-blank: {wb['loo_blackbox_top1_plus_cloze']:.2f}%. Replacing the black-box share with the white-box one gives {wb['loo_whitebox_top1_plus_cloze']:.2f}%.

So more items would not help, and perfect access to the ranking signal would recover about {wb['loo_blackbox_top1_plus_cloze'] - wb['loo_whitebox_top1_plus_cloze']:.1f} points. The remaining two percent or so is a mismatch between what the tests probe and what BPB is: the tests use hard spans totalling {wb['gold_bytes'] / 1000:.0f} kilobytes, while corpus BPB is dominated by ordinary tokens across 2.6 megabytes. These are leave-one-out figures on a small pooled set, so the exact values are approximate.

### 5.4 The tests see the served model, not the base

- **One direct measurement.** Tinker hosts both {h['base_pair']['base']} and its post-trained version. Post-training made raw-text BPB {h['base_pair']['bpb_tax_pct']:.1f}% worse while the white-box share ranked first barely moved ({h['base_pair']['wb_top1_base']:.1f}% to {h['base_pair']['wb_top1_served']:.1f}%). One pair is not a rule, but it supports ranking as the more stable signal.
- **Some served weights break on raw text.** gpt-oss-120b and gpt-oss-20b measure {gss[0]['anpi_bpb']:.2f} and {gss[1]['anpi_bpb']:.2f} BPB, and {collapse['name']} {collapse['measured']:.2f}, while their black-box scores look ordinary. For these models it is the white-box number that is unusable.
- **Two open-weight rulers are not the same thing as OpenAI's.** OpenAI's ten values are for base models. The open-weight BPB we measure is mostly on post-trained weights.

## 6. Reasoning-off protocols and what they cost

Where a model can run natively without reasoning, we compared that run with the special protocol on the same documents.

{ab_tbl}

None of the four differences is distinguishable from zero, but each interval is about two points wide, so an effect of a point or so cannot be excluded. This table was measured once, with all 5,000 blanks scored, and the responses were not archived, so it cannot be rebuilt from the repository.

The check also cannot be run on the models that matter most, the ones that always reason. Three of those have a sibling to compare with: o3, GPT-5.1 Codex and GPT-5.2 Codex fill {min(drops):.1f} to {max(drops):.1f} points fewer blanks than GPT-4.1, GPT-5.1 and GPT-5.2. In all three the drop on code blanks is larger than on prose, which does not fit the idea that coding-focused post-training cost them prose knowledge. Whether the cause is the protocol or the models being weaker without reasoning, the estimate for these three is best read as a floor on their base, and the leaderboard marks them that way.

## 7. Results at the top

{top_tbl}

The last two columns show the estimate each test would give alone. Where they differ by more than the interval's half-width, the position depends on which test is trusted.

{pair_tbl}

The last column answers a narrow question: if the only uncertainty were the sample of documents and items, how often would the first model stay ahead. Within a lab that is the relevant question, and the within-lab gaps shown are settled. Across labs the larger uncertainty is the lab offset in Section 5.2, which this column ignores. Claude Fable 5.2 is first on each test taken alone ({axis['Claude Fable 5.2']['cloze_only']:.3f} on blanks, and {axis['Claude Fable 5.2']['top1_only']:.3f} against {axis['Gemini 4 Carbon']['top1_only']:.3f} for Gemini 4 Carbon on ranking), which makes its first place the most robust cross-lab statement in the table, but the lead is still smaller than the ±{h['interval_pct']['cross_lab']:.1f}% interval.

## 8. Limitations

- **No ground truth for closed models outside OpenAI.** The cross-lab interval is borrowed from open-weight models that are weaker than the frontier.
- **Small models are under-predicted.** The two smallest held-out models missed by {abs(small[1]['err_pct']):.0f}% and {abs(small[0]['err_pct']):.0f}%, outside their intervals.
- **The score was chosen on the validation data.** The nested figures in Section 3.2 are the honest ones; the published-metric figures are best cases.
- **Served model, not base model.** Post-training can lower the score, and three always-reasoning models are marked as floors.
- **Carried-over and unarchived figures.** The external benchmark columns in Section 4 and the protocol checks in Section 6 cannot be rebuilt from this repository.
- **One month of English text.** All documents are from November 2026 in five domains.
- **Audit coverage.** The v1 audit script's per-model sections read a runner summary that lists 105 of the 116 models with ranking traces. The answer-pattern tests cover all of them; one of the eleven, GPT-4.1 Nano, puts the same option last in 65% of its rankings, which lowers its v1 ranking score but not the share ranked first that v2 uses.

## 9. Reproduce

Everything except the figures listed under Limitations rebuilds from saved traces at no API cost.

```bash
git clone https://github.com/anpaure/pretraining-index.git
cd pretraining-index
python3 -m anpi_v2.analyze_v2          # score saved responses under the official rule
python3 -m anpi_v2.build_v2_page       # calibration, intervals, held-out test, leaderboard page
python3 -m anpi_v2.writeup_numbers     # mix comparison, frontier noise, white-box floor
python3 -m anpi_v2.build_writeup       # this report
python3 -m anpi_v2.audit_v2            # trace replay, scoring mask, calibration, secret scan
python3 -m unittest discover -s tests
```

## Earlier version

Version 1 used the ranking test alone, scored by the whole ranking. Its analysis, including the derivation of the ranking score and the variance decomposition, is kept unchanged in [WRITEUP_V1.md]({REPO}/blob/main/WRITEUP_V1.md), and its leaderboard at [v1.html]({SITE}/v1.html).
"""


# ---------------------------------------------------------------------------------------------
# Minimal Markdown -> HTML for the subset used above
# ---------------------------------------------------------------------------------------------

def _inline(text: str) -> str:
    codes: list[str] = []

    def stash(mo: re.Match) -> str:
        codes.append(f"<code>{html.escape(mo.group(1), quote=False)}</code>")
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda mo: f'<a href="{mo.group(2)}">{mo.group(1)}</a>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"\x00(\d+)\x00", lambda mo: codes[int(mo.group(1))], text)


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def markdown_to_html(md: str) -> str:
    out: list[str] = []
    lines = md.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
        elif ln.startswith("```"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            out.append("<pre><code>" + html.escape("\n".join(lines[i + 1:j]), quote=False) + "</code></pre>")
            i = j + 1
        elif ln.startswith("#"):
            level = len(ln) - len(ln.lstrip("#"))
            out.append(f"<h{level}>{_inline(ln[level:].strip())}</h{level}>")
            i += 1
        elif ln.startswith("|"):
            head, align = _cells(ln), [c.endswith(":") for c in _cells(lines[i + 1])]
            j = i + 2
            body = []
            while j < len(lines) and lines[j].startswith("|"):
                tds = "".join(f'<td class="{"num" if align[k] else "lbl"}">{_inline(c)}</td>' for k, c in enumerate(_cells(lines[j])))
                body.append(f"<tr>{tds}</tr>")
                j += 1
            ths = "".join(("<th class='num'>" if align[k] else "<th>") + _inline(c) + "</th>" for k, c in enumerate(head))
            out.append(f'<div class="tbl-wrap"><table><thead><tr>{ths}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')
            i = j
        elif re.match(r"(- |\d+\. )", ln):
            tag = "ul" if ln.startswith("- ") else "ol"
            items = []
            while i < len(lines) and re.match(r"(- |\d+\. )", lines[i]):
                items.append(f"<li>{_inline(re.sub(r'^(- |\d+\. )', '', lines[i]))}</li>")
                i += 1
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
        else:
            j = i
            while j < len(lines) and lines[j].strip() and not re.match(r"(#|\||```|- |\d+\. )", lines[j]):
                j += 1
            out.append(f"<p>{_inline(' '.join(lines[i:j]))}</p>")
            i = j
    return "\n".join(out)


_SHELL_HEAD = r'''<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Measuring Pretraining Perplexity Through a Black Box — Anpaure Pretraining Index (ANPI)</title>
<script src="./theme.js?v=2"></script>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,500;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet" />
<style>
  :root {
    --ground: #f6f6f4;
    --surface: #ffffff;
    --subtle: #f0f0ed;
    --row-hover: rgba(0, 0, 0, .03);
    --ink: #141413;
    --ink-2: #4a4a46;
    --faint: #7d7c77;
    --line: #dfdfda;
    --line-strong: #c8c8c1;
    --accent: #c45130;
    --serif: "EB Garamond", "Iowan Old Style", "New York", "Charter", Georgia, serif;
    --sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
    --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
    --grain: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.95' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.032'/%3E%3C/svg%3E");
    color-scheme: light;
  }
  :root[data-theme="dark"] {
    --ground: #131312;
    --surface: #181817;
    --subtle: #1f1f1d;
    --row-hover: rgba(255, 255, 255, .04);
    --ink: #f1f1ee;
    --ink-2: #b0b0aa;
    --faint: #7b7b75;
    --line: #282825;
    --line-strong: #3c3c38;
    --accent: #e06b47;
    --grain: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.95' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.045'/%3E%3C/svg%3E");
    color-scheme: dark;
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0; min-height: 100vh; overflow-x: clip;
    background-color: var(--ground); background-image: var(--grain);
    color: var(--ink); font: 15.5px/1.68 var(--sans);
    -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility;
  }
  a { color: inherit; text-decoration: none; border-bottom: 1px solid var(--line-strong); transition: border-color 0.15s; }
  a:hover { border-color: var(--ink); }
  .nav {
    position: sticky; top: 0; z-index: 50; height: 56px;
    background: color-mix(in srgb, var(--ground) 86%, transparent);
    -webkit-backdrop-filter: saturate(1.4) blur(12px); backdrop-filter: saturate(1.4) blur(12px);
    border-bottom: 1px solid var(--line);
  }
  .nav-inner {
    max-width: 860px; height: 100%; margin: 0 auto; padding: 0 clamp(14px, 3vw, 32px);
    display: flex; align-items: center; gap: 14px;
  }
  .wordmark { font: 500 19px/1 var(--serif); border: 0; white-space: nowrap; }
  .nav-links { display: flex; gap: 4px; }
  .nav-links a { font-size: 13px; color: var(--ink-2); padding: 5px 9px; border-radius: 7px; border: 0; white-space: nowrap; }
  .nav-links a:hover, .nav-links a.active { color: var(--ink); background: var(--row-hover); }
  .nav-r { margin-left: auto; display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
  .upd { font: 400 11.5px/1 var(--mono); color: var(--faint); white-space: nowrap; }
  .theme-btn {
    width: 30px; height: 30px; border: 0; border-radius: 7px; background: transparent; color: var(--ink-2);
    display: inline-flex; align-items: center; justify-content: center; cursor: pointer;
  }
  .theme-btn:hover { background: var(--row-hover); color: var(--ink); }

  article { max-width: 860px; margin: 0 auto; padding: 48px clamp(16px, 3vw, 32px) 92px; }
  .kicker { font: 500 11px/1 var(--mono); text-transform: uppercase; letter-spacing: 0.09em; color: var(--faint); margin-bottom: 12px; }
  h1 { font: 400 clamp(32px, 5vw, 50px)/1.07 var(--serif); letter-spacing: -0.02em; margin: 0 0 16px; }
  .subtitle { font: 400 17px/1.55 var(--sans); color: var(--ink-2); margin: 0 0 22px; }
  .meta-bar {
    display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center;
    border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
    padding: 12px 0; margin-bottom: 36px; font: 400 12.5px/1.3 var(--mono); color: var(--faint);
  }
  h2 { font: 400 30px/1.18 var(--serif); letter-spacing: -0.015em; margin: 46px 0 12px; padding-top: 18px; border-top: 1px solid var(--line); }
  h3 { font: 500 20px/1.25 var(--serif); margin: 28px 0 8px; }
  p { margin: 0 0 16px; color: var(--ink-2); }
  p strong, li strong { color: var(--ink); font-weight: 500; }
  ul, ol { margin: 0 0 18px; padding-left: 22px; color: var(--ink-2); }
  li { margin-bottom: 8px; }
  code { font: 400 12.5px/1.3 var(--mono); background: var(--subtle); padding: 1.5px 5px; border-radius: 4px; color: var(--ink); overflow-wrap: anywhere; }
  pre {
    background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
    padding: 16px 18px; overflow-x: auto; font: 400 12.5px/1.55 var(--mono); margin: 18px 0 22px;
  }
  pre code { background: none; padding: 0; }
  .eq {
    background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
    padding: 14px 18px; margin: 18px 0 22px; text-align: center;
    font: 400 17px/1.5 var(--serif); font-style: italic; color: var(--ink);
  }
  .callout {
    border-left: 2.5px solid var(--accent); background: var(--surface);
    padding: 14px 18px; border-radius: 0 10px 10px 0; margin: 22px 0;
    font-size: 14.5px; color: var(--ink-2);
  }
  .callout strong { color: var(--ink); }

  .tbl-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; margin: 20px 0 26px; background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 10px 14px; }
  table { width: 100%; border-collapse: collapse; font: 400 12.5px/1.42 var(--mono); font-variant-numeric: tabular-nums; }
  th {
    text-align: left; padding: 9px 8px; font: 500 10.5px/1.2 var(--mono);
    letter-spacing: 0.06em; text-transform: uppercase; color: var(--faint);
    border-bottom: 1px solid var(--line-strong); white-space: nowrap;
  }
  td { padding: 9px 8px; border-bottom: 1px solid var(--line); vertical-align: middle; color: var(--ink-2); white-space: nowrap; }
  tr:last-child td { border-bottom: 0; }
  tbody tr:hover { background: var(--row-hover); }
  td.num, th.num { text-align: right; }
  td.lbl { font: 400 14px/1.3 var(--sans); color: var(--ink); white-space: normal; min-width: 150px; }
  td b { color: var(--ink); font-weight: 600; }
  .win { color: #15803d; font-weight: 600; }
  .bad { color: #b84438; font-weight: 500; }
  :root[data-theme="dark"] .win { color: #4ade80; }
  :root[data-theme="dark"] .bad { color: #ef786b; }
  .dim { color: var(--faint); font-size: 11.5px; }

  footer {
    max-width: 860px; margin: 0 auto; padding: 20px clamp(16px, 3vw, 32px) 54px;
    border-top: 1px solid var(--line); font: 400 12px/1.6 var(--mono); color: var(--faint);
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px;
  }
  @media (max-width: 680px) {
    .upd { display: none; }
    .nav-inner { gap: 8px; }
    .wordmark { font-size: 15.5px; }
    .nav-links { gap: 2px; }
    .nav-links a { font-size: 12px; padding: 4px 6px; }
    .nav-links a.active, .nav-links a.gh-nav { display: none; }
    article { padding-top: 32px; }
    h2 { font-size: 25px; }
  }
  th { white-space: normal; vertical-align: bottom; }
  td.lbl { min-width: 110px; }
  h3 { scroll-margin-top: 70px; }
</style>
</head>
<body>
<nav class="nav">
  <div class="nav-inner">
    <a href="./index.html" class="wordmark">Anpaure Pretraining Index</a>
    <div class="nav-links">
      <a href="./index.html">Leaderboard</a>
      <a href="./writeup.html" class="active">Writeup</a>
      <a href="https://github.com/anpaure/pretraining-index" target="_blank" rel="noopener" class="gh-nav">GitHub</a>
    </div>
    <div class="nav-r">
      <span class="upd">2 Dec 2026</span>
      <button class="theme-btn" id="themeBtn" title="Toggle theme" aria-label="Toggle theme">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
          <circle cx="12" cy="12" r="9"/><path d="M12 3a9 9 0 0 0 0 18z" fill="currentColor" stroke="none"/>
        </svg>
      </button>
    </div>
  </div>
</nav>

<article>
'''

_SHELL_FOOT = r'''</article>

<footer>
  <div>Anpaure Pretraining Index (ANPI) v2 &middot; <a href="./index.html">Leaderboard</a> &middot; <a href="https://github.com/anpaure/pretraining-index" target="_blank" rel="noopener">GitHub</a></div>
  <div><a href="https://github.com/anpaure/pretraining-index/blob/main/WRITEUP.md" target="_blank" rel="noopener">Markdown source (WRITEUP.md)</a></div>
</footer>

</body>
</html>
'''


def render_html(md: str) -> str:
    body = markdown_to_html(md).replace(f'href="{SITE}/', 'href="./')  # relative links keep the theme and work offline
    title, rest = body.split("\n", 1)
    return _SHELL_HEAD + '  <div class="kicker">Technical report &middot; ANPI v2 &middot; December 2, 2026</div>\n  ' + title + "\n" + rest + "\n" + _SHELL_FOOT


def main() -> None:
    md = render_markdown()
    OUT_MD.write_text(md, encoding="utf-8")
    OUT_HTML.write_text(render_html(md), encoding="utf-8")
    print(f"Wrote {OUT_MD.name} ({len(md.split()):,} words) and docs/{OUT_HTML.name} ({OUT_HTML.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
