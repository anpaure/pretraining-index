# Measuring Pretraining Perplexity Through a Black Box

**Leaderboard:** [anpaure.github.io/pretraining-index](https://anpaure.github.io/pretraining-index/) · **Code and raw traces:** [github.com/anpaure/pretraining-index](https://github.com/anpaure/pretraining-index) · Technical report for ANPI v2, updated December 11, 2026

## Summary

OpenAI has published base-model log-perplexity for ten of its models and argued that it is the cleanest single measure of pretraining progress. Anthropic has also published pretraining loss on its own codebase for eleven matched releases. Frontier APIs generally omit the token probabilities needed to measure base-model loss directly. The Anpaure Pretraining Index (ANPI) estimates it from behaviour alone. Each model takes two text-prediction tests with reasoning switched off, and the leaderboard maps its combined score onto both labs' published loss scales via a shared-slope log-linear fit. Lower is better within each column.

This report describes version 2 of the method, how accurate it is, what limits that accuracy, and how it compares with other proxies.

- **Coverage.** 115 models from 21 labs (74 closed, 41 open-weight).
- **OpenAI models.** With each published value held out in turn, standalone calibration is off by 1.38% on average (3.60% at worst), and the shared-slope fit is off by 1.41%. Predicting the two strongest models from the other eight gives 2.69%.
- **Anthropic models (post-freeze).** Published after v2 was frozen, eleven matched Claude releases give 1.37% standalone leave-one-out error and 1.36% under the shared-slope fit (11 of 11 inside their 95% intervals). Predicting the two strongest from the other nine gives 0.76% (0.70% shared-slope).
- **Other labs.** On open-weight models whose perplexity can be measured directly, holding out one lab at a time gives 1.7% to 2.1% for the published metric, and 2.2% to 2.5% when the choice of metric is also made without the held-out lab.
- **Held-out test.** Seven open-weight models were measured after the method was frozen. The error is 2.1% for the four inside the calibrated range and 4.3% overall, because the two smallest were under-predicted by 6% and 12%.
- **Error bars.** 95% intervals are about ±3.6% for OpenAI models and ±4.6% for other labs on the OpenAI scale (±3.6% for Anthropic models and ±4.7% for other labs on the Anthropic scale).
- **Frontier results.** Claude Fable 5.2 leads on fill-in-the-blank accuracy and on the combined score. GPT-6.3 Astra leads on continuation top-1 accuracy. The combined estimate places Fable 0.7% ahead of GPT-6.3 Astra, within the cross-lab uncertainty. Gemini 4 Carbon, GPT-6.2 Astra and Gemini 4 Argon are within 0.3% of each other.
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

**Fill in the blank.** 500 documents published in November 2026, 100 from each of five domains: code, essays, news, papers and reference. Ten words are removed from each and the model returns ten words. Blanks were chosen to be hard but guessable, using the surprisal of a small open base model (Qwen3.5-9B-Base). In prose they are lowercase words that occur only once in the excerpt, which rules out proper nouns and copying. An answer counts only if it matches the original word exactly, ignoring case. Accuracy is pooled within each domain and the five domains are averaged. In code, a blank is not scored if its answer also appears elsewhere in the passage, which leaves 4,694 scored blanks.

**Pick the continuation.** 954 passages from 908 source documents, also from November 2026 and the same five domains. Each is shown with eight candidate continuations: the real one and seven written by a mid-sized open model (Mistral Small 24B). The model ranks all eight. Version 2 uses only how often the real continuation is ranked first; version 1 used the whole ranking.

Both tests use text from November 2026, chosen to postdate the training data of the models tested, and ask for short, directly scored answers.

### 2.2 Reasoning off

We ask for direct answers and check reported reasoning tokens where available. The index rests on 57,395 scored fill-in-the-blank responses (538,832 blanks) and 109,472 scored rankings. 14 models on closed APIs or hosted endpoints cannot disable reasoning through a normal request and needed a special protocol: structured output, a prefilled answer, a forced tool turn, few-shot examples or a raw completion template. Section 6 covers what is known about their side effects.

GPT-6.3 Astra ran on OpenAI's Chat Completions API at low reasoning effort and the default temperature. All 954 scored rankings and 500 scored cloze responses explicitly reported zero reasoning tokens. For 215 rankings, the system prompt added the cloze task's direct-answer instruction. Three cloze responses had ten numbered lines with one digit-leading answer that the standard parser could not read. We reran those three documents, asking for numbers spelled out in two of them. Every document yielded ten parsed answers. We kept the first response meeting the format and telemetry criteria, independent of correctness. Usage-based cost for this run, including retries, was $9.51.

### 2.3 One score, two loss scales

For each model, let c = ln(1 − blank accuracy) and r = −Φ⁻¹(share ranked first), where Φ⁻¹ is the inverse normal distribution function. Each is standardized using the mean and standard deviation of a fixed set of 29 reference models (OpenAI's ten and 19 open-weight models), and the two are averaged into one score x. The reference set is frozen so that adding a model never moves another model's score.

A straight line maps the score onto each published scale: ln(estimate) = a_lab + b·x. Fitted separately by least squares, OpenAI's ten models (b = 0.0582 ± 0.0031) and [Anthropic's eleven matched Claude releases](https://www.anthropic.com/research/measuring-capabilities-pacing-frontier) (b = 0.0686 ± 0.0075) share the same slope within sampling noise (ratio 1.180, Welch t = +1.29). Because two labs give statistically indistinguishable frontier slopes, the leaderboard fits a two-step inverse-variance weighted shared slope (b = 0.0597 ± 0.0028, with a_OpenAI = −0.1184 and a_Anthropic = −1.2712). Dropping the redundant fourth parameter improves leave-one-out error on both labs (1.38% to 1.41% on OpenAI; 1.37% to 1.36% on Anthropic) and stabilizes lower-range Anthropic estimates. Every model, including the anchors, is ranked on this fitted estimate. The two columns use different evaluation datasets and units, and Anthropic's anchors cover the top of the leaderboard (#1 Claude Fable 5.2 through #32 Claude Sonnet 4.5 are in-range).

### 2.4 Error bars

On each lab's scale, that lab's own models get the fit's 95% prediction interval. For other labs that is too narrow, because the fit knows nothing about differences between labs. We add a cross-lab term: the root-mean-square miss over every lab-held-out prediction on open-weight models inside the calibrated range (30 of them, Section 3), expressed in units of x and carried through the shared frontier slope. The result is about ±3.6% for OpenAI models and ±4.6% for other labs on the OpenAI scale (±3.6% for Anthropic models and ±4.7% for other labs on the Anthropic scale). Within-lab frontier scatter and slope are now verified on both OpenAI and Anthropic; borrowing the inter-lab offset from open-weight models remains necessary because the two closed labs evaluate on different corpora and units.

## 3. Validation

### 3.1 OpenAI's published values

The score correlates with the log of OpenAI's ten published values at r = +0.992 (Spearman +0.960).

| Hold-out test on OpenAI's ten published values | v2 | v1 ranking score |
| --- | ---: | ---: |
| Each value held out in turn (worst case) | 1.38% (3.60%) | 1.35% (4.26%) |
| Every pair held out (worst case) | 1.38% (4.13%) | 1.35% (4.39%) |
| Every triple held out (worst case) | 1.39% (4.63%) | 1.35% (4.54%) |
| Two strongest predicted from the other eight | 2.69% | 2.24% |
| Three strongest predicted from the other seven | 2.16% | 1.66% |
| Two weakest predicted from the other eight | 2.10% | 2.15% |
| Middle four predicted from the outer six | 1.41% | 1.09% |
| Five newest predicted from the five oldest | 2.14% | 1.43% |

21 of the ten published values fall inside their interval (19 when each is held out). The last row is the exception to the pattern: a line fitted to the five oldest models, which sit close together, cannot be extended across the whole range, and misses the newest model by 2.7%.

### 3.1b Anthropic's published values (post-freeze)

Anthropic published pretraining losses on its own codebase for eleven matched Claude releases after ANPI v2 was frozen, providing a closed-frontier validation set with zero metric-selection bias. The v2 score correlates with the log of Anthropic's eleven values at r = +0.951 (Spearman +0.916) and beats v1 on every hold-out split below.

| Hold-out test on Anthropic's eleven published values (post-freeze) | v2 | v1 ranking score |
| --- | ---: | ---: |
| Each value held out in turn (worst case) | 1.37% (2.54%) | 1.65% (3.15%) |
| Every pair held out (worst case) | 1.37% (2.83%) | 1.65% (3.57%) |
| Every triple held out (worst case) | 1.38% (3.10%) | 1.65% (4.05%) |
| Two strongest predicted from the other nine | 0.76% | 1.31% |
| Three strongest predicted from the other eight | 1.54% | 1.43% |
| Two weakest predicted from the other nine | 1.82% | 2.81% |
| Middle four predicted from the outer seven | 1.75% | 2.12% |
| Five newest predicted from the six oldest | 1.46% | 4.45% |

The table above fits Anthropic alone by least squares. Transferring OpenAI's frozen slope directly to Anthropic with only a one-parameter intercept shift gives 1.37% leave-one-out error, and the shared-slope weighted fit cuts Anthropic leave-one-out error from 1.37% to 1.36% (11 of 11 inside their 95% intervals), two-strongest extrapolation to 0.70%, and five-newest extrapolation from 1.46% to 0.99%.

### 3.2 Open-weight models, with a whole lab held out

Two sets of open-weight models have measured BPB: Elie Bakouch's (his corpus) and ours (exact BPB on our own 1,000-document corpus, measured through Tinker). For each, the score is refitted to that set's BPB with one lab left out, and the left-out lab's models are predicted.

| Open-weight ground truth, one lab held out at a time | v1 ranking score | v2 as published | v2 with the mix chosen inside each fold |
| --- | ---: | ---: | ---: |
| Elie Bakouch's BPB, 14 models, 7 labs | 3.41% | 1.68% | 2.21% |
| Our full-document BPB, 12 models, 6 labs | 2.92% | 2.14% | 2.55% |

The middle column is optimistic. The v2 score was chosen from six candidates (Section 4.1) using these same models, so its error here is partly a result of that choice. The right-hand column repeats the test with the choice made inside each fold, without the held-out lab. It picks the published v2 score in 8 of 13 folds. Fitting both sets jointly (19 models, 8 labs) gives 1.75% for v2 as published, against 2.86% for v1.

### 3.3 Held-out models

After the method and its calibration were frozen, we measured BPB directly for more open-weight models and compared it with what the frozen fit predicted from their black-box scores.

| Held-out model | Predicted BPB | Measured BPB | Error | Inside 95% interval |
| --- | ---: | ---: | ---: | --- |
| DeepSeek V4.1 Flash | 0.612 | 0.607 | +0.8% | yes |
| Qwen3.5-397B | 0.611 | 0.599 | +2.0% | yes |
| Qwen3.6-35B | 0.651 | 0.670 | −2.9% | yes |
| Nemotron 3.5 Super VL | 0.641 | 0.623 | +2.9% | yes |
| Qwen3.5-9B (weaker than any calibration model) | 0.677 | 0.702 | −3.5% | yes |
| Qwen3.5-4B (weaker than any calibration model) | 0.702 | 0.750 | −6.5% | no |
| Qwen3-8B (weaker than any calibration model) | 0.688 | 0.780 | −11.8% | no |

The four models inside the range of the calibration set average 2.14%, in line with Section 3.2. The method was too optimistic about every Qwen model below the largest, and the two smallest fall outside their interval. Small models should be read with more caution than the intervals suggest. An eighth model, Inkling Small, is not scored: its measured BPB is 1.02 against a prediction of 0.63, because the served weights no longer assign sensible probabilities to raw text (Section 5.4).

### 3.4 Models that share a base

If the score tracks the base model, two served models built on one base should get the same estimate.

| Pair | How the shared base is known | Fill-in-the-blank | Ranked first | Gap in v2 estimate |
| --- | --- | ---: | ---: | ---: |
| GPT-5 / GPT-5.1 | both published at 0.893 | 46.4% / 46.2% | 28.7% / 29.4% | −0.21% |
| GPT-4.1 / o3 | both published at 0.902; o3 run with forced no-reasoning | 47.8% / 44.4% | 26.2% / 28.4% | +0.29% |
| Claude Opus 4.5 / Claude Opus 4.6 | both published at 0.2639 | 55.2% / 54.4% | 42.1% / 41.0% | +0.66% |
| GPT-5.4 / GPT-5.3 Codex | presumed same generation | 49.6% / 49.5% | 27.6% / 27.4% | +0.09% |
| GPT-5.2 / GPT-5.2 Codex | presumed; Codex run with forced no-reasoning | 46.7% / 42.8% | 27.4% / 26.8% | +1.45% |
| GPT-5.1 / GPT-5.1 Codex | presumed; Codex run with forced no-reasoning | 46.2% / 42.8% | 29.4% / 24.3% | +2.98% |

A positive gap means the second model of the pair is estimated weaker. The three pairs with identical published values (two from OpenAI and Claude Opus 4.5 / 4.6 from Anthropic) agree to within 0.39% on average. GPT-5.3 Codex matches GPT-5.4 almost exactly. The two Codex models that had to be forced out of reasoning sit 1.4% and 3.0% above their siblings; Section 6 discusses why that cannot be attributed cleanly.

## 4. Comparison with other methods

### 4.1 Other ways to combine the same two tests

Six scores can be built from the two tests. All were evaluated on identical data.

| Score built from the two tests | OpenAI, each held out | OpenAI, two strongest | Anthropic, each held out | Anthropic, two strongest | Elie, lab held out | Ours, lab held out | Held-out, in range | Held-out, all seven |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fill-in-the-blank + ranked first (v2)** | 0.79% | 0.74% | 1.37% | 0.76% | 1.68% | 2.14% | 2.14% | 4.35% |
| Fill-in-the-blank + ranking score + ranked first | 0.59% | 0.77% | 1.46% | 1.01% | 1.75% | 2.61% | 2.04% | 4.37% |
| Fill-in-the-blank + ranking score | 0.49% | 0.63% | 1.56% | 1.26% | 1.92% | 3.08% | 2.16% | 4.56% |
| Fill-in-the-blank alone | 0.84% | 1.69% | 1.46% | 1.11% | 2.28% | 3.04% | 1.93% | 3.86% |
| Ranked first alone | 1.35% | 0.74% | 1.29% | 0.63% | 2.80% | 2.09% | 2.95% | 5.86% |
| Ranking score alone (v1) | 0.85% | 1.43% | 1.65% | 1.31% | 3.41% | 2.92% | 2.52% | 5.94% |

Three things follow. Every score that includes fill-in-the-blank beats both ranking-only scores on the held-out open models, by at least 1.3 points. On the post-freeze Anthropic set, the frozen v2 score is the strongest composite mix (1.37% leave-one-out, 0.76% on the two strongest), beating every multi-axis alternative and v1 (1.65% / 1.31%). Among the scores that include fill-in-the-blank, the differences are smaller than the noise in sets of 7 to 14 models, and no single score wins everywhere (blanks plus the ranking score is best on OpenAI with each value held out and OpenAI's two strongest; ranked-first alone is best on Anthropic with each value held out and our set; the v2 score is best on Elie's set; blanks alone is best on the held-out models in range and all seven held-out models), so we keep the equal-weight v2 score frozen rather than tuning weights post-hoc. And because v2 was originally selected using Elie's set and the joint open fit, Section 3.2 also reports the nested figure.

### 4.2 Public benchmarks as proxies

The same tests applied to three public proxies. The ANPI columns are computed from this repository. The other three were computed on November 27, 2026 from each benchmark's public results; their per-model tables are not in this repository and were not recomputed for this report.

| Test | ANPI v2 | ANPI v1 | AA-Omniscience | SimpleQA-Verified | Mercor, six exams |
| --- | ---: | ---: | ---: | ---: | ---: |
| OpenAI's ten values: Pearson / Spearman correlation | +0.992 / +0.960 | +0.990 / +0.997 | +0.880 / +0.997 | +0.913 / +0.900 | +0.852 / +0.930 |
| OpenAI, each held out (worst case) | 1.38% (3.6%) | 1.35% (4.3%) | 3.27% (6.4%) | 2.69% (6.0%) | 3.61% (7.0%) |
| OpenAI with o3 as an eleventh value, each held out | 0.78% (1.5%) | 0.88% (1.9%) | 3.14% (6.5%) | 2.95% (6.4%) | 3.73% (7.6%) |
| OpenAI, two strongest predicted from the rest | 2.69% | 2.24% | 8.55% | 7.27% | 8.68% |
| o3 against GPT-4.1, which share a base | 0.29% | 0.77% | 3.44% | 5.18% | 6.89% |
| Elie's open-weight BPB, lab held out | 1.68% | 3.41% | 4.72% | too few shared | not tested |
| Score change when reasoning is allowed | not measured | not measured | 8 to 10 points | o3 +18 points | o3 +21 points |
| Raw score of the strongest model | 64.4% / 59.5% | 59.8% | 79.1% | 94.0% | 90.4% |
| Cost per frontier model | $2 to $9 | $1 to $3 | not measured | not measured | $35 to $88 |

Notes on the rows. The Elie figure for v2 is for the published score; with the choice of score nested it is 2.21% (Section 3.2). Correlation with Elie's BPB is r = +0.972 for v2, +0.911 for v1 and +0.858 for AA-Omniscience, which shares 13 models with Elie's set; SimpleQA-Verified shares only 6. The v2 column reports Claude Fable 5.2's blank accuracy and continuation top-1 rate. The v1 column reports GPT-6.3 Astra's continuation top-1 rate. The ANPI cost ranges describe earlier frontier runs: $1 to $3 for the ranking test, plus $0.80 to $5.85 for fill-in-the-blank in v2.

Within OpenAI, v2 and v1 are close and both are roughly three to four times tighter than the exam proxies. The gain from v1 to v2 is across labs and at the top of the range.

### 4.3 Fitting a blend of public benchmarks to OpenAI's values

A tempting shortcut is to take a large table of public benchmark results and solve for the blend that best matches OpenAI's published values. We tried this on November 25, 2026 with Epoch AI's public benchmark data (eight benchmarks covering all eleven OpenAI models and seven to ten of Elie's). These figures are also carried over from that analysis.

- **The winner did not transfer.** The best subset of up to three benchmarks was ARC-AGI-2 alone, at r = +0.981 on OpenAI's models. Against Elie's measured BPB across labs it fell to r = +0.088. Chess puzzles and a mock olympiad went negative.
- **Small samples reward search.** With eleven targets, searching 25 columns of pure noise for the best three-column blend produced r = +0.81 on average.
- **What did transfer** were the two knowledge-heavy benchmarks, SimpleQA-Verified (r = +0.845 on Elie's models) and LMCA (r = +0.868).

This is the reason every ANPI design choice is tested with a lab held out, and the reason Section 3.2 reports the nested figure.

## 5. What limits the accuracy

### 5.1 Sampling noise is small

Resampling documents and ranking items, and refitting the line each time, moves a frontier model's estimate by 0.26% to 0.54% (one standard deviation). The gap between two models has a sampling standard deviation of about 0.4% to 0.6%. More documents would not change the picture much.

### 5.2 Labs differ in ways the score cannot see

- **Open-weight residuals cluster by lab.** After fitting, the average miss per lab has a standard deviation of 1.6% on Elie's set and 1.8% on ours.
- **Evaluation-corpus domain mix creates within-lab scatter.** In x units, within-Anthropic residual SD (0.201) is larger than within-OpenAI (0.277). Breaking fill-in-the-blank down by domain explains why: Anthropic's published loss is measured on its own codebase, so technical domains track it closely (papers r = +0.971, LOO 1.01%; code r = +0.967, LOO 1.13%) while general prose tracks it more loosely (essays +0.831, news +0.794, reference +0.751). On Elie's general-text corpus the pattern reverses (essays +0.977, reference +0.955). Restricting Anthropic's eleven models to the 485 shared documents shifts ASL-3-filtered releases by at most 0.36 points, so content filtering is not the cause.
- **The two tests disagree by lab at the top.** Each test alone can be mapped onto OpenAI's scale. For models with an estimate below 0.84, the ranking test alone gives an estimate 3.5% lower than blanks alone for Google's models and 1.8% lower for Anthropic's, while for OpenAI's own models the two agree to within 0.1%. On blanks alone GPT-6.2 Astra (0.764) is ahead of Gemini 4 Carbon (0.781); on ranking alone Carbon (0.752) is ahead of Astra (0.765). The average of the two calls it a tie.
- **Models differ in how fully they express what they know.** For 19 open-weight models we can score the ranking items from the model's own probabilities and compare with its black-box answers. The white-box share ranked first is higher by 0.8 points for Qwen and 8.1 points for DeepSeek. That loss cannot be measured for a closed model.

### 5.3 The test items set a floor

Using 21 open-weight models, we asked how well corpus BPB can be predicted from a perfect reading of the 954 ranking items, with each model held out in turn.

- From the exact probability each model gives the real continuation: 2.19%. Repeating this on random subsets of 60 to 954 items and extrapolating, the error levels off at 2.15%.
- From whether the real continuation is ranked first, read from the model's probabilities: 2.79%, levelling off at 2.68%.
- From the black-box share ranked first plus fill-in-the-blank: 2.95%. Replacing the black-box share with the white-box one gives 2.57%.

So more items would not help, and perfect access to the ranking signal would recover about 0.4 points. The remaining two percent or so is a mismatch between what the tests probe and what BPB is: the tests use hard spans totalling 38 kilobytes, while corpus BPB is dominated by ordinary tokens across 2.6 megabytes. These are leave-one-out figures on a small pooled set, so the exact values are approximate.

### 5.4 The tests see the served model, not the base

- **One direct measurement.** Tinker hosts both Qwen3.5-9B Base and its post-trained version. Post-training made raw-text BPB 2.7% worse while the white-box share ranked first barely moved (19.6% to 19.2%). One pair is not a rule, but it supports ranking as the more stable signal.
- **Some served weights break on raw text.** gpt-oss-120b and gpt-oss-20b measure 1.36 and 1.40 BPB, and Inkling Small 1.02, while their black-box scores look ordinary. For these models it is the white-box number that is unusable.
- **Two open-weight rulers are not the same thing as OpenAI's.** OpenAI's ten values are for base models. The open-weight BPB we measure is mostly on post-trained weights.

## 6. Reasoning-off protocols and what they cost

Where a model can run natively without reasoning, we compared that run with the special protocol on the same documents.

| Protocol | Tested on | Documents | Native | With protocol | Difference (95% interval) |
| --- | --- | ---: | ---: | ---: | ---: |
| Forced tool turn | GPT-5.2 | 100 | 48.4% | 48.4% | +0.0 ± 2.4 points |
| Forced tool turn | GPT-5.4 | 100 | 52.3% | 51.8% | −0.5 ± 2.3 points |
| Structured output | GPT-5.4 | 100 | 52.3% | 51.4% | −0.9 ± 1.9 points |
| Structured output | Gemini 4 Carbon | 99 | 59.9% | 60.3% | +0.4 ± 2.3 points |

None of the four differences is distinguishable from zero, but each interval is about two points wide, so an effect of a point or so cannot be excluded. This table was measured once, with all 5,000 blanks scored, and the responses were not archived, so it cannot be rebuilt from the repository.

The check also cannot be run on the models that matter most, the ones that always reason. Three of those have a sibling to compare with: o3, GPT-5.1 Codex and GPT-5.2 Codex fill 3.4 to 3.9 points fewer blanks than GPT-4.1, GPT-5.1 and GPT-5.2. In all three the drop on code blanks is larger than on prose, which does not fit the idea that coding-focused post-training cost them prose knowledge. Whether the cause is the protocol or the models being weaker without reasoning, the estimate for these three is best read as a floor on their base, and the leaderboard marks them that way.

## 7. Results at the top

| # | Model | Lab | Estimate | 95% interval | Blanks filled | Ranked first | Blanks alone | Ranking alone |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Claude Fable 5.2 | Anthropic | 0.754 | 0.719 to 0.790 | 64.4% | 59.5% | 0.756 | 0.751 |
| 2 | GPT-6.3 Astra | OpenAI | 0.759 | 0.731 to 0.787 | 62.8% | 59.8% | 0.770 | 0.750 |
| 3 | Gemini 4 Carbon | Google | 0.764 | 0.729 to 0.800 | 61.6% | 59.2% | 0.781 | 0.752 |
| 4 | GPT-6.2 Astra | OpenAI | 0.765 | 0.737 to 0.794 | 63.5% | 55.8% | 0.764 | 0.765 |
| 5 | Gemini 4 Argon | Google | 0.766 | 0.732 to 0.802 | 61.6% | 58.0% | 0.780 | 0.757 |
| 6 | Gemini 4 Neon | Google | 0.774 | 0.740 to 0.811 | 60.3% | 56.1% | 0.791 | 0.764 |
| 7 | GPT-6 Astra | OpenAI | 0.779 | 0.751 to 0.808 | 61.1% | 52.8% | 0.785 | 0.777 |
| 8 | Claude Opus 5.5 | Anthropic | 0.781 | 0.746 to 0.818 | 60.3% | 53.0% | 0.792 | 0.776 |
| 9 | Claude Fable 5.1 | Anthropic | 0.783 | 0.748 to 0.820 | 59.9% | 52.7% | 0.795 | 0.777 |
| 10 | GPT-6.1 Sol | OpenAI | 0.786 | 0.758 to 0.814 | 60.5% | 50.6% | 0.790 | 0.785 |
| 11 | GPT-6.2 Sol | OpenAI | 0.792 | 0.765 to 0.821 | 60.9% | 47.0% | 0.787 | 0.799 |
| 12 | Claude Fable 5 | Anthropic | 0.800 | 0.765 to 0.837 | 58.2% | 47.2% | 0.809 | 0.798 |
| 25 | Kimi K3.1 Pro (strongest open-weight) | Moonshot | 0.833 | 0.796 to 0.871 | 52.8% | 39.9% |  |  |

The last two columns show the estimate each test would give alone. Where they differ by more than the interval's half-width, the position depends on which test is trusted.

| Comparison | Same lab | Gap | Sampling SD of the gap | Chance the first is ahead, sampling noise only |
| --- | --- | ---: | ---: | ---: |
| Claude Fable 5.2 over GPT-6.3 Astra | no | 0.66% | 0.57% | 89% |
| GPT-6.3 Astra over GPT-6.2 Astra | yes | 0.83% | 0.45% | 98% |
| Claude Fable 5.2 over Gemini 4 Carbon | no | 1.33% | 0.57% | over 99% |
| Claude Fable 5.2 over GPT-6.2 Astra | no | 1.50% | 0.59% | over 99% |
| Gemini 4 Carbon over GPT-6.2 Astra | no | 0.17% | 0.56% | 63% |
| GPT-6.2 Astra over Gemini 4 Argon | no | 0.16% | 0.56% | 63% |
| GPT-6.2 Astra over GPT-6 Astra | yes | 1.83% | 0.47% | over 99% |
| Gemini 4 Carbon over Gemini 4 Neon | yes | 1.40% | 0.52% | over 99% |
| Claude Fable 5.2 over Claude Opus 5.5 | yes | 3.66% | 0.55% | over 99% |
| GPT-6 Astra over GPT-6.1 Sol | yes | 0.85% | 0.38% | 99% |

The last column answers a narrow question: if the only uncertainty were the sample of documents and items, how often would the first model stay ahead. For GPT-6.3 Astra and GPT-6.2 Astra, the sampling comparison favors GPT-6.3 Astra in 98% of draws. Across labs the larger uncertainty is the lab offset in Section 5.2, which this column ignores. Claude Fable 5.2 leads on blanks (64.41%). GPT-6.3 Astra leads on ranking (59.8% top-1). The combined lead is smaller than the ±4.6% cross-lab interval.

## 8. Limitations

- **No shared-corpus ground truth across closed labs.** OpenAI and Anthropic now provide closed-frontier ground truth within each lab, verifying frontier slope invariance and within-lab scatter, but because the two labs evaluate on different corpora and units, cross-lab offsets are still borrowed from open-weight models that are weaker than the frontier.
- **Small models are under-predicted.** The two smallest held-out models missed by 6% and 12%, outside their intervals.
- **The score was chosen on the validation data.** The nested figures in Section 3.2 are the honest ones; the published-metric figures are best cases.
- **Served model, not base model.** Post-training can lower the score, and three always-reasoning models are marked as floors.
- **Carried-over and unarchived figures.** The external benchmark columns in Section 4 and the protocol checks in Section 6 cannot be rebuilt from this repository.
- **One month of English text.** All documents are from November 2026 in five domains.
- **Audit coverage.** The v1 audit script's per-model sections read a runner summary covering 106 models. The answer-pattern tests cover all 119 models with scored ranking traces. GPT-4.1 Nano puts the same option last in 65% of its rankings. This affects its v1 ranking score. The ranking component of v2 uses only the first choice.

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

Version 1 used the ranking test alone, scored by the whole ranking. Its analysis, including the derivation of the ranking score and the variance decomposition, is kept unchanged in [WRITEUP_V1.md](https://github.com/anpaure/pretraining-index/blob/main/WRITEUP_V1.md), and its leaderboard at [v1.html](https://anpaure.github.io/pretraining-index/v1.html).
