"""Frozen score mixes, log-linear fits and lab-held-out validation."""

import itertools
import math
from statistics import NormalDist

import numpy as np

from pplx_protocol_a.rank_stats import spearman

# Exact 97.5% two-sided Student-t critical values by df
_T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
}

OAI_ASC = [
    "GPT-4o",
    "GPT-4.1",
    "GPT-5",
    "GPT-5.1",
    "GPT-5.2",
    "GPT-5.4",
    "GPT-5.5",
    "GPT-5.6 Sol",
    "GPT-6 Astra",
    "GPT-6.2 Astra",
]

# Released models in Anthropic Figure 1 with existing ANPI measurements.
ANTHROPIC_SOURCE = "https://www.anthropic.com/research/measuring-capabilities-pacing-frontier"
ANTHROPIC_LOSS = {
    "Claude Sonnet 4.5": 0.2697,
    "Claude Opus 4.1": 0.2693,
    "Claude Opus 4.5": 0.2639,
    "Claude Opus 4.6": 0.2639,
    "Claude Opus 4.7": 0.2590,
    "Claude Opus 4.8": 0.2579,
    "Claude Opus 5": 0.2551,
    "Claude Fable 5": 0.2502,
    "Claude Fable 5.1": 0.2481,
    "Claude Opus 5.5": 0.2429,
    "Claude Fable 5.2": 0.2367,
}

# Candidate mixes as weights on (Cloze, v1 AUC, v1 Top-1) z-scores. The live metric is Dual-T1;
# the others exist only so the cross-lab error can be re-measured with the mix chosen inside each fold.
MIXES = {
    "v1 AUC": (0.0, 1.0, 0.0),
    "Top-1": (0.0, 0.0, 1.0),
    "Cloze": (1.0, 0.0, 0.0),
    "Dual-AUC": (0.5, 0.5, 0.0),
    "Triad": (0.5, 0.25, 0.25),
    "Dual-T1": (0.5, 0.0, 0.5),
}
LIVE_MIX = "Dual-T1"


def score_axes(cloze: float, auc: float, top1: float) -> np.ndarray:
    """Transform raw rates (all fractions) to the three axes used by the frozen mixes."""
    normal = NormalDist()
    return np.array(
        [
            math.log(1.0 - cloze),
            -math.sqrt(2.0) * normal.inv_cdf(auc),
            -normal.inv_cdf(top1),
        ]
    )


def anchor_scaling(features, anchors, labs, *excluded_labs):
    """Fit column means and sample SDs using only anchors outside the held-out labs."""
    training = np.array([features[n] for n in anchors if labs[n] not in excluded_labs])
    return training.mean(0), training.std(0, ddof=1)


def fit_ols_log(xs: np.ndarray, ys: np.ndarray) -> dict:
    ly = np.log(ys)
    n = len(xs)
    b, a = np.polyfit(xs, ly, 1)
    pred_ly = a + b * xs
    resid = ly - pred_ly
    df = max(1, n - 2)
    s2 = float(np.sum(resid**2) / df)
    xbar = float(np.mean(xs))
    sxx = float(np.sum((xs - xbar) ** 2))
    r = float(np.corrcoef(xs, ly)[0, 1])
    rho = spearman(xs, ly)
    tcrit = _T975.get(df, 1.96)
    return {
        "a": float(a),
        "b": float(b),
        "s2": s2,
        "xbar": xbar,
        "sxx": sxx,
        "n": n,
        "df": df,
        "tcrit": tcrit,
        "r": r,
        "rho": rho,
    }


def predict_ols_log(fit: dict, x: float) -> tuple[float, list[float]]:
    ly_hat = fit["a"] + fit["b"] * x
    se = math.sqrt(
        fit["s2"] * (1.0 + 1.0 / fit["n"] + ((x - fit["xbar"]) ** 2) / fit["sxx"])
    )
    half = fit["tcrit"] * se
    return math.exp(ly_hat), [
        round(math.exp(ly_hat - half), 4),
        round(math.exp(ly_hat + half), 4),
    ]


def stress_suite(xs: np.ndarray, ys: np.ndarray) -> dict:
    ly = np.log(ys)

    def eval_split(tr: list[int], te: list[int]) -> tuple[list[float], list[float]]:
        b, a = np.polyfit(xs[tr], ly[tr], 1)
        abs_e = [abs(math.exp(a + b * xs[i]) - ys[i]) / ys[i] * 100.0 for i in te]
        sgn_e = [(math.exp(a + b * xs[i]) - ys[i]) / ys[i] * 100.0 for i in te]
        return abs_e, sgn_e

    loo = [eval_split([j for j in range(10) if j != i], [i])[0][0] for i in range(10)]
    l2o = [
        e
        for c in itertools.combinations(range(10), 2)
        for e in eval_split([j for j in range(10) if j not in c], list(c))[0]
    ]
    l3o = [
        e
        for c in itertools.combinations(range(10), 3)
        for e in eval_split([j for j in range(10) if j not in c], list(c))[0]
    ]
    up2, up2_s = eval_split(list(range(8)), [8, 9])
    up3, up3_s = eval_split(list(range(7)), [7, 8, 9])
    dn2, dn2_s = eval_split(list(range(2, 10)), [0, 1])
    dn3, dn3_s = eval_split(list(range(3, 10)), [0, 1, 2])
    mid4, mid4_s = eval_split([0, 1, 2, 7, 8, 9], [3, 4, 5, 6])
    mid3, mid3_s = eval_split([0, 1, 2, 3, 7, 8, 9], [4, 5, 6])
    fwd5, fwd5_s = eval_split(list(range(5)), list(range(5, 10)))

    return {
        "r": round(float(np.corrcoef(xs, ly)[0, 1]), 4),
        "rho": round(spearman(xs, ly), 4),
        "loo_mean": round(float(np.mean(loo)), 2),
        "loo_med": round(float(np.median(loo)), 2),
        "loo_max": round(float(np.max(loo)), 2),
        "l2o_mean": round(float(np.mean(l2o)), 2),
        "l2o_p90": round(float(np.percentile(l2o, 90)), 2),
        "l2o_max": round(float(np.max(l2o)), 2),
        "l3o_mean": round(float(np.mean(l3o)), 2),
        "l3o_p90": round(float(np.percentile(l3o, 90)), 2),
        "l3o_max": round(float(np.max(l3o)), 2),
        "up2_mean": round(float(np.mean(up2)), 2),
        "up2_signed": [round(float(x), 2) for x in up2_s],
        "up3_mean": round(float(np.mean(up3)), 2),
        "up3_signed": [round(float(x), 2) for x in up3_s],
        "dn2_mean": round(float(np.mean(dn2)), 2),
        "dn2_signed": [round(float(x), 2) for x in dn2_s],
        "dn3_mean": round(float(np.mean(dn3)), 2),
        "dn3_signed": [round(float(x), 2) for x in dn3_s],
        "mid4_mean": round(float(np.mean(mid4)), 2),
        "mid4_signed": [round(float(x), 2) for x in mid4_s],
        "mid3_mean": round(float(np.mean(mid3)), 2),
        "mid3_signed": [round(float(x), 2) for x in mid3_s],
        "fwd5_mean": round(float(np.mean(fwd5)), 2),
        "fwd5_signed": [round(float(x), 2) for x in fwd5_s],
    }


def eval_open12(xs: np.ndarray, ys: np.ndarray, labs: list[str]) -> dict:
    ly = np.log(ys)
    loo = []
    for i in range(len(xs)):
        m = np.arange(len(xs)) != i
        b, a = np.polyfit(xs[m], ly[m], 1)
        loo.append(abs(math.exp(a + b * xs[i]) - ys[i]) / ys[i] * 100.0)
    lolo = []
    for hl in sorted(set(labs)):
        m = np.array([l != hl for l in labs])
        b, a = np.polyfit(xs[m], ly[m], 1)
        for i in np.where(~m)[0]:
            lolo.append(abs(math.exp(a + b * xs[i]) - ys[i]) / ys[i] * 100.0)
    return {
        "r": round(float(np.corrcoef(xs, ly)[0, 1]), 4),
        "rho": round(spearman(xs, ly), 4),
        "loo_mean": round(float(np.mean(loo)), 2),
        "lolo_mean": round(float(np.mean(lolo)), 2),
        "lolo_max": round(float(np.max(lolo)), 2),
    }
