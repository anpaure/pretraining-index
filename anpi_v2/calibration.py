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
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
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

# Published frontier loss scales. Adding a new lab (e.g. Google/DeepMind) only requires
# appending one entry here; the shared-slope fit, leaderboard toggle, intervals, and
# accuracy charts pick it up automatically.
OPENAI_SOURCE = "https://openai.com/index/perplexity-and-intelligence/"
OPENAI_LOSS = {
    "GPT-4o-mini": 0.982,
    "gpt-oss-120b": 0.950,
    "GPT-5.4 Nano": 0.945,
    "GPT-5.4 Mini": 0.913,
    "GPT-4o": 0.904,
    "GPT-4.1": 0.902,
    "GPT-5": 0.893,
    "GPT-5.1": 0.893,
    "GPT-5.6 Luna": 0.889,
    "GPT-5.2": 0.888,
    "GPT-6 Luna": 0.884,
    "GPT-5.4": 0.871,
    "GPT-5.6 Terra": 0.862,
    "GPT-5.5": 0.848,
    "GPT-6 Sol": 0.838,
    "GPT-5.6 Sol": 0.828,
    "GPT-6.1 Terra": 0.813,
    "GPT-6.1 Sol": 0.788,
    "GPT-6 Astra": 0.783,
    "GPT-6.2 Sol": 0.772,
    "GPT-6.2 Astra": 0.761,
}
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

PUBLISHED_SCALES = [
    {
        "key": "openai",
        "lab": "OpenAI",
        "label": "OpenAI",
        "source": OPENAI_SOURCE,
        "digits": 3,
        "bar_weak": 1.08,
        "bar_strong": 0.70,
        "chart_step": 0.02,
        "chart_tick": 0.04,
        "order": list(OPENAI_LOSS),
        "losses": OPENAI_LOSS,
    },
    {
        "key": "anthropic",
        "lab": "Anthropic",
        "label": "Anthropic",
        "source": ANTHROPIC_SOURCE,
        "digits": 4,
        "bar_weak": 0.34,
        "bar_strong": 0.22,
        "chart_step": 0.01,
        "chart_tick": 0.01,
        "order": list(ANTHROPIC_LOSS),
        "losses": ANTHROPIC_LOSS,
    },
]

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


def predict_ols_log(fit: dict, x: float, *, digits: int | None = 4) -> tuple[float, list[float]]:
    ly_hat = fit["a"] + fit["b"] * x
    se = math.sqrt(
        fit["s2"] * (1.0 + 1.0 / fit["n"] + ((x - fit["xbar"]) ** 2) / fit["sxx"])
    )
    half = fit["tcrit"] * se
    interval = [math.exp(ly_hat - half), math.exp(ly_hat + half)]
    return math.exp(ly_hat), interval if digits is None else [round(v, digits) for v in interval]


def fit_shared_slope_wls(
    scales: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Two-step inverse-variance WLS sharing one frontier slope across K >= 2 published lab scales."""
    ols = {k: fit_ols_log(xs, ys) for k, (xs, ys) in scales.items()}
    weights = {k: 1.0 / f["s2"] for k, f in ols.items()}
    num = 0.0
    denom = 0.0
    for k, (xs, ys) in scales.items():
        ly = np.log(ys)
        xc = xs - ols[k]["xbar"]
        lyc = ly - float(np.mean(ly))
        num += weights[k] * float(np.dot(xc, lyc))
        denom += weights[k] * ols[k]["sxx"]
    b = float(num / denom)
    var_b = float(1.0 / denom)

    per_lab = {}
    se_by_lab = {}
    q_stat = 0.0
    for k, (xs, ys) in scales.items():
        f = ols[k]
        ly = np.log(ys)
        a = float(np.mean(ly)) - b * f["xbar"]
        s2 = float(np.sum((ly - (a + b * xs)) ** 2) / f["df"])
        se_k = math.sqrt(f["s2"] / f["sxx"])
        se_by_lab[k] = se_k
        q_stat += ((f["b"] - b) ** 2) / (se_k**2)
        per_lab[k] = {
            "a": a,
            "b": b,
            "s2": s2,
            "xbar": f["xbar"],
            "n": f["n"],
            "df": f["df"],
            "tcrit": f["tcrit"],
            "var_b": var_b,
            "r": f["r"],
            "rho": f["rho"],
        }

    out = {
        "b": b,
        "var_b": var_b,
        "se_b": math.sqrt(var_b),
        "n_scales": len(scales),
        "slope_q": round(float(q_stat), 6),
        "slope_q_df": max(1, len(scales) - 1),
        "se_b_by_scale": se_by_lab,
        "labs": per_lab,
        "ols": ols,
    }
    if "openai" in ols and "anthropic" in ols:
        fo, fa = ols["openai"], ols["anthropic"]
        se_bo, se_ba = se_by_lab["openai"], se_by_lab["anthropic"]
        out.update(
            {
                "slope_ratio": round(fa["b"] / fo["b"], 6),
                "slope_welch_t": round((fa["b"] - fo["b"]) / math.sqrt(se_bo**2 + se_ba**2), 6),
                "se_b_oai": se_bo,
                "se_b_ant": se_ba,
                "oai": per_lab["openai"],
                "ant": per_lab["anthropic"],
            }
        )
    return out


def predict_shared_log(
    lab_fit: dict, x: float, sigma_x: float | None = None, *, digits: int | None = 4
) -> tuple[float, list[float]]:
    """Predict on one lab's shared-slope scale, with within-lab or cross-lab 95% interval."""
    ly_hat = lab_fit["a"] + lab_fit["b"] * x
    fit_var = lab_fit["s2"] / lab_fit["n"] + ((x - lab_fit["xbar"]) ** 2) * lab_fit["var_b"]
    if sigma_x is None:
        half = lab_fit["tcrit"] * math.sqrt(lab_fit["s2"] + fit_var)
    else:
        half = math.sqrt(
            (lab_fit["tcrit"] ** 2) * (lab_fit["s2"] + fit_var)
            + (1.96 * lab_fit["b"] * sigma_x) ** 2
        )
    interval = [math.exp(ly_hat - half), math.exp(ly_hat + half)]
    return math.exp(ly_hat), interval if digits is None else [round(v, digits) for v in interval]


def stress_suite(xs: np.ndarray, ys: np.ndarray) -> dict:
    ly = np.log(ys)
    n = len(xs)

    def eval_split(tr: list[int], te: list[int]) -> tuple[list[float], list[float]]:
        b, a = np.polyfit(xs[tr], ly[tr], 1)
        abs_e = [abs(math.exp(a + b * xs[i]) - ys[i]) / ys[i] * 100.0 for i in te]
        sgn_e = [(math.exp(a + b * xs[i]) - ys[i]) / ys[i] * 100.0 for i in te]
        return abs_e, sgn_e

    idx = list(range(n))
    loo = [eval_split([j for j in idx if j != i], [i])[0][0] for i in idx]
    l2o = [
        e
        for c in itertools.combinations(idx, 2)
        for e in eval_split([j for j in idx if j not in c], list(c))[0]
    ]
    l3o = [
        e
        for c in itertools.combinations(idx, 3)
        for e in eval_split([j for j in idx if j not in c], list(c))[0]
    ]
    up2, up2_s = eval_split(idx[:-2], idx[-2:])
    up3, up3_s = eval_split(idx[:-3], idx[-3:])
    dn2, dn2_s = eval_split(idx[2:], idx[:2])
    dn3, dn3_s = eval_split(idx[3:], idx[:3])
    mid4_te = idx[(n - 4) // 2 : (n - 4) // 2 + 4]
    mid3_te = idx[(n - 3) // 2 : (n - 3) // 2 + 3]
    mid4, mid4_s = eval_split([j for j in idx if j not in mid4_te], mid4_te)
    mid3, mid3_s = eval_split([j for j in idx if j not in mid3_te], mid3_te)
    fwd5, fwd5_s = eval_split(idx[:-5], idx[-5:])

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
