"""Rank statistics shared by the calibration and its published diagnostics."""

import numpy as np


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of average ranks. Constant samples have undefined rho."""
    def ranks(values):
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts + 1) / 2)[inverse]

    if len(x) < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])
