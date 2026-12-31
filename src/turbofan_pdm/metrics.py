"""Prognostics metrics."""

from __future__ import annotations

import numpy as np


def nasa_score(y_true, y_pred) -> float:
    """PHM08 asymmetric score (sum over engines, lower is better).

    d = predicted - true. Early predictions (d < 0) cost exp(-d/13) - 1; late ones
    (d >= 0) cost exp(d/10) - 1, so overestimating remaining life is penalised more.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.expm1(-d / 13.0), np.expm1(d / 10.0))))


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y.shape != p.shape or y.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    err = p - y
    total = float(np.sum((y - y.mean()) ** 2))
    score = nasa_score(y, p)
    return {
        "n": int(y.size),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": 1 - float(np.sum(err**2)) / total if total > 0 else 0.0,
        "nasa_score": score,
        "nasa_score_mean": score / y.size,
        "bias": float(err.mean()),
        "late_share": float(np.mean(err > 0)),
    }


def bootstrap_rmse(
    y_true, predictions: dict[str, np.ndarray], reference: str, seed: int, n: int = 5000
) -> dict[str, dict[str, float]]:
    """95% percentile intervals for RMSE, and for the paired RMSE difference to ``reference``."""
    y = np.asarray(y_true, float)
    idx = np.random.default_rng(seed).integers(0, y.size, size=(n, y.size))
    rmse = {
        k: np.sqrt(np.mean((np.asarray(p, float) - y)[idx] ** 2, axis=1))
        for k, p in predictions.items()
    }
    out = {}
    for key, draws in rmse.items():
        lo, hi = np.percentile(draws, [2.5, 97.5])
        dlo, dhi = np.percentile(draws - rmse[reference], [2.5, 97.5])
        out[key] = {
            "rmse_low": float(lo),
            "rmse_high": float(hi),
            "diff_low": float(dlo),
            "diff_high": float(dhi),
        }
    return out
