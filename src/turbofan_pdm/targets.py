"""RUL targets, grouped splits and evaluation endpoints."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from .schema import CYCLE, ID


def compute_rul(df: pd.DataFrame, cap: float | None = None) -> pd.Series:
    """RUL = last cycle of the (run-to-failure) engine minus current cycle, optionally capped.

    Only valid for training engines, whose histories end at failure.
    """
    rul = df.groupby(ID)[CYCLE].transform("max") - df[CYCLE]
    if cap is not None:
        rul = rul.clip(upper=cap)
    return rul.astype(float).rename("rul")


def split_engines(
    engine_ids: np.ndarray, holdout_share: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint (fit, holdout) engine ids."""
    ids = np.unique(engine_ids)
    if len(ids) < 2:
        raise ValueError("need at least two engines to split")
    shuffled = np.random.default_rng(seed).permutation(ids)
    n_hold = min(max(1, round(len(ids) * holdout_share)), len(ids) - 1)
    return np.sort(shuffled[n_hold:]), np.sort(shuffled[:n_hold])


def engine_folds(
    engine_ids: np.ndarray, n_folds: int, seed: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_ids, validation_ids); each engine is validated exactly once."""
    ids = np.unique(engine_ids)
    if n_folds > len(ids):
        raise ValueError("more folds than engines")
    shuffled = np.random.default_rng(seed).permutation(ids)
    for part in np.array_split(shuffled, n_folds):
        yield np.setdiff1d(ids, part), np.sort(part)


def sample_endpoints(
    df: pd.DataFrame, per_engine: int, min_observed: int, seed: int
) -> pd.DataFrame:
    """Pseudo "last observed" cycles for run-to-failure engines, with their uncapped RUL.

    Cycles are drawn uniformly between ``min_observed`` and one cycle before failure,
    mimicking test histories that stop at an arbitrary point. Every model is scored on
    the same endpoints.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for engine_id, last in df.groupby(ID)[CYCLE].max().items():
        choices = np.arange(min(min_observed, last - 1), last)
        picked = rng.choice(choices, size=min(per_engine, len(choices)), replace=False)
        rows += [(engine_id, int(c), float(last - c)) for c in np.sort(picked)]
    return pd.DataFrame(rows, columns=[ID, CYCLE, "rul"])
