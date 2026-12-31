"""Cross-check the headline result without importing the turbofan_pdm package.

Reads the raw NASA text files, rebuilds the features with explicit loops whose slices
end at the current cycle, trains XGBoost with a fixed tree count, and scores the
official test engines. It also runs controls that would expose leakage.

Usage: python scripts/independent_audit.py [raw_dir]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

raw = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
columns = ["unit", "t", "a", "b", "c"] + [f"s{i}" for i in range(1, 22)]
train, test = (
    pd.read_csv(raw / f"{name}_FD001.txt", sep=r"\s+", header=None, names=columns)
    for name in ("train", "test")
)
truth = np.loadtxt(raw / "RUL_FD001.txt")
sensors = [c for c in columns[5:] if train[c].value_counts(normalize=True).iloc[0] < 0.95]
WINDOW, CAP = 20, 125


def rmse(error):
    return float(np.sqrt(np.mean(np.square(error))))


def row(values, end):
    """Features at cycle ``end`` from values[:end] only."""
    w = values[max(0, end - WINDOW) : end]
    t = np.arange(len(w)) - (len(w) - 1) / 2
    slope = (t[:, None] * w).sum(0) / max((t**2).sum(), 1e-9)
    drift = w.mean(0) - values[: min(end, 10)].mean(0)
    stats = [w.mean(0), w.std(0), w.min(0), w.max(0), slope, drift]
    return np.concatenate([[end], values[end - 1], *stats])


x, y = [], []
for _, g in train.groupby("unit"):
    values = g[sensors].to_numpy()
    for end in range(1, len(g) + 1):
        x.append(row(values, end))
        y.append(min(CAP, len(g) - end))
x, y = np.array(x), np.array(y)
x_test = np.array([row(g[sensors].to_numpy(), len(g)) for _, g in test.groupby("unit")])


def fit_predict(cols, seed):
    model = xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.04,
        max_depth=5,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=2.0,
        n_jobs=4,
        random_state=seed,
    )
    return model.fit(x[:, cols], y).predict(x_test[:, cols])


everything = np.arange(x.shape[1])
shared = {tuple(r) for r in train[sensors].to_numpy()} & {
    tuple(r) for r in test[sensors].to_numpy()
}
print(f"sensor rows shared by train and test: {len(shared)}")
for seed in range(5):
    p = fit_predict(everything, seed)
    clipped = rmse(np.minimum(p, CAP) - np.minimum(truth, CAP))
    print(f"seed {seed}: RMSE {rmse(p - truth):.2f} (against truth capped at {CAP}: {clipped:.2f})")
print(f"cycle and raw sensors only: RMSE {rmse(fit_predict(everything[:15], 0) - truth):.2f}")
print(f"without the cycle number:   RMSE {rmse(fit_predict(everything[1:], 0) - truth):.2f}")
rng = np.random.default_rng(0)
shuffled = np.mean([rmse(p - rng.permutation(truth)) for _ in range(50)])
print(f"shuffled ground truth (control): RMSE {shuffled:.2f}")
