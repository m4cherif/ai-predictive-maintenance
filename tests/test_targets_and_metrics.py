import math

import numpy as np
import pandas as pd
import pytest

from turbofan_pdm.metrics import bootstrap_rmse, nasa_score, regression_metrics
from turbofan_pdm.targets import compute_rul, engine_folds, sample_endpoints, split_engines


def _frame(lengths):
    return pd.DataFrame(
        [(e, c) for e, n in enumerate(lengths, 1) for c in range(1, n + 1)],
        columns=["engine_id", "cycle"],
    )


def test_rul_counts_down_to_zero_per_engine():
    assert compute_rul(_frame([4, 2])).tolist() == [3, 2, 1, 0, 1, 0]


def test_rul_cap_only_limits_early_life():
    assert compute_rul(_frame([5]), cap=2).tolist() == [2, 2, 2, 1, 0]


def test_split_is_disjoint_complete_and_deterministic():
    ids = np.repeat(np.arange(1, 21), 7)
    fit, hold = split_engines(ids, 0.2, seed=1)
    assert len(hold) == 4 and not set(fit) & set(hold)
    assert set(fit) | set(hold) == set(ids)
    again = split_engines(ids, 0.2, seed=1)
    assert (fit == again[0]).all() and (hold == again[1]).all()


def test_folds_validate_every_engine_once():
    ids = np.repeat(np.arange(1, 24), 3)
    seen = []
    for fit, val in engine_folds(ids, 5, seed=0):
        assert not set(fit) & set(val)
        assert len(fit) + len(val) == 23
        seen += val.tolist()
    assert sorted(seen) == list(range(1, 24))


def test_endpoints_are_before_failure_with_true_rul():
    df = _frame([50, 12, 80])
    points = sample_endpoints(df, 5, 30, seed=0)
    last = points["engine_id"].map({1: 50, 2: 12, 3: 80})
    assert (points["rul"] == last - points["cycle"]).all()
    assert (points["rul"] >= 1).all()
    assert points[points["engine_id"] != 2]["cycle"].min() >= 30
    assert not points.duplicated(["engine_id", "cycle"]).any()


def test_nasa_score_matches_published_formula():
    assert nasa_score([50], [50]) == 0
    assert nasa_score([50], [37]) == pytest.approx(math.e - 1)  # 13 early
    assert nasa_score([50], [60]) == pytest.approx(math.e - 1)  # 10 late


def test_nasa_score_penalises_late_more_and_sums():
    late, early = nasa_score([50], [70]), nasa_score([50], [30])
    assert late > early > 0
    assert nasa_score([50, 50], [70, 30]) == pytest.approx(late + early)


def test_regression_metrics_known_values():
    m = regression_metrics([1, 2, 3], [2, 2, 5])
    assert m["mae"] == pytest.approx(1)
    assert m["rmse"] == pytest.approx(math.sqrt(5 / 3))
    assert m["r2"] == pytest.approx(1 - 5 / 2)
    assert m["bias"] == pytest.approx(1)
    with pytest.raises(ValueError):
        regression_metrics([1, 2], [1])


def test_bootstrap_interval_brackets_estimate():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 100, 100)
    preds = {"a": y + rng.normal(0, 10, 100), "b": y + rng.normal(0, 30, 100)}
    out = bootstrap_rmse(y, preds, "a", seed=0, n=500)
    assert out["a"]["rmse_low"] < 10.5 < out["a"]["rmse_high"] + 1
    assert out["a"]["diff_low"] == out["a"]["diff_high"] == 0
    assert out["b"]["diff_low"] > 0
