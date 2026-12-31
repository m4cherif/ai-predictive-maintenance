import numpy as np
import pandas as pd
import pytest

from turbofan_pdm.config import FeatureConfig
from turbofan_pdm.features import FeatureSpec, build_features, rolling_slope
from turbofan_pdm.sequences import build_sequences


@pytest.fixture(scope="module")
def spec(frames):
    return FeatureSpec.fit(frames[0], FeatureConfig(window=6, baseline_cycles=4), 0.95)


def test_spec_drops_constants_and_never_uses_engine_id(spec):
    assert "s1" not in spec.sensors and "setting_3" not in spec.settings
    assert not any("engine" in n for n in spec.names)
    assert len(spec.names) == len(set(spec.names))


def test_features_are_causal(frames, spec):
    """Features at cycle t are identical whether or not later cycles exist."""
    df = frames[0]
    engine = df[df["engine_id"] == 2].reset_index(drop=True)
    full = build_features(engine, spec)
    for t in (1, 3, 5, 20, len(engine) - 1):
        prefix = build_features(engine.iloc[:t], spec)
        pd.testing.assert_frame_equal(prefix, full.iloc[:t])


def test_future_corruption_cannot_change_past_features(frames, spec):
    engine = frames[0].query("engine_id == 1").reset_index(drop=True)
    changed = engine.copy()
    changed.loc[30:, spec.sensors] = 1e4
    a, b = build_features(engine, spec), build_features(changed, spec)
    pd.testing.assert_frame_equal(a.iloc[:30], b.iloc[:30])
    assert not np.allclose(a.iloc[30:], b.iloc[30:])


def test_engines_do_not_influence_each_other(frames, spec):
    df = frames[0]
    alone = df[df["engine_id"] == 3]
    together = build_features(df, spec).loc[alone.index]
    pd.testing.assert_frame_equal(build_features(alone, spec), together)


def test_rolling_values_match_direct_calculation(frames, spec):
    engine = frames[0].query("engine_id == 1").reset_index(drop=True)
    x = engine["s3"].to_numpy()
    f = build_features(engine, spec)
    t = 25
    window = x[t - 5 : t + 1]
    assert f["s3_mean"][t] == pytest.approx(window.mean())
    assert f["s3_std"][t] == pytest.approx(window.std(), rel=1e-6)
    assert f["s3_min"][t] == window.min() and f["s3_max"][t] == window.max()
    assert f["s3_delta"][t] == pytest.approx(x[t] - x[t - 1])
    assert f["s3_slope"][t] == pytest.approx(np.polyfit(np.arange(6), window, 1)[0], rel=1e-6)
    assert f["s3_drift"][t] == pytest.approx(window.mean() - x[:4].mean())
    # The baseline is still growing at row 1.
    assert f["s3_drift"][1] == pytest.approx(0)


def test_first_cycle_features_are_finite(frames, spec):
    first = frames[0].iloc[:1]
    assert np.isfinite(build_features(first, spec).to_numpy()).all()


def test_slope_partial_windows():
    x = np.array([[0.0], [2.0], [4.0], [6.0]])
    assert rolling_slope(x, 3).ravel() == pytest.approx([0, 2, 2, 2])


def test_sequences_end_at_their_row_and_stay_inside_engines():
    df = pd.DataFrame({"engine_id": [1] * 4 + [2] * 3, "x": [1, 2, 3, 4, 10, 20, 30]})
    seq = build_sequences(df, ["x"], 3)[:, :, 0]
    assert seq.shape == (7, 3)
    assert seq[3].tolist() == [2, 3, 4]
    assert seq[4].tolist() == [10, 10, 10]  # engine 2 starts fresh
    assert seq[5].tolist() == [10, 10, 20]


def test_short_history_is_left_padded_with_first_row():
    df = pd.DataFrame({"engine_id": [5, 5], "x": [7.0, 8.0], "y": [1.0, 2.0]})
    seq = build_sequences(df, ["x", "y"], 5)
    assert seq.shape == (2, 5, 2)
    assert seq[1, :, 0].tolist() == [7, 7, 7, 7, 8]
    with pytest.raises(ValueError):
        build_sequences(df, ["x"], 0)
