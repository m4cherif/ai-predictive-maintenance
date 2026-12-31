import numpy as np
import pytest

from turbofan_pdm.anomaly import AnomalyModel, persistent


@pytest.fixture(scope="module")
def detector(frames, ci_cfg):
    model = AnomalyModel()
    model.fit(frames[0], ci_cfg)
    return model


def test_late_life_scores_exceed_reference(detector, frames):
    train = frames[0]
    score = detector.score(train)
    rul = train.groupby("engine_id")["cycle"].transform("max") - train["cycle"]
    early = train["cycle"] <= detector.info["reference_cycles"]
    assert np.median(score[rul <= 5]) > np.median(score[early])


def test_thresholds_increase_with_quantile(detector):
    values = list(detector.thresholds.values())
    assert values == sorted(values)


def test_scores_are_causal(detector, frames):
    engine = frames[1].query("engine_id == 2")
    full = detector.score(engine)
    np.testing.assert_allclose(detector.score(engine.iloc[:9]), full[:9])


def test_fit_and_calibration_engines_are_separate(detector):
    info = detector.info
    assert info["fit_engines"] + info["calibration_engines"] == 10


def test_deviation_is_in_reference_units(detector, frames):
    engine = frames[1].query("engine_id == 1").iloc[:1].copy()
    engine["s3"] = detector.center[detector.sensors.index("s3")]
    assert detector.deviations(engine)["s3"].iloc[0] == pytest.approx(0, abs=1e-9)


def test_persistence_needs_enough_recent_flags():
    flags = np.array([1, 0, 1, 0, 0, 1, 1, 1], bool)
    out = persistent(flags, window=3, minimum=2)
    assert out.tolist() == [False, False, True, False, False, False, True, True]


def test_save_load(detector, frames, tmp_path):
    detector.save(tmp_path)
    loaded = AnomalyModel.load(tmp_path)
    np.testing.assert_allclose(loaded.score(frames[1]), detector.score(frames[1]))
