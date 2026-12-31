import numpy as np
import pytest

from turbofan_pdm.models import MODEL_TYPES, create_model, load_model


@pytest.fixture(scope="module")
def fitted(frames, ci_cfg):
    out = {}
    for kind in MODEL_TYPES:
        out[kind] = create_model(kind)
        out[kind].fit(frames[0], ci_cfg, cap=60, seed=1)
    return out


@pytest.mark.parametrize("kind", MODEL_TYPES)
def test_predictions_are_causal_finite_and_non_negative(fitted, frames, kind):
    engine = frames[1].query("engine_id == 1").reset_index(drop=True)
    full = fitted[kind].predict(engine)
    assert full.shape == (len(engine),)
    assert np.isfinite(full).all() and (full >= 0).all()
    for t in (1, 4, 15):
        prefix = fitted[kind].predict(engine.iloc[:t])
        np.testing.assert_allclose(prefix, full[:t], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("kind", MODEL_TYPES)
def test_engine_id_does_not_affect_prediction(fitted, frames, kind):
    engine = frames[1].query("engine_id == 1")
    renamed = engine.assign(engine_id=999)
    np.testing.assert_allclose(fitted[kind].predict(engine), fitted[kind].predict(renamed))


@pytest.mark.parametrize("kind", MODEL_TYPES)
def test_save_and_load_round_trip(fitted, frames, tmp_path, kind):
    fitted[kind].save(tmp_path)
    loaded = load_model(kind, tmp_path)
    np.testing.assert_allclose(
        loaded.predict(frames[1]), fitted[kind].predict(frames[1]), rtol=1e-5, atol=1e-5
    )


def test_training_is_deterministic(frames, ci_cfg, fitted):
    again = create_model("lstm")
    again.fit(frames[0], ci_cfg, cap=60, seed=1)
    np.testing.assert_allclose(
        again.predict(frames[1]), fitted["lstm"].predict(frames[1]), rtol=1e-4, atol=1e-3
    )


def test_lstm_scaler_ignores_early_stopping_engines(frames, ci_cfg):
    """Corrupting held-out engines must not move the learned preprocessing."""
    from turbofan_pdm.targets import split_engines

    train = frames[0]
    _, stop = split_engines(train["engine_id"], ci_cfg.split.early_stopping_share, 1)
    shifted = train.copy()
    shifted.loc[shifted["engine_id"].isin(stop), "s3"] += 500
    a, b = create_model("lstm"), create_model("lstm")
    a.fit(train, ci_cfg, 60, 1)
    b.fit(shifted, ci_cfg, 60, 1)
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.std, b.std)


def test_lstm_records_losses(fitted):
    history = fitted["lstm"].info["loss_history"]
    assert history and {"epoch", "train_rmse", "validation_rmse"} <= set(history[0])
