"""Training, selection and final evaluation.

Order matters and is enforced:
1. ``cross_validate``  grouped CV on training engines only
2. ``select``          pick the model from CV and write selection.json
3. ``train_final``     refit every variant on the training engines
4. ``evaluate_test``   the only step that reads the official test ground truth
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import dataset
from .anomaly import AnomalyModel, life_stage_summary
from .artifacts import ArtifactError, write_manifest
from .config import Config, limit_threads
from .explain import TreeExplanation
from .features import FeatureSpec
from .io import read_json, write_json
from .metrics import bootstrap_rmse, regression_metrics
from .models import MODEL_LABELS, MODEL_TYPES, create_model, load_model
from .monitor import ResourceMonitor
from .schema import CYCLE, ID, SENSORS, SETTINGS
from .targets import engine_folds, sample_endpoints

log = logging.getLogger(__name__)

BAND_EDGES = [0, 25, 50, 75, 100, 1e9]


def variants(cfg: Config) -> list[dict]:
    """Primary variants use the configured cap; the ablation repeats them uncapped."""
    cap = cfg.target.rul_cap
    out = [
        {"id": kind, "kind": kind, "cap": cap, "label": MODEL_LABELS[kind], "primary": True}
        for kind in MODEL_TYPES
    ]
    if cap is not None and cfg.target.train_uncapped_ablation:
        out += [
            {
                "id": f"{kind}_uncapped",
                "kind": kind,
                "cap": None,
                "label": f"{MODEL_LABELS[kind]} (uncapped target)",
                "primary": False,
            }
            for kind in MODEL_TYPES
        ]
    return out


def config_hash(cfg: Config) -> str:
    """Hash of every setting that influences training. Paths and planning rules do not."""
    payload = cfg.model_dump(mode="json", exclude={"paths", "maintenance", "threads"})
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _at_endpoints(df: pd.DataFrame, values: np.ndarray, endpoints: pd.DataFrame) -> np.ndarray:
    lookup = pd.Series(values, index=pd.MultiIndex.from_frame(df[[ID, CYCLE]]))
    return lookup.loc[pd.MultiIndex.from_frame(endpoints[[ID, CYCLE]])].to_numpy()


def cross_validate(cfg: Config, force: bool = False) -> dict:
    out = cfg.paths.artifacts_dir / "cv"
    digest = config_hash(cfg)
    if not force and (out / "cv.json").exists():
        cached = read_json(out / "cv.json")
        if cached["config_hash"] == digest:
            log.info("Using cached cross-validation results")
            return cached

    train = dataset.load_train(cfg)
    endpoints = sample_endpoints(
        train, cfg.split.endpoints_per_engine, cfg.split.min_observed_cycles, cfg.seed
    )
    folds = list(engine_folds(train[ID].to_numpy(), cfg.split.cv_folds, cfg.seed))
    oof = endpoints.copy()
    oof["fold"] = -1
    results, loss_history = {}, {}
    for variant in variants(cfg):
        predictions = np.full(len(endpoints), np.nan)
        seconds, infos = [], []
        for k, (fit_ids, val_ids) in enumerate(folds):
            assert not set(fit_ids) & set(val_ids)
            fit_df = train[train[ID].isin(fit_ids)]
            val_df = train[train[ID].isin(val_ids)]
            model = create_model(variant["kind"])
            with ResourceMonitor() as monitor:
                model.fit(fit_df, cfg, variant["cap"], cfg.seed + k)
            rows = endpoints[ID].isin(val_ids).to_numpy()
            oof.loc[rows, "fold"] = k
            predictions[rows] = _at_endpoints(val_df, model.predict(val_df), endpoints[rows])
            seconds.append(monitor.stats["seconds"])
            history = model.info.pop("loss_history", None)
            if history:
                loss_history.setdefault(variant["id"], []).append(history)
            infos.append(model.info)
        oof[variant["id"]] = predictions
        truth = endpoints["rul"].to_numpy()
        fold_rmse = [
            regression_metrics(truth[m], predictions[m])["rmse"]
            for m in (oof["fold"].to_numpy() == k for k in range(len(folds)))
        ]
        near = truth <= (cfg.target.rul_cap or np.inf)
        results[variant["id"]] = {
            **variant,
            "metrics": regression_metrics(truth, predictions),
            "metrics_within_cap": regression_metrics(truth[near], predictions[near]),
            "fold_rmse": fold_rmse,
            "fit_seconds": seconds,
            "fold_info": infos,
        }
        log.info(
            "CV %-24s RMSE %.2f  within cap %.2f  (%.0f s)",
            variant["id"],
            results[variant["id"]]["metrics"]["rmse"],
            results[variant["id"]]["metrics_within_cap"]["rmse"],
            sum(seconds),
        )
    report = {
        "config_hash": digest,
        "folds": len(folds),
        "engines": int(train[ID].nunique()),
        "endpoints": len(endpoints),
        "results": results,
        "loss_history": loss_history,
    }
    out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out / "oof.csv", index=False)
    write_json(out / "cv.json", report)
    return report


def select(cfg: Config) -> dict:
    """Choose the model with the lowest CV RMSE among primary variants.

    The rule is fixed in code and reads only cross-validation output.
    """
    path = cfg.paths.artifacts_dir / "cv" / "cv.json"
    if not path.exists():
        raise ArtifactError("Cross-validation results are missing; run the cv step first")
    cv = read_json(path)
    ranking = sorted(
        (r for r in cv["results"].values() if r["primary"]), key=lambda r: r["metrics"]["rmse"]
    )
    selection = {
        "config_hash": cv["config_hash"],
        "selected": ranking[0]["id"],
        "rule": "Lowest grouped cross-validation RMSE against uncapped RUL, primary variants only",
        "ranking": [{"id": r["id"], "cv_rmse": r["metrics"]["rmse"]} for r in ranking],
        "test_set_used": False,
    }
    write_json(cfg.paths.artifacts_dir / "selection.json", selection)
    return selection


def error_bands(oof: pd.DataFrame, model_id: str) -> list[dict]:
    """10th-90th percentile of actual RUL minus prediction, by predicted RUL range.

    Built from out-of-fold predictions, so it reflects engines the model had not seen.
    """
    residual = (oof["rul"] - oof[model_id]).to_numpy()
    bins = np.digitize(oof[model_id], BAND_EDGES[1:-1])
    rows = []
    for b in range(len(BAND_EDGES) - 1):
        values = residual[bins == b]
        if len(values) < 10:
            values = residual  # too few examples in this range: fall back to all residuals
        low, high = np.quantile(values, [0.1, 0.9])
        rows.append(
            {
                "from": BAND_EDGES[b],
                "to": BAND_EDGES[b + 1] if b < len(BAND_EDGES) - 2 else None,
                "low": float(low),
                "high": float(high),
                "n": int((bins == b).sum()),
            }
        )
    return rows


def apply_band(prediction: float, bands: list[dict]) -> tuple[float, float]:
    band = next(b for b in reversed(bands) if prediction >= b["from"])
    return max(0.0, prediction + band["low"]), max(0.0, prediction + band["high"])


def train_final(cfg: Config) -> dict:
    root = cfg.paths.artifacts_dir
    if not (root / "selection.json").exists():
        raise ArtifactError("Model selection must be completed before final training")
    train = dataset.load_train(cfg)
    oof = pd.read_csv(root / "cv" / "oof.csv")
    shutil.rmtree(root / "models", ignore_errors=True)
    summary = {}
    for variant in variants(cfg):
        model = create_model(variant["kind"])
        with ResourceMonitor() as monitor:
            model.fit(train, cfg, variant["cap"], cfg.seed)
        directory = root / "models" / variant["id"]
        directory.mkdir(parents=True)
        model.save(directory)
        summary[variant["id"]] = {
            **variant,
            "training": monitor.stats,
            "info": model.info,
            "error_bands": error_bands(oof, variant["id"]),
        }
        log.info("Trained %s in %.1f s", variant["id"], monitor.stats["seconds"])
        if variant["id"] == "xgboost":
            explanation = TreeExplanation(model)
            write_json(
                root / "explain_global.json",
                {
                    "model": "xgboost",
                    "method": "TreeSHAP (tree_path_dependent)",
                    **explanation.global_importance(train, cfg.explain.background_rows, cfg.seed),
                },
            )
    write_json(root / "models.json", summary)

    detector = AnomalyModel()
    with ResourceMonitor() as monitor:
        detector.fit(train, cfg)
    detector.save(root / "anomaly")
    write_json(
        root / "anomaly_summary.json",
        {
            **detector.info,
            "training": monitor.stats,
            "life_stages": life_stage_summary(detector, train, cfg.anomaly),
        },
    )
    return summary


def _latency_ms(model, history: pd.DataFrame, repeats: int = 40) -> dict:
    """Latency of one engine's full request path: features or windows, then prediction."""
    model.predict(history)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict(history)
        times.append((time.perf_counter() - start) * 1000)
    return {
        "median": float(np.median(times)),
        "p95": float(np.percentile(times, 95)),
        "history_cycles": len(history),
    }


def evaluate_test(cfg: Config) -> dict:
    """Score the finished models at the last observed cycle of each test engine."""
    root = cfg.paths.artifacts_dir
    if not (root / "selection.json").exists() or not (root / "models.json").exists():
        raise ArtifactError("Selection and final training must precede test evaluation")
    selection = read_json(root / "selection.json")
    test = dataset.load_test(cfg)
    last = test.groupby(ID)[CYCLE].idxmax()
    ids = test.loc[last, ID].to_numpy()
    lengths = test.loc[last, CYCLE].to_numpy()
    median_engine = ids[np.argsort(lengths)[len(ids) // 2]]
    probe = test[test[ID] == median_engine].reset_index(drop=True)

    predictions, latency, sizes = {}, {}, {}
    for variant in variants(cfg):
        directory = root / "models" / variant["id"]
        model = load_model(variant["kind"], directory)
        full = pd.Series(model.predict(test), index=test.index)
        predictions[variant["id"]] = full.loc[last].to_numpy()
        latency[variant["id"]] = _latency_ms(model, probe)
        sizes[variant["id"]] = sum(p.stat().st_size for p in directory.iterdir())

    truth = dataset.load_ground_truth(cfg).loc[ids].to_numpy()
    selected = selection["selected"]
    intervals = bootstrap_rmse(truth, predictions, selected, cfg.seed)
    meta = read_json(root / "models.json")
    results = {}
    for variant in variants(cfg):
        key = variant["id"]
        bands = [apply_band(p, meta[key]["error_bands"]) for p in predictions[key]]
        covered = [lo <= t <= hi for t, (lo, hi) in zip(truth, bands, strict=True)]
        results[key] = {
            **variant,
            "metrics": regression_metrics(truth, predictions[key]),
            "bootstrap": intervals[key],
            "band_coverage": float(np.mean(covered)),
            "latency_ms": latency[key],
            "size_bytes": sizes[key],
        }
    report = {
        "config_hash": selection["config_hash"],
        "selected": selected,
        "engines": len(ids),
        "protocol": "Last observed cycle of each official test engine, uncapped ground truth",
        "results": results,
        "engine_ids": ids,
        "observed_cycles": lengths,
        "actual": truth,
        "predicted": {k: np.round(v, 3) for k, v in predictions.items()},
    }
    write_json(root / "test_evaluation.json", report)
    return report


def exploratory_summary(cfg: Config) -> dict:
    """EDA on training engines: lifetimes and each column's association with RUL."""
    train = dataset.load_train(cfg)
    spec = FeatureSpec.fit(train, cfg.features, cfg.data.near_constant_share)
    lifetimes = train.groupby(ID)[CYCLE].max()
    rul = lifetimes.loc[train[ID]].to_numpy() - train[CYCLE].to_numpy()
    usable = [c for c in SETTINGS + SENSORS if c in spec.sensors + spec.settings]
    corr = train[usable].corrwith(pd.Series(rul, index=train.index), method="spearman")
    counts, edges = np.histogram(lifetimes, bins=10)
    return {
        "lifetime_histogram": [
            {"from": float(edges[i]), "to": float(edges[i + 1]), "engines": int(n)}
            for i, n in enumerate(counts)
        ],
        "spearman_with_rul": corr.to_dict(),
        "selected_sensors": spec.sensors,
        "selected_settings": spec.settings,
        "n_tabular_features": len(spec.names),
    }


def finalize(cfg: Config) -> dict:
    """Write the manifest that the API and exporter load from."""
    import sklearn
    import torch
    import xgboost

    root: Path = cfg.paths.artifacts_dir
    write_json(root / "eda.json", exploratory_summary(cfg))
    write_json(root / "dataset.json", dataset.load_validation(cfg))
    selection = read_json(root / "selection.json")
    return write_manifest(
        root,
        {
            "config_name": cfg.name,
            "config_hash": config_hash(cfg),
            "config": cfg.model_dump(mode="json", exclude={"paths"}),
            "data_source": cfg.data.source,
            "selected_model": selection["selected"],
            "environment": {
                "python": platform.python_version(),
                "platform": platform.system(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit-learn": sklearn.__version__,
                "xgboost": xgboost.__version__,
                "torch": torch.__version__,
            },
        },
    )


def run_all(cfg: Config, force: bool = False) -> None:
    limit_threads(cfg.threads)
    dataset.prepare(cfg)
    cached = cfg.paths.artifacts_dir / "cv" / "cv.json"
    reused = not force and cached.exists() and read_json(cached)["config_hash"] == config_hash(cfg)
    with ResourceMonitor() as monitor:
        cross_validate(cfg, force=force)
        selection = select(cfg)
        train_final(cfg)
        evaluate_test(cfg)
    write_json(cfg.paths.artifacts_dir / "resources.json", {**monitor.stats, "cv_reused": reused})
    finalize(cfg)
    log.info("Selected model: %s. Resources: %s", selection["selected"], monitor.stats)
