"""Operational inference over observed engine histories.

The API and the static exporter both use this class, so the two execution modes share
one implementation. It never loads the test ground truth. Retrospective evaluation is
read separately from test_evaluation.json by :meth:`performance`.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import pandas as pd

from . import dataset
from .anomaly import AnomalyModel, persistent
from .artifacts import ArtifactStore
from .config import Config, MaintenanceConfig
from .explain import TreeExplanation
from .maintenance import EngineState, build_plan, risk_band
from .models import RULModel, load_model
from .pipeline import apply_band
from .schema import CYCLE, ID, sensor_records


class UnknownEngine(KeyError):
    pass


class UnknownModel(KeyError):
    pass


class FleetService:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.store = ArtifactStore(cfg.paths.artifacts_dir)
        self.manifest = self.store.manifest
        self.selected: str = self.manifest["selected_model"]
        self.model_meta: dict = self.store.json("models.json")
        # Only primary variants are offered operationally; the ablation is retrospective.
        self.model_ids = [k for k, v in self.model_meta.items() if v["primary"]]
        self.anomaly = AnomalyModel.load(self.store.verify("anomaly"))
        self.fleet = dataset.load_test(cfg)
        self.engine_ids = [int(i) for i in self.fleet[ID].unique()]
        self._models: dict[str, RULModel] = {}

    # -- loading -----------------------------------------------------------------
    def model(self, model_id: str | None) -> tuple[str, RULModel]:
        key = model_id or self.selected
        if key not in self.model_ids:
            raise UnknownModel(key)
        if key not in self._models:
            directory = self.store.verify(f"models/{key}")
            self._models[key] = load_model(self.model_meta[key]["kind"], directory)
        return key, self._models[key]

    @cached_property
    def explanation(self) -> TreeExplanation:
        return TreeExplanation(self.model("xgboost")[1])

    @cached_property
    def _fleet_predictions(self) -> pd.DataFrame:
        """One causal prediction per observed cycle, for each operational model."""
        return pd.DataFrame(
            {k: self.model(k)[1].predict(self.fleet) for k in self.model_ids},
            index=self.fleet.index,
        )

    @cached_property
    def _fleet_anomaly(self) -> tuple[np.ndarray, pd.DataFrame]:
        return self.anomaly.score(self.fleet), self.anomaly.deviations(self.fleet)

    def _rows(self, engine_id: int) -> np.ndarray:
        rows = np.flatnonzero(self.fleet[ID].to_numpy() == engine_id)
        if not len(rows):
            raise UnknownEngine(engine_id)
        return rows

    # -- metadata ----------------------------------------------------------------
    def meta(self) -> dict:
        m = self.manifest
        return {
            "data_source": m["data_source"],
            "artifact_version": m["artifact_version"],
            "created_utc": m["created_utc"],
            "package_version": m["package_version"],
            "config_hash": m["config_hash"],
            "selected_model": self.selected,
            "models": [
                {
                    "id": k,
                    "label": self.model_meta[k]["label"],
                    "rul_cap": self.model_meta[k]["cap"],
                }
                for k in self.model_ids
            ],
            "explained_model": "xgboost",
            "sensors": sensor_records(self.anomaly.sensors),
            "anomaly": self.anomaly.info,
            "maintenance_defaults": self.cfg.maintenance.model_dump(),
        }

    def dataset_info(self) -> dict:
        return {
            **self.store.json("dataset.json"),
            "eda": self.store.json("eda.json"),
            "sensors": sensor_records(),
            "config": self.manifest["config"],
            "environment": self.manifest["environment"],
        }

    # -- engines -----------------------------------------------------------------
    def engines(self, model_id: str | None = None) -> dict:
        key, _ = self.model(model_id)
        scores, _ = self._fleet_anomaly
        rows = []
        for engine_id in self.engine_ids:
            idx = self._rows(engine_id)
            rul = float(self._fleet_predictions[key].to_numpy()[idx[-1]])
            anomalous = bool(self._persistent(scores[idx])[-1])
            band, escalated = risk_band(rul, anomalous, self.cfg.maintenance)
            low, high = apply_band(rul, self.model_meta[key]["error_bands"])
            rows.append(
                {
                    "engine_id": engine_id,
                    "observed_cycles": len(idx),
                    "predicted_rul": round(rul, 2),
                    "rul_low": round(low, 1),
                    "rul_high": round(high, 1),
                    "anomaly_score": round(float(scores[idx[-1]]), 4),
                    "anomaly_persistent": anomalous,
                    "risk_band": band,
                    "escalated": escalated,
                }
            )
        return {"model": key, "engines": rows}

    def engine(self, engine_id: int, model_id: str | None = None) -> dict:
        self._rows(engine_id)
        listing = self.engines(model_id)
        row = next(e for e in listing["engines"] if e["engine_id"] == engine_id)
        return {"model": listing["model"], **row}

    def fleet_summary(self, model_id: str | None = None) -> dict:
        listing = self.engines(model_id)
        engines = listing["engines"]
        rul = np.array([e["predicted_rul"] for e in engines])
        width = 25
        edges = np.arange(0, max(rul.max(), 1) + width, width)
        counts, _ = np.histogram(rul, edges)
        plan = self.plan(self.cfg.maintenance, listing["model"])
        return {
            "model": listing["model"],
            "engines": len(engines),
            "median_predicted_rul": float(np.median(rul)),
            "band_counts": plan["summary"]["band_counts"],
            "persistent_anomalies": sum(e["anomaly_persistent"] for e in engines),
            "rul_histogram": [
                {"from": float(edges[i]), "to": float(edges[i + 1]), "engines": int(c)}
                for i, c in enumerate(counts)
            ],
        }

    def sensors(self, engine_id: int) -> dict:
        rows = self.fleet.iloc[self._rows(engine_id)]
        return {
            "engine_id": engine_id,
            "cycles": rows[CYCLE].tolist(),
            "sensors": {s: rows[s].tolist() for s in self.anomaly.sensors},
            "settings": {s: rows[s].tolist() for s in ("setting_1", "setting_2", "setting_3")},
            "reference": {
                s: {"mean": float(c), "std": float(d)}
                for s, c, d in zip(
                    self.anomaly.sensors, self.anomaly.center, self.anomaly.spread, strict=True
                )
            },
        }

    def predictions(self, engine_id: int) -> dict:
        idx = self._rows(engine_id)
        out = {}
        for key in self.model_ids:
            values = self._fleet_predictions[key].to_numpy()[idx]
            low, high = apply_band(float(values[-1]), self.model_meta[key]["error_bands"])
            out[key] = {
                "history": np.round(values, 2).tolist(),
                "current": round(float(values[-1]), 2),
                "low": round(low, 1),
                "high": round(high, 1),
            }
        return {
            "engine_id": engine_id,
            "cycles": self.fleet[CYCLE].to_numpy()[idx].tolist(),
            "models": out,
        }

    def explain(self, engine_id: int) -> dict:
        history = self.fleet.iloc[self._rows(engine_id)]
        return {
            "engine_id": engine_id,
            "cycle": int(history[CYCLE].iloc[-1]),
            "model": "xgboost",
            "method": "TreeSHAP (tree_path_dependent)",
            **self.explanation.local(history),
        }

    def explain_global(self) -> dict:
        return self.store.json("explain_global.json")

    # -- anomalies ---------------------------------------------------------------
    def _persistent(self, scores: np.ndarray, quantile: str | None = None) -> np.ndarray:
        info = self.anomaly.info
        threshold = self.anomaly.thresholds[quantile or info["default_quantile"]]
        return persistent(scores > threshold, info["persistence_window"], info["persistence_min"])

    def anomalies(self, engine_id: int) -> dict:
        idx = self._rows(engine_id)
        scores, z = self._fleet_anomaly
        block = z.iloc[idx]
        return {
            "engine_id": engine_id,
            "cycles": self.fleet[CYCLE].to_numpy()[idx].tolist(),
            "scores": np.round(scores[idx], 4).tolist(),
            "thresholds": self.anomaly.thresholds,
            "default_quantile": self.anomaly.info["default_quantile"],
            "deviations": {s: np.round(block[s].to_numpy(), 2).tolist() for s in block.columns},
        }

    def anomaly_ranking(self) -> dict:
        """Latest score per engine and flag statistics at every calibrated threshold."""
        scores, z = self._fleet_anomaly
        rows = []
        for engine_id in self.engine_ids:
            idx = self._rows(engine_id)
            latest = z.iloc[idx[-1]]
            top = latest.abs().idxmax()
            rows.append(
                {
                    "engine_id": engine_id,
                    "observed_cycles": len(idx),
                    "latest_score": round(float(scores[idx[-1]]), 4),
                    "max_score": round(float(scores[idx].max()), 4),
                    "top_sensor": top,
                    "top_deviation": round(float(latest[top]), 2),
                    "by_quantile": {
                        q: {
                            "flagged": int((scores[idx] > t).sum()),
                            "persistent": bool(self._persistent(scores[idx], q)[-1]),
                        }
                        for q, t in self.anomaly.thresholds.items()
                    },
                }
            )
        rows.sort(key=lambda r: -r["latest_score"])
        summary = self.store.json("anomaly_summary.json")
        return {
            "thresholds": self.anomaly.thresholds,
            "default_quantile": self.anomaly.info["default_quantile"],
            "engines": rows,
            "life_stages": summary["life_stages"],
        }

    # -- planning ----------------------------------------------------------------
    def plan(self, rules: MaintenanceConfig, model_id: str | None = None) -> dict:
        listing = self.engines(model_id)
        states = [
            EngineState(e["engine_id"], e["predicted_rul"], e["anomaly_persistent"])
            for e in listing["engines"]
        ]
        return {"model": listing["model"], **build_plan(states, rules)}

    # -- retrospective -----------------------------------------------------------
    def performance(self) -> dict:
        """Benchmark results. The only method whose output contains ground truth."""
        cv = self.store.json("cv/cv.json")
        test = self.store.json("test_evaluation.json")
        models = []
        for key, meta in self.model_meta.items():
            c, t = cv["results"][key], test["results"][key]
            models.append(
                {
                    "id": key,
                    "kind": meta["kind"],
                    "label": meta["label"],
                    "primary": meta["primary"],
                    "rul_cap": meta["cap"],
                    "cv": c["metrics"],
                    "cv_within_cap": c["metrics_within_cap"],
                    "cv_fold_rmse": c["fold_rmse"],
                    "test": t["metrics"],
                    "test_bootstrap": t["bootstrap"],
                    "band_coverage": t["band_coverage"],
                    "latency_ms": t["latency_ms"],
                    "size_bytes": t["size_bytes"],
                    "training": meta["training"],
                    "info": {k: v for k, v in meta["info"].items() if k != "loss_history"},
                }
            )
        lstm = self.model_meta.get("lstm", {})
        return {
            "selected": self.selected,
            "selection": self.store.json("selection.json"),
            "cv": {k: cv[k] for k in ("folds", "engines", "endpoints")},
            "test_protocol": test["protocol"],
            "models": models,
            "engine_ids": test["engine_ids"],
            "observed_cycles": test["observed_cycles"],
            "actual": test["actual"],
            "predicted": test["predicted"],
            "lstm_loss": lstm.get("info", {}).get("loss_history", []),
            "resources": self.store.json("resources.json"),
        }

    # -- ad hoc inference --------------------------------------------------------
    def predict_history(self, history: pd.DataFrame, model_id: str | None = None) -> dict:
        """Live prediction for a caller-supplied history (one engine, ending now)."""
        key, model = self.model(model_id)
        dataset.check_frame(history, "history")
        rul = float(model.predict(history)[-1])
        scores = self.anomaly.score(history)
        low, high = apply_band(rul, self.model_meta[key]["error_bands"])
        return {
            "model": key,
            "cycle": int(history[CYCLE].iloc[-1]),
            "predicted_rul": round(rul, 2),
            "rul_low": round(low, 1),
            "rul_high": round(high, 1),
            "anomaly_score": round(float(scores[-1]), 4),
            "anomaly_persistent": bool(self._persistent(scores)[-1]),
        }
