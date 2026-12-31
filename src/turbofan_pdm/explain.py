"""TreeSHAP explanations for the XGBoost model.

Contributions describe how the model arrived at its number relative to its baseline.
They are not physical causes of degradation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from .features import feature_label
from .models.base import XGBModel


class TreeExplanation:
    def __init__(self, model: XGBModel) -> None:
        self.model = model
        self.explainer = shap.TreeExplainer(
            model.booster, feature_perturbation="tree_path_dependent"
        )
        # shap 0.49 reports only XGBoost's base_score as expected_value and omits the mean
        # tree output, so contributions would not sum to the prediction. The bias column of
        # XGBoost's own TreeSHAP output is the correct expectation.
        names = model.booster.feature_names
        probe = xgb.DMatrix(np.zeros((1, len(model.spec.names)), np.float32), feature_names=names)
        self.baseline = float(model.booster.predict(probe, pred_contribs=True)[0, -1])

    def values(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.explainer.shap_values(x), dtype=float)

    def local(self, history: pd.DataFrame, top: int = 10) -> dict:
        """Explain the prediction at the last row of one engine's observed history."""
        x = self.model.matrix(history)[-1:]
        contributions = self.values(x)[0]
        order = np.argsort(-np.abs(contributions))
        names = self.model.spec.names
        by_source: dict[str, float] = {}
        for name, value in zip(names, contributions, strict=True):
            source = feature_label(name)["source"]
            by_source[source] = by_source.get(source, 0.0) + float(value)
        head, tail = order[:top], order[top:]
        return {
            "baseline": self.baseline,
            "prediction": self.baseline + float(contributions.sum()),
            "contributions": [
                {
                    "feature": names[i],
                    **feature_label(names[i]),
                    "value": float(x[0, i]),
                    "contribution": float(contributions[i]),
                }
                for i in head
            ],
            "other_contribution": float(contributions[tail].sum()),
            "by_source": [
                {"source": k, "contribution": v}
                for k, v in sorted(by_source.items(), key=lambda kv: -abs(kv[1]))
            ],
        }

    def global_importance(self, df: pd.DataFrame, rows: int, seed: int) -> dict:
        """Mean |SHAP| over a random sample of training cycles."""
        x = self.model.matrix(df)
        rng = np.random.default_rng(seed)
        x = x[rng.choice(len(x), size=min(rows, len(x)), replace=False)]
        shap_values = self.values(x)
        importance = np.abs(shap_values).mean(axis=0)
        names = self.model.spec.names
        sources = [feature_label(n)["source"] for n in names]
        by_source = {}
        for source in dict.fromkeys(sources):
            cols = [i for i, s in enumerate(sources) if s == source]
            # Sum contributions within a source before taking magnitudes.
            by_source[source] = float(np.abs(shap_values[:, cols].sum(axis=1)).mean())
        order = np.argsort(-importance)
        return {
            "baseline": self.baseline,
            "sample_rows": len(x),
            "features": [
                {
                    "feature": names[i],
                    **feature_label(names[i]),
                    "importance": float(importance[i]),
                }
                for i in order[:20]
            ],
            "sources": [
                {"source": k, "importance": v}
                for k, v in sorted(by_source.items(), key=lambda kv: -kv[1])
            ],
        }
