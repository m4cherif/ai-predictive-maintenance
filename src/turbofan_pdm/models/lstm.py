"""Lightweight CPU LSTM regressor."""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch import nn

from ..features import FeatureSpec
from ..io import read_json, write_json
from ..schema import ID
from ..sequences import build_sequences
from ..targets import compute_rul, split_engines
from .base import RULModel

log = logging.getLogger(__name__)


class LSTMNet(nn.Module):
    def __init__(self, n_inputs: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, 24), nn.ReLU(), nn.Linear(24, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


class LSTMModel(RULModel):
    kind = "lstm"

    def _sequences(self, df) -> torch.Tensor:
        scaled = df[[ID]].copy()
        scaled[self.columns] = (df[self.columns].to_numpy(float) - self.mean) / self.std
        return torch.from_numpy(build_sequences(scaled, self.columns, self.length))

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        self.net.eval()
        with torch.no_grad():
            return torch.cat([self.net(b) for b in x.split(2048)])

    def fit(self, train, cfg, cap, seed):
        p = cfg.models.lstm
        torch.manual_seed(seed)
        fit_ids, stop_ids = split_engines(train[ID], cfg.split.early_stopping_share, seed)
        fit_df, stop_df = train[train[ID].isin(fit_ids)], train[train[ID].isin(stop_ids)]

        # Column selection and scaling come from the fitting engines only.
        spec = FeatureSpec.fit(fit_df, cfg.features, cfg.data.near_constant_share)
        self.columns = spec.sequence_columns
        self.mean = fit_df[self.columns].mean().to_numpy(float)
        self.std = fit_df[self.columns].std(ddof=0).to_numpy(float)
        self.length, self.hidden, self.dropout = p.sequence_length, p.hidden_size, p.dropout
        y_fit, y_stop = compute_rul(fit_df, cap), compute_rul(stop_df, cap)
        self.scale = float(y_fit.max())

        x = self._sequences(fit_df)
        y = torch.tensor(y_fit.to_numpy() / self.scale, dtype=torch.float32)
        x_stop = self._sequences(stop_df)
        y_stop = torch.tensor(y_stop.to_numpy() / self.scale, dtype=torch.float32)

        self.net = LSTMNet(len(self.columns), self.hidden, self.dropout)
        optimiser = torch.optim.Adam(self.net.parameters(), lr=p.learning_rate, weight_decay=1e-5)
        loss_fn = nn.MSELoss()
        order = torch.Generator().manual_seed(seed)
        best, best_state, best_epoch, history = np.inf, None, 0, []
        for epoch in range(1, p.max_epochs + 1):
            self.net.train()
            total = 0.0
            for batch in torch.randperm(len(x), generator=order).split(p.batch_size):
                optimiser.zero_grad()
                loss = loss_fn(self.net(x[batch]), y[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimiser.step()
                total += loss.item() * len(batch)
            # Both losses are reported as RMSE in cycles against the training target.
            stop_loss = loss_fn(self._forward(x_stop), y_stop).item()
            history.append(
                {
                    "epoch": epoch,
                    "train_rmse": (total / len(x)) ** 0.5 * self.scale,
                    "validation_rmse": stop_loss**0.5 * self.scale,
                }
            )
            log.debug("epoch %d %s", epoch, history[-1])
            if stop_loss < best:
                best, best_epoch = stop_loss, epoch
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            elif epoch - best_epoch >= p.patience:
                break
        self.net.load_state_dict(best_state)
        self.info = {
            "sequence_length": self.length,
            "parameters": sum(t.numel() for t in self.net.parameters()),
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "early_stopping_engines": len(stop_ids),
            "loss_history": history,
        }

    def _predict(self, df):
        return self._forward(self._sequences(df)).numpy().astype(float) * self.scale

    def save(self, directory):
        torch.save(self.net.state_dict(), directory / "model.pt")
        write_json(
            directory / "preprocessing.json",
            {
                "columns": self.columns,
                "mean": self.mean,
                "std": self.std,
                "length": self.length,
                "hidden": self.hidden,
                "dropout": self.dropout,
                "scale": self.scale,
            },
        )

    @classmethod
    def load(cls, directory):
        model = cls()
        p = read_json(directory / "preprocessing.json")
        model.columns, model.length, model.scale = p["columns"], p["length"], p["scale"]
        model.hidden, model.dropout = p["hidden"], p["dropout"]
        model.mean, model.std = np.array(p["mean"]), np.array(p["std"])
        model.net = LSTMNet(len(model.columns), model.hidden, model.dropout)
        # weights_only restricts unpickling to tensors.
        model.net.load_state_dict(torch.load(directory / "model.pt", weights_only=True))
        model.net.eval()
        return model
