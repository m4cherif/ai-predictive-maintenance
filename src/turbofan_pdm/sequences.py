"""Causal sliding windows for the LSTM."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import ID


def build_sequences(df: pd.DataFrame, columns: list[str], length: int) -> np.ndarray:
    """One window per row, ending at that row: shape (rows, length, columns).

    Windows never cross engines. Histories shorter than ``length`` are left-padded by
    repeating the engine's first observation, which uses no future information.
    """
    if length < 1:
        raise ValueError("length must be positive")
    out = np.empty((len(df), length, len(columns)), dtype=np.float32)
    offset = 0
    for _, group in df.groupby(ID, sort=False):
        values = group[columns].to_numpy(np.float32)
        padded = np.vstack([np.repeat(values[:1], length - 1, axis=0), values])
        windows = np.lib.stride_tricks.sliding_window_view(padded, length, axis=0)
        out[offset : offset + len(values)] = windows.transpose(0, 2, 1)
        offset += len(values)
    return out
