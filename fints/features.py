"""Rolling input windows and scaling for the neural models.

The input for the target r_t is the window r_{t-W}, ..., r_{t-1}: it ends the day before
the target, so the target-day return is never part of its own input. Inputs and targets are
standardised with one scaler fitted on the returns of a training period only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def fit_scaler(returns: pd.Series, train_dates: pd.DatetimeIndex) -> StandardScaler:
    """Fit on the returns of the training dates only (never validation or test values)."""
    return StandardScaler().fit(returns.loc[train_dates].to_numpy().reshape(-1, 1))


def make_windows(values: np.ndarray, target_positions: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """X[k] = values[i - window : i] and y[k] = values[i] for each target position i."""
    positions = np.asarray(target_positions, dtype=int)
    if positions.size and positions.min() < window:
        raise ValueError("every target needs `window` earlier values")
    offsets = np.arange(-window, 0)
    X = values[positions[:, None] + offsets][..., None]
    return X.astype(np.float32), values[positions].astype(np.float32)


def window_dataset(
    returns: pd.Series, scaler: StandardScaler, target_dates: pd.DatetimeIndex, window: int
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Scaled windows for the given target dates; targets without a full window are dropped."""
    scaled = scaler.transform(returns.to_numpy().reshape(-1, 1)).ravel()
    positions = returns.index.get_indexer(target_dates)
    if (positions < 0).any():
        raise KeyError("target dates missing from the return series")
    keep = positions >= window
    X, y = make_windows(scaled, positions[keep], window)
    return X, y, target_dates[keep]
