"""Forecast metrics: RMSE, MAE, RMSE skill vs. the zero forecast, directional accuracy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

GROUPS = (
    ("all", "all"),
    ("primary", "bull"),
    ("primary", "sideways"),
    ("primary", "bear"),
    ("alternative", "bull"),
    ("alternative", "bear"),
)


def rmse(actual: Any, predicted: Any) -> float:
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return float(np.sqrt(np.mean((a - p) ** 2))) if a.size else float("nan")


def mae(actual: Any, predicted: Any) -> float:
    a, p = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    return float(np.mean(np.abs(a - p))) if a.size else float("nan")


def rmse_skill(actual: Any, predicted: Any) -> float:
    """1 - RMSE_model / RMSE_zero on the same observations. Not an out-of-sample R^2."""
    a = np.asarray(actual, dtype=float)
    zero = rmse(a, np.zeros_like(a))
    if not np.isfinite(zero) or zero == 0:
        return float("nan")
    return 1.0 - rmse(a, predicted) / zero


def directional_outcomes(actual: Any, direction: Any) -> dict[str, float | int]:
    """Directional accuracy and its counts.

    Days with a zero realised return are excluded. A forecast with direction 0 makes no
    call: it stays in the denominator and is never counted as correct. A model that makes
    no call at all (the zero forecast) has accuracy NaN, i.e. N/A.
    """
    a = np.sign(np.asarray(actual, dtype=float))
    d = np.asarray(direction, dtype=float)
    if np.isnan(d).any():
        raise ValueError("directions must be +1, -1 or 0, not NaN")
    keep = a != 0
    a, d = a[keep], d[keep]
    calls = d != 0
    n, n_calls = int(a.size), int(calls.sum())
    correct = int(np.sum(calls & (d == a)))
    return {
        "n_directional": n,
        "n_no_call": n - n_calls,
        "n_correct": correct,
        "directional_accuracy": correct / n if n and n_calls else float("nan"),
    }


def common_dates(predictions: pd.DataFrame) -> pd.DatetimeIndex:
    """Dates on which every model (and seed) in the table has a forecast."""
    date_sets = [set(g["date"]) for _, g in predictions.groupby(["model", "seed"], dropna=False)]
    common = set.intersection(*date_sets) if date_sets else set()
    return pd.DatetimeIndex(sorted(common))


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    """Metrics per model, seed and regime group, all on the common sample of dates."""
    sample = predictions[predictions["date"].isin(common_dates(predictions))]
    rows = []
    for (model, seed), g in sample.groupby(["model", "seed"], dropna=False, sort=False):
        direction_only = g["predicted_return"].isna().all()
        member = g["member"].iloc[0] if "member" in g else ("seed" if pd.notna(seed) else "single")
        for definition, regime in GROUPS:
            sub = g if definition == "all" else g[g[f"{definition}_regime"] == regime]
            a = sub["actual"].to_numpy()
            row: dict[str, Any] = {"model": model, "member": member, "seed": seed, "definition": definition,
                                   "regime": regime, "n_obs": len(sub), "rmse_zero": rmse(a, np.zeros_like(a))}
            if direction_only:
                row.update(rmse=float("nan"), mae=float("nan"), rmse_skill=float("nan"))
            else:
                p = sub["predicted_return"].to_numpy()
                row.update(rmse=rmse(a, p), mae=mae(a, p), rmse_skill=rmse_skill(a, p))
            row.update(directional_outcomes(a, sub["predicted_direction"].to_numpy()))
            rows.append(row)
    columns = ["model", "member", "seed", "definition", "regime", "n_obs", "rmse", "mae", "rmse_zero",
               "rmse_skill", "n_directional", "n_no_call", "n_correct", "directional_accuracy"]
    return pd.DataFrame(rows, columns=columns)
