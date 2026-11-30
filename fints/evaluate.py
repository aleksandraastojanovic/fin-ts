"""Annual walk-forward evaluation shared by all models.

Information convention: the forecast for day t may use returns up to and including t-1.
Each model receives returns only up to the end of its test year, and the tests check that
changing r_t (or anything later) never changes the forecast for t.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

PREDICTION_COLUMNS = [
    "date", "test_year", "model", "member", "seed", "actual", "predicted_return",
    "predicted_direction", "primary_regime", "alternative_regime",
]


def member_labels(predictions: pd.DataFrame) -> pd.Series:
    """'single' for models without seeds; for seeded (neural) models 'seed' per seed and
    'ensemble' for the per-date mean (stored with seed <NA>)."""
    seeded = set(predictions.loc[predictions["seed"].notna(), "model"])
    return pd.Series(
        np.where(predictions["seed"].notna(), "seed",
                 np.where(predictions["model"].isin(seeded), "ensemble", "single")),
        index=predictions.index,
    )


@dataclass(frozen=True)
class Fold:
    """Return dates for one test year Y."""

    test_year: int
    tuning_train: pd.DatetimeIndex  # before Y-1: neural-network tuning
    validation: pd.DatetimeIndex    # Y-1: neural-network validation and early stopping
    final_train: pd.DatetimeIndex   # before Y: final fit of every model
    test: pd.DatetimeIndex          # Y


@dataclass
class FoldResult:
    """Forecasts of one model for one fold.

    `predictions` is indexed by test date with columns predicted_return (NaN for a
    direction-only model), predicted_direction (+1, -1, or 0 = no call) and seed (<NA> unless
    the model is a neural network).
    """

    predictions: pd.DataFrame
    log: list[dict[str, Any]] = field(default_factory=list)
    selected: dict[str, Any] = field(default_factory=dict)
    failure: str | None = None

    @classmethod
    def from_returns(cls, predicted: pd.Series, **kwargs: Any) -> "FoldResult":
        frame = pd.DataFrame(
            {
                "predicted_return": predicted.astype(float),
                "predicted_direction": np.sign(predicted.astype(float)),
                "seed": pd.array([pd.NA] * len(predicted), dtype="Int64"),
            },
            index=predicted.index,
        )
        return cls(predictions=frame, **kwargs)

    @classmethod
    def no_forecasts(cls, failure: str, **kwargs: Any) -> "FoldResult":
        empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], name="date"))
        return cls.from_returns(empty, failure=failure, **kwargs)


ForecastFunction = Callable[[pd.Series, Fold, dict[str, Any]], FoldResult]


def make_folds(dates: pd.DatetimeIndex, test_years: list[int]) -> list[Fold]:
    """Expanding-window folds: tuning before Y-1, validation Y-1, final training before Y."""
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("dates must be increasing and unique")
    years = dates.year
    folds = []
    for year in test_years:
        fold = Fold(
            test_year=year,
            tuning_train=dates[years < year - 1],
            validation=dates[years == year - 1],
            final_train=dates[years < year],
            test=dates[years == year],
        )
        if fold.tuning_train.empty or fold.validation.empty or fold.test.empty:
            raise ValueError(f"not enough data for test year {year}")
        folds.append(fold)
    return folds


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame
    logs: dict[str, list[dict[str, Any]]]
    selected: dict[str, dict[int, dict[str, Any]]]
    failures: list[dict[str, Any]]
    timings: list[dict[str, Any]]


def run_walk_forward(
    returns: pd.Series,
    labels: pd.DataFrame,
    cfg: dict[str, Any],
    forecasters: dict[str, ForecastFunction],
    test_years: list[int],
    on_fold_done: Callable[[str, int, float], None] | None = None,
) -> WalkForwardResult:
    """Run every forecaster on every fold and collect forecasts with actuals and regimes.

    `on_fold_done(model, test_year, seconds)` is called after each fold (progress only).
    """
    if returns.isna().any():
        raise ValueError("returns must not contain NaN (drop the first row of the dataset)")
    folds = make_folds(pd.DatetimeIndex(returns.index), test_years)
    frames, failures, timings = [], [], []
    logs: dict[str, list[dict[str, Any]]] = {}
    selected: dict[str, dict[int, dict[str, Any]]] = {}

    for name, forecast in forecasters.items():
        logs[name], selected[name] = [], {}
        for fold in folds:
            visible = returns.loc[: fold.test[-1]]  # nothing after the test year is passed in
            start = time.perf_counter()
            result = forecast(visible, fold, cfg)
            seconds = round(time.perf_counter() - start, 3)
            timings.append({"model": name, "test_year": fold.test_year, "seconds": seconds})
            if on_fold_done is not None:
                on_fold_done(name, fold.test_year, seconds)
            logs[name].extend(result.log)
            if result.selected:
                selected[name][fold.test_year] = result.selected
            if result.failure:
                failures.append({"model": name, "test_year": fold.test_year, "reason": result.failure})

            preds = result.predictions
            if not preds.index.isin(fold.test).all():
                raise ValueError(f"{name} returned forecasts outside test year {fold.test_year}")
            if pd.MultiIndex.from_arrays([preds.index, preds["seed"]]).duplicated().any():
                raise ValueError(f"{name} returned duplicate forecasts in {fold.test_year}")
            dates = preds.index
            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "test_year": fold.test_year,
                        "model": name,
                        "seed": preds["seed"].to_numpy(),
                        "actual": returns.loc[dates].to_numpy(),
                        "predicted_return": preds["predicted_return"].to_numpy(),
                        "predicted_direction": preds["predicted_direction"].to_numpy(),
                        "primary_regime": labels["primary"].reindex(dates).to_numpy(),
                        "alternative_regime": labels["alternative"].reindex(dates).to_numpy(),
                    }
                )
            )

    columns = [c for c in PREDICTION_COLUMNS if c != "member"]
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    predictions["seed"] = predictions["seed"].astype("Int64")
    predictions["member"] = member_labels(predictions)
    return WalkForwardResult(predictions[PREDICTION_COLUMNS], logs, selected, failures, timings)
