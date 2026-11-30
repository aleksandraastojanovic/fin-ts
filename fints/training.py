"""Neural-network training shared by the LSTM and the Transformer.

For each test year Y (hyperparameters shared across seeds):
1. Tuning. Every configuration in the grid is trained with every seed on targets before
   Y-1, with early stopping on Y-1. The scaler is fitted on returns before Y-1 only.
   The configuration with the lowest mean validation MSE over seeds is selected, and the
   epoch count is the median of the seeds' best epochs (rounded up).
2. Final fit. For every seed the model is reinitialised, the scaler is refitted on all
   returns before Y, and the model is trained for that many epochs on all targets before Y.
3. Forecasts for Y use windows that end the day before each target. Parameters stay fixed
   during the year, so forecasting all windows at once equals forecasting day by day.
The primary forecast is the per-date mean of the seed forecasts (seed <NA> in the outputs).
"""

from __future__ import annotations

import copy
import itertools
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from fints.evaluate import Fold, FoldResult
from fints.features import fit_scaler, window_dataset
from fints.reproducibility import set_seed

ModelBuilder = Callable[[dict[str, Any], dict[str, Any]], nn.Module]


@dataclass
class TrainOutcome:
    best_epoch: int
    best_val_loss: float     # MSE on standardised returns; NaN without validation data
    history: list[dict[str, float]]
    seconds: float


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def predict(model: nn.Module, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            out.append(model(torch.from_numpy(X[start : start + batch_size])).numpy())
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


def train(
    model: nn.Module,
    train_data: tuple[np.ndarray, np.ndarray],
    val_data: tuple[np.ndarray, np.ndarray] | None,
    *,
    epochs: int,
    patience: int | None,
    learning_rate: float,
    batch_size: int,
    seed: int,
) -> TrainOutcome:
    """Adam + MSE. With validation data: early stopping, and the best epoch's weights are
    restored. Without: exactly `epochs` epochs."""
    start = time.perf_counter()
    X, y = map(torch.from_numpy, train_data)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    shuffle = torch.Generator().manual_seed(seed)
    best_loss, best_epoch, best_state = float("inf"), epochs, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(X), generator=shuffle)
        total = 0.0
        for i in range(0, len(X), batch_size):
            idx = order[i : i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        row = {"epoch": epoch, "train_loss": total / len(X), "val_loss": float("nan")}
        history.append(row)
        if not np.isfinite(row["train_loss"]):
            raise FloatingPointError(f"training loss became non-finite at epoch {epoch}")
        if val_data is None:
            continue
        row["val_loss"] = float(np.mean((predict(model, val_data[0]) - val_data[1]) ** 2))
        if not np.isfinite(row["val_loss"]):
            raise FloatingPointError(f"validation loss became non-finite at epoch {epoch}")
        if row["val_loss"] < best_loss:
            best_loss, best_epoch, best_state = row["val_loss"], epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainOutcome(best_epoch, best_loss if val_data is not None else float("nan"),
                        history, time.perf_counter() - start)


def select_configuration(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Lowest mean validation MSE over seeds; ties go to the earlier (smaller) configuration."""
    return min(candidates, key=lambda c: c["mean_val_mse"])


def median_epoch(best_epochs: list[int]) -> int:
    return int(np.ceil(np.median(best_epochs)))


def save_model(model: nn.Module, path) -> None:
    torch.save(model.state_dict(), path)


def load_model(model: nn.Module, path) -> nn.Module:
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


def _grid(grid_cfg: dict[str, list]) -> list[dict[str, Any]]:
    keys = list(grid_cfg)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid_cfg[k] for k in keys))]


def _label(config: dict[str, Any]) -> str:
    return ",".join(f"{k}={v}" for k, v in config.items())


def neural_forecast_fold(returns: pd.Series, fold: Fold, cfg: dict[str, Any], model_name: str,
                         build: ModelBuilder) -> FoldResult:
    tr, model_cfg = cfg["training"], cfg["models"][model_name]
    if tr["device"] != "cpu":
        raise ValueError("this project runs on CPU only")
    fit_kwargs = dict(learning_rate=tr["learning_rate"], batch_size=tr["batch_size"])
    start = time.perf_counter()
    history: list[dict[str, Any]] = []

    def log(stage: str, config: dict, seed: int, outcome: TrainOutcome) -> None:
        for row in outcome.history:
            history.append({"model": model_name, "test_year": fold.test_year, "stage": stage,
                            "config": _label(config), "seed": seed, **row})

    # 1. Tuning: scaler fitted on returns before Y-1 only; early stopping on Y-1.
    tuning_scaler = fit_scaler(returns, fold.tuning_train)
    variance = float(tuning_scaler.scale_[0] ** 2)
    candidates = []
    for config in _grid(model_cfg["grid"]):
        train_data = window_dataset(returns, tuning_scaler, fold.tuning_train, config["window"])[:2]
        val_data = window_dataset(returns, tuning_scaler, fold.validation, config["window"])[:2]
        val_mse, best_epochs = [], []
        for seed in tr["seeds"]:
            set_seed(seed)
            outcome = train(build(model_cfg, config), train_data, val_data, epochs=tr["max_epochs"],
                            patience=tr["early_stopping_patience"], seed=seed, **fit_kwargs)
            log("tuning", config, seed, outcome)
            val_mse.append(outcome.best_val_loss * variance)  # back on the return scale
            best_epochs.append(outcome.best_epoch)
        candidates.append({"config": config, "mean_val_mse": float(np.mean(val_mse)),
                           "val_mse_by_seed": val_mse, "best_epoch_by_seed": best_epochs,
                           "n_train": len(train_data[1]), "n_val": len(val_data[1])})
    chosen = select_configuration(candidates)
    config, epochs = chosen["config"], median_epoch(chosen["best_epoch_by_seed"])

    # 2. Final fit on everything before Y with a scaler refitted on that data only.
    final_scaler = fit_scaler(returns, fold.final_train)
    train_data = window_dataset(returns, final_scaler, fold.final_train, config["window"])[:2]
    X_test, _, test_dates = window_dataset(returns, final_scaler, fold.test, config["window"])
    mean, scale = float(final_scaler.mean_[0]), float(final_scaler.scale_[0])
    seed_forecasts, n_params = {}, None
    for seed in tr["seeds"]:
        set_seed(seed)
        model = build(model_cfg, config)
        n_params = count_parameters(model)
        outcome = train(model, train_data, None, epochs=epochs, patience=None, seed=seed, **fit_kwargs)
        log("final", config, seed, outcome)
        seed_forecasts[seed] = predict(model, X_test).astype(float) * scale + mean

    # 3. Seed forecasts plus their per-date mean (the ensemble, seed <NA>).
    frames = [pd.DataFrame({"predicted_return": f, "seed": s}, index=test_dates) for s, f in seed_forecasts.items()]
    frames.append(pd.DataFrame({"predicted_return": np.mean(list(seed_forecasts.values()), axis=0),
                                "seed": pd.NA}, index=test_dates))
    predictions = pd.concat(frames)
    predictions["seed"] = predictions["seed"].astype("Int64")
    predictions["predicted_direction"] = np.sign(predictions["predicted_return"])
    selected = {
        **config,
        "epochs": epochs,
        "n_params": n_params,
        "seeds": list(tr["seeds"]),
        "candidates": [{**c["config"], **{k: v for k, v in c.items() if k != "config"}} for c in candidates],
        "tuning_scaler": {"mean": float(tuning_scaler.mean_[0]), "std": float(tuning_scaler.scale_[0])},
        "final_scaler": {"mean": mean, "std": scale},
        "n_train_final": len(train_data[1]),
        "train_target_last_date": str(fold.final_train[-1].date()),
        "seconds": round(time.perf_counter() - start, 1),
    }
    return FoldResult(predictions=predictions[["predicted_return", "predicted_direction", "seed"]],
                      log=history, selected=selected)
