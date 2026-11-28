"""Zero-return, expanding-mean and always-up baselines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fints.evaluate import Fold, FoldResult


def zero_forecast(returns: pd.Series, fold: Fold, cfg: dict[str, Any]) -> FoldResult:
    """r_hat_t = 0, the primary benchmark. Its direction is 0, i.e. no directional call."""
    return FoldResult.from_returns(pd.Series(0.0, index=fold.test))


def expanding_mean_forecast(returns: pd.Series, fold: Fold, cfg: dict[str, Any]) -> FoldResult:
    """Mean of all returns observed before t, including earlier days of the test year."""
    mean_before = returns.expanding().mean().shift(1)
    return FoldResult.from_returns(mean_before.loc[fold.test])


def always_up_direction(returns: pd.Series, fold: Fold, cfg: dict[str, Any]) -> FoldResult:
    """Directional benchmark: always predicts an up day. It makes no return forecast."""
    frame = pd.DataFrame(
        {
            "predicted_return": np.nan,
            "predicted_direction": 1.0,
            "seed": pd.array([pd.NA] * len(fold.test), dtype="Int64"),
        },
        index=fold.test,
    )
    return FoldResult(predictions=frame)
