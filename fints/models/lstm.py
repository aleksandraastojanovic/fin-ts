"""PyTorch LSTM for next-day return forecasting.

Input: a window of standardised daily returns, shape (batch, window, 1).
Output: the standardised next-day return, shape (batch,), read from the last time step.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from torch import nn

from fints.evaluate import Fold, FoldResult
from fints.training import neural_forecast_fold


class LSTMForecaster(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_dim, num_layers=num_layers,
                            dropout=dropout if num_layers > 1 else 0.0, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def build(model_cfg: dict[str, Any], config: dict[str, Any]) -> LSTMForecaster:
    return LSTMForecaster(config["hidden_dim"], model_cfg["num_layers"], model_cfg["dropout"])


def forecast_fold(returns: pd.Series, fold: Fold, cfg: dict[str, Any]) -> FoldResult:
    return neural_forecast_fold(returns, fold, cfg, "lstm", build)
