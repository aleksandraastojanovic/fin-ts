"""Small causal Transformer encoder for next-day return forecasting.

Input: a window of standardised daily returns, shape (batch, window, 1).
Each return is projected linearly to d_model and a learned positional embedding is added.
The encoder layers use a causal mask, so position i attends only to positions 0..i.
Output: the standardised next-day return, shape (batch,), from a linear head on the last
position (the day before the target), as in the LSTM.

The encoder layers are PyTorch's standard post-norm layers with ReLU. Each layer is built
separately, so every layer gets its own random initialisation (nn.TransformerEncoder would
deep-copy one layer and start all layers from identical weights).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import torch
from torch import nn

from fints.evaluate import Fold, FoldResult
from fints.training import neural_forecast_fold

POSITION_INIT_STD = 0.02  # small random start for the learned positional embedding


class TransformerForecaster(nn.Module):
    def __init__(self, window: int, d_model: int, nhead: int, num_layers: int,
                 dim_feedforward: int, dropout: float):
        super().__init__()
        self.window = window
        self.input_proj = nn.Linear(1, d_model)
        self.position = nn.Parameter(torch.randn(1, window, d_model) * POSITION_INIT_STD)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
            for _ in range(num_layers)
        )
        self.head = nn.Linear(d_model, 1)
        # -inf above the diagonal: position i never attends to a later position.
        self.register_buffer("causal_mask", nn.Transformer.generate_square_subsequent_mask(window),
                             persistent=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encoder output for every position, shape (batch, window, d_model)."""
        if x.shape[1] != self.window:
            raise ValueError(f"expected windows of length {self.window}, got {x.shape[1]}")
        h = self.input_proj(x) + self.position
        for layer in self.layers:
            h = layer(h, src_mask=self.causal_mask, is_causal=True)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x)[:, -1]).squeeze(-1)


def build(model_cfg: dict[str, Any], config: dict[str, Any]) -> TransformerForecaster:
    return TransformerForecaster(config["window"], model_cfg["d_model"], model_cfg["nhead"],
                                 model_cfg["num_layers"], model_cfg["dim_feedforward"],
                                 model_cfg["dropout"])


def forecast_fold(returns: pd.Series, fold: Fold, cfg: dict[str, Any]) -> FoldResult:
    return neural_forecast_fold(returns, fold, cfg, "transformer", build)
