"""Market regime labels, used for evaluation only (never as model inputs).

The label in row t is the regime assigned to the forecast of r_t. It uses the index only
up to t-1, so it never depends on the price of the day being forecast.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


# --- indices ------------------------------------------------------------------------------

def total_return_index(ret: pd.Series) -> pd.Series:
    """I = 1 on the first date and I_t = I_{t-1} * exp(r_t) = I_{t-1} * (C_t + D_t) / C_{t-1}."""
    if not np.isnan(ret.iloc[0]) or ret.iloc[1:].isna().any():
        raise ValueError("expected a NaN first return (no previous close) and no other NaNs")
    return np.exp(ret.fillna(0.0).cumsum()).rename("index")


def price_index(close: pd.Series) -> pd.Series:
    """Price-only index (no dividends), 1 on the first date. Used for documentation only."""
    return (close / close.iloc[0]).rename("index")


# --- rules --------------------------------------------------------------------------------

def trailing_return(index: pd.Series, lookback: int) -> pd.Series:
    """Value for day t: I_{t-1} / I_{t-1-lookback} - 1 (information through t-1)."""
    prev = index.shift(1)
    return prev / prev.shift(lookback) - 1


def classify_primary(trailing: pd.Series, bull_above: float, bear_below: float) -> pd.Series:
    """Bull if R > bull_above, bear if R < bear_below, sideways otherwise (bounds inclusive)."""
    labels = np.select([trailing > bull_above, trailing < bear_below], ["bull", "bear"], "sideways")
    return pd.Series(labels, index=trailing.index, dtype=object).where(trailing.notna())


def primary_regime(index: pd.Series, lookback: int, bull_above: float, bear_below: float) -> pd.Series:
    return classify_primary(trailing_return(index, lookback), bull_above, bear_below).rename("primary")


def alternative_regime(index: pd.Series, ma_window: int) -> pd.Series:
    """Bull if I_{t-1} is above the mean of I_{t-ma_window} .. I_{t-1}; otherwise bear."""
    prev = index.shift(1)
    moving_average = prev.rolling(ma_window).mean()
    labels = np.where(prev > moving_average, "bull", "bear")
    return (
        pd.Series(labels, index=index.index, dtype=object)
        .where(moving_average.notna())
        .rename("alternative")
    )


def regime_labels(
    processed: pd.DataFrame, regime_cfg: dict[str, Any], index_kind: str = "total_return"
) -> pd.DataFrame:
    """Primary and alternative labels for every date, from the total-return or price-only index."""
    if index_kind == "total_return":
        index = total_return_index(processed["ret"])
    elif index_kind == "price_only":
        index = price_index(processed["close"])
    else:
        raise ValueError(f"unknown index kind {index_kind!r}")
    p = regime_cfg["primary"]
    return pd.DataFrame(
        {
            "primary": primary_regime(index, p["lookback"], p["bull_above"], p["bear_below"]),
            "alternative": alternative_regime(index, regime_cfg["alternative"]["ma_window"]),
        }
    )


# --- descriptive summaries ----------------------------------------------------------------

def bear_episodes(labels: pd.Series, gap: int) -> pd.DataFrame:
    """Group bear days into episodes (descriptive only).

    Two runs of bear days are merged when fewer than `gap` non-bear trading days separate them.
    """
    is_bear = (labels == "bear").to_numpy()
    positions = np.flatnonzero(is_bear)
    spans: list[list[int]] = []
    for i in positions:
        if spans and i - spans[-1][1] - 1 < gap:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    rows = []
    for k, (s, e) in enumerate(spans, start=1):
        segment = is_bear[s : e + 1]
        runs = 1 + int(np.sum(segment[1:] & ~segment[:-1]))
        rows.append(
            {
                "episode": k,
                "start": labels.index[s].date().isoformat(),
                "end": labels.index[e].date().isoformat(),
                "bear_days": int(segment.sum()),
                "runs": runs,
                "trading_days_spanned": int(e - s + 1),
            }
        )
    columns = ["episode", "start", "end", "bear_days", "runs", "trading_days_spanned"]
    return pd.DataFrame(rows, columns=columns)


def regime_counts_by_year(labels: pd.DataFrame) -> pd.DataFrame:
    """Long table: definition, year, regime, n_days (unlabelled days are left out)."""
    frames = []
    for definition in labels.columns:
        s = labels[definition].dropna()
        counts = s.groupby([s.index.year, s]).size()
        counts.index = counts.index.set_names(["year", "regime"])
        frames.append(counts.rename("n_days").reset_index().assign(definition=definition))
    return pd.concat(frames, ignore_index=True)[["definition", "year", "regime", "n_days"]]
