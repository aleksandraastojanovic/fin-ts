"""Shared synthetic data that mimics the normalised Yahoo download."""

import copy

import numpy as np
import pandas as pd
import pytest

from fints.utils import PROJECT_ROOT, load_config


def make_raw(n: int = 700, start: str = "1993-01-29", seed: int = 0, dividend_every: int = 63) -> pd.DataFrame:
    """Random-walk closes on ~252 trading days per year, quarterly dividends, and an adjusted
    close built with Yahoo's backward multiplier (1 - D_e / C_{e-1} for every price before e)."""
    dates = pd.bdate_range(start, periods=int(n * 1.1))
    dates = dates[[i % 25 != 24 for i in range(len(dates))]][:n]  # remove ~10 "holidays" per year
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    dividends = np.zeros(n)
    ex_dates = np.arange(dividend_every, n, dividend_every)
    dividends[ex_dates] = np.round(0.004 * close[ex_dates - 1], 4)
    factor = np.ones(n)
    for e in ex_dates:
        factor[:e] *= 1 - dividends[e] / close[e - 1]
    return pd.DataFrame(
        {
            "open": close, "high": close, "low": close, "close": close,
            "adj_close": close * factor, "volume": 1e6, "dividends": dividends, "splits": 0.0,
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )


def make_data_cfg(raw: pd.DataFrame) -> dict:
    last = raw.index[-1]
    return {
        "ticker": "SPY",
        "start": "1993-01-01",
        "expected_first_date": raw.index[0].date().isoformat(),
        "end_inclusive": last.date().isoformat(),
        "download_end_exclusive": (last + pd.Timedelta(days=1)).date().isoformat(),
        "yahoo_check_tolerance": 1e-5,
        "raw_path": "data/raw/raw.parquet",
        "processed_path": "data/processed/processed.parquet",
        "metadata_path": "data/processed/metadata.json",
    }


@pytest.fixture
def synthetic_raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture
def synthetic_data_cfg(synthetic_raw) -> dict:
    return make_data_cfg(synthetic_raw)


@pytest.fixture
def main_cfg() -> dict:
    return load_config(PROJECT_ROOT / "configs" / "main.yaml")


@pytest.fixture
def small_cfg(main_cfg) -> dict:
    """Main config with a 2 x 2 ARIMA grid, to keep model tests fast."""
    cfg = copy.deepcopy(main_cfg)
    cfg["models"]["arima"].update(p_values=[0, 1], q_values=[0, 1])
    return cfg


@pytest.fixture
def nn_cfg(small_cfg) -> dict:
    """Tiny neural settings (2 configurations, 2 seeds, a few epochs) for fast tests."""
    cfg = copy.deepcopy(small_cfg)
    cfg["models"]["lstm"].update(grid={"window": [5, 10], "hidden_dim": [4]})
    cfg["models"]["transformer"].update(grid={"window": [5, 10]}, d_model=8, nhead=2, dim_feedforward=16)
    cfg["training"].update(max_epochs=4, early_stopping_patience=2, seeds=[1, 2])
    return cfg


@pytest.fixture
def returns() -> pd.Series:
    """Synthetic daily total returns from 1993-02-01 to mid-1996 (first NaN dropped)."""
    from fints.data import build_processed

    return build_processed(make_raw(n=900))["ret"].dropna()


@pytest.fixture
def fold_1995(returns):
    from fints.evaluate import make_folds

    return make_folds(pd.DatetimeIndex(returns.index), [1995])[0]
