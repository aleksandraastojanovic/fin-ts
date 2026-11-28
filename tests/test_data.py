"""Data pipeline: return formulas, validation, hashing, persistence, and the saved dataset."""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import make_data_cfg, make_raw
from fints.data import (
    DataValidationError,
    build_processed,
    dataset_hash,
    load_processed,
    multiplier_log_returns,
    normalize_yahoo_frame,
    prepare_dataset,
    read_metadata,
    total_log_returns,
    validate_raw,
)
from fints.utils import PROJECT_ROOT, load_config


# --- return formulas ----------------------------------------------------------------------

def test_total_return_hand_example():
    close = pd.Series([100.0, 101.0, 99.6])
    dividends = pd.Series([0.0, 0.0, 0.5])
    r = total_log_returns(close, dividends)
    assert np.isnan(r.iloc[0])
    assert r.iloc[1] == pytest.approx(np.log(101.0 / 100.0), abs=1e-15)
    assert r.iloc[2] == pytest.approx(np.log((99.6 + 0.5) / 101.0), abs=1e-15)


def test_multiplier_form_hand_example():
    close = pd.Series([100.0, 101.0, 99.6])
    dividends = pd.Series([0.0, 0.0, 0.5])
    r = multiplier_log_returns(close, dividends)
    assert r.iloc[2] == pytest.approx(np.log(99.6 / (101.0 - 0.5)), abs=1e-15)


def test_returns_without_dividends_are_plain_log_returns():
    close = pd.Series([50.0, 55.0, 44.0])
    r = total_log_returns(close, pd.Series([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(r.iloc[1:], np.log([1.1, 0.8]))


# --- normalisation and validation ---------------------------------------------------------

def test_normalize_yahoo_frame():
    index = pd.DatetimeIndex(["1993-01-29", "1993-02-01"]).tz_localize("America/New_York")
    hist = pd.DataFrame(
        {"Open": [1.0, 2.0], "High": [1.0, 2.0], "Low": [1.0, 2.0], "Close": [1.0, 2.0],
         "Adj Close": [0.5, 1.0], "Volume": [10, 20], "Dividends": [0.0, 0.0],
         "Stock Splits": [0.0, 0.0], "Capital Gains": [0.0, 0.0]},
        index=index,
    )
    df = normalize_yahoo_frame(hist)
    assert list(df.columns) == ["open", "high", "low", "close", "adj_close", "volume", "dividends", "splits"]
    assert df.index.tz is None and df.index.name == "date"
    assert list(df.index.date.astype(str)) == ["1993-01-29", "1993-02-01"]
    assert (df.dtypes == "float64").all()


def test_normalize_rejects_missing_columns():
    hist = pd.DataFrame({"Close": [1.0]}, index=pd.DatetimeIndex(["2000-01-03"]))
    with pytest.raises(DataValidationError, match="missing columns"):
        normalize_yahoo_frame(hist)


def test_valid_synthetic_data_passes(synthetic_raw, synthetic_data_cfg):
    summary = validate_raw(synthetic_raw, synthetic_data_cfg)
    assert summary["n_dividend_events"] > 0
    assert summary["first_date"] == "1993-01-29"
    assert summary["yahoo_check"]["max_abs_diff_multiplier_form_all_days"] < 1e-12
    assert summary["yahoo_check"]["max_abs_diff_total_return_non_ex_dates"] < 1e-12
    assert summary["yahoo_check"]["max_abs_diff_total_return_ex_dates"] > 0  # the formulas differ on ex-dates


def _set(raw, position, column, value):
    raw.loc[raw.index[position], column] = value
    return raw


def _shift_first_dividend(raw):
    e = int(np.flatnonzero(raw["dividends"].to_numpy() > 0)[0])
    amount = raw["dividends"].iloc[e]
    raw = _set(raw, e, "dividends", 0.0)
    return _set(raw, e + 1, "dividends", amount)


@pytest.mark.parametrize(
    "corrupt, message",
    [
        (lambda r: r.iloc[::-1], "increasing order"),
        (lambda r: pd.concat([r, r.iloc[[10]]]).sort_index(), "duplicate dates"),
        (lambda r: _set(r, 5, "close", np.nan), "missing values"),
        (lambda r: _set(r, 5, "close", 0.0), "non-positive prices"),
        (lambda r: _set(r, 5, "dividends", -0.1), "negative dividends"),
        (lambda r: _set(r, 5, "splits", 2.0), "splits"),
        (lambda r: _set(r, 5, "volume", 0.0), "zero volume"),
        (lambda r: r.iloc[1:], "first date"),
        (lambda r: r.drop(r.index[300:315]), "calendar gap"),
        (_shift_first_dividend, "multiplier-form returns differ from Yahoo"),
    ],
)
def test_validation_rejects_bad_data(synthetic_raw, synthetic_data_cfg, corrupt, message):
    with pytest.raises(DataValidationError, match=message):
        validate_raw(corrupt(synthetic_raw.copy()), synthetic_data_cfg)


def test_validation_rejects_dates_after_end(synthetic_raw, synthetic_data_cfg):
    cfg = dict(synthetic_data_cfg, end_inclusive=synthetic_raw.index[-5].date().isoformat())
    with pytest.raises(DataValidationError, match="after end_inclusive"):
        validate_raw(synthetic_raw, cfg)


# --- processed dataset and hash -----------------------------------------------------------

def test_build_processed(synthetic_raw):
    p = build_processed(synthetic_raw)
    assert list(p.columns) == ["close", "dividends", "ret"]
    assert p.index.is_monotonic_increasing and p.index.is_unique
    assert np.isnan(p["ret"].iloc[0]) and np.isfinite(p["ret"].iloc[1:]).all()
    assert p.index[0] == synthetic_raw.index[0] and p.index[-1] == synthetic_raw.index[-1]


def test_hash_is_deterministic_and_sensitive(synthetic_raw):
    p = build_processed(synthetic_raw)
    h = dataset_hash(p)
    assert len(h) == 64 and h == dataset_hash(p.copy())
    changed = p.copy()
    changed.loc[changed.index[100], "close"] += 1e-9
    assert dataset_hash(changed) != h


def test_hash_ignores_row_and_column_order_and_adjusted_close(synthetic_raw, tmp_path):
    p = build_processed(synthetic_raw)
    h = dataset_hash(p)
    assert dataset_hash(p.sample(frac=1.0, random_state=1)) == h
    assert dataset_hash(p[["ret", "close", "dividends"]]) == h
    rescaled = synthetic_raw.assign(adj_close=synthetic_raw["adj_close"] * 0.97)  # a later dividend
    assert dataset_hash(build_processed(rescaled)) == h
    p.to_parquet(tmp_path / "p.parquet")
    assert dataset_hash(pd.read_parquet(tmp_path / "p.parquet")) == h


# --- prepare_dataset: download once, verify, detect changes -------------------------------

class CountingDownloader:
    def __init__(self, raw):
        self.raw, self.calls = raw, 0

    def __call__(self, ticker, start, end_exclusive):
        self.calls += 1
        return self.raw.copy()


def test_prepare_dataset_downloads_once_then_verifies(synthetic_raw, synthetic_data_cfg, tmp_path):
    download = CountingDownloader(synthetic_raw)
    meta, status = prepare_dataset(synthetic_data_cfg, root=tmp_path, downloader=download)
    assert status == "downloaded and saved" and download.calls == 1
    for key in ("raw_path", "processed_path", "metadata_path"):
        assert (tmp_path / synthetic_data_cfg[key]).exists()
    assert meta["first_date"] == "1993-01-29"
    assert meta["n_returns"] == len(synthetic_raw) - 1
    assert meta["sha256"] == dataset_hash(load_processed(synthetic_data_cfg, tmp_path))
    assert set(meta) >= {"download_timestamp_utc", "environment", "data_config", "validation"}

    _, status = prepare_dataset(synthetic_data_cfg, root=tmp_path, downloader=download)
    assert status.startswith("existing dataset found") and download.calls == 1


def test_tampered_dataset_is_refused(synthetic_raw, synthetic_data_cfg, tmp_path):
    prepare_dataset(synthetic_data_cfg, root=tmp_path, downloader=CountingDownloader(synthetic_raw))
    path = tmp_path / synthetic_data_cfg["processed_path"]
    df = pd.read_parquet(path)
    df.loc[df.index[50], "ret"] += 0.01
    df.to_parquet(path)
    with pytest.raises(DataValidationError, match="hash"):
        load_processed(synthetic_data_cfg, tmp_path)
    with pytest.raises(DataValidationError, match="hash"):
        prepare_dataset(synthetic_data_cfg, root=tmp_path, downloader=CountingDownloader(synthetic_raw))


def test_force_download_reports_hash_changes(synthetic_raw, synthetic_data_cfg, tmp_path):
    prepare_dataset(synthetic_data_cfg, root=tmp_path, downloader=CountingDownloader(synthetic_raw))
    _, status = prepare_dataset(synthetic_data_cfg, root=tmp_path, force=True,
                                downloader=CountingDownloader(synthetic_raw))
    assert status == "downloaded again; hash unchanged"
    revised = synthetic_raw.copy()
    revised.loc[revised.index[200], ["close", "adj_close"]] *= 1.001  # the source revised one price
    _, status = prepare_dataset(synthetic_data_cfg, root=tmp_path, force=True,
                                downloader=CountingDownloader(revised))
    assert "HASH CHANGED" in status


def test_unsorted_download_is_sorted_and_recorded(synthetic_raw, synthetic_data_cfg, tmp_path):
    meta, _ = prepare_dataset(synthetic_data_cfg, root=tmp_path,
                              downloader=CountingDownloader(synthetic_raw.iloc[::-1]))
    assert meta["input_was_sorted"] is False
    assert load_processed(synthetic_data_cfg, tmp_path).index.is_monotonic_increasing


# --- the real saved dataset (skipped until it has been downloaded) ------------------------

MAIN_DATA_CFG = load_config(PROJECT_ROOT / "configs" / "main.yaml")["data"]
REAL_DATA = (PROJECT_ROOT / MAIN_DATA_CFG["processed_path"]).exists()


@pytest.mark.skipif(not REAL_DATA, reason="processed dataset not downloaded yet")
def test_saved_dataset_matches_metadata_and_date_range():
    df = load_processed(MAIN_DATA_CFG)  # verifies the SHA-256 hash
    meta = read_metadata(MAIN_DATA_CFG)
    assert df.index[0] == pd.Timestamp(MAIN_DATA_CFG["expected_first_date"])
    end = pd.Timestamp(MAIN_DATA_CFG["end_inclusive"])
    assert end - pd.Timedelta(days=7) <= df.index[-1] <= end
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert (df["close"] > 0).all() and (df["dividends"] >= 0).all()
    assert np.isnan(df["ret"].iloc[0]) and np.isfinite(df["ret"].iloc[1:]).all()
    assert len(df) == meta["n_price_rows"] and meta["n_returns"] == len(df) - 1
    assert json.loads(json.dumps(meta))["data_config"]["ticker"] == "SPY"
