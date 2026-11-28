"""SPY daily data: download, validation, total returns, Parquet persistence and metadata.

The processed dataset is built only from raw closes and cash dividends, so it does not
change when Yahoo rescales its adjusted prices after later dividends. Yahoo's adjusted
close is kept in the raw file and used only as a consistency check.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from fints.reproducibility import environment_info
from fints.utils import PROJECT_ROOT

YAHOO_COLUMNS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "splits",
}
PROCESSED_COLUMNS = ["close", "dividends", "ret"]
RETURN_FORMULA = "r_t = ln((C_t + D_t) / C_{t-1})"
HASH_SCOPE = "SHA-256 of CSV text: date, close, dividends, ret; dates YYYY-MM-DD; floats %.17g"
ROWS_PER_FULL_YEAR = (240, 256)  # NYSE years have about 252 trading days
MAX_CALENDAR_GAP_DAYS = 10       # longest real closure in the data is 7 days (September 2001)


class DataValidationError(ValueError):
    """Raised when downloaded data fails a validation check."""


# --- download -----------------------------------------------------------------------------

def download_raw(ticker: str, start: str, end_exclusive: str) -> pd.DataFrame:
    """Download raw daily prices, Yahoo's adjusted close, dividends and splits."""
    import yfinance as yf  # imported here: only this step needs network access

    hist = yf.Ticker(ticker).history(
        start=start, end=end_exclusive, auto_adjust=False, actions=True, repair=False
    )
    if hist.empty:
        raise DataValidationError(f"yfinance returned no rows for {ticker}")
    return normalize_yahoo_frame(hist)


def normalize_yahoo_frame(hist: pd.DataFrame) -> pd.DataFrame:
    """Keep the needed columns with lowercase names and a timezone-naive date index."""
    missing = set(YAHOO_COLUMNS) - set(hist.columns)
    if missing:
        raise DataValidationError(f"download is missing columns: {sorted(missing)}")
    df = hist[list(YAHOO_COLUMNS)].rename(columns=YAHOO_COLUMNS).astype("float64")
    index = pd.DatetimeIndex(hist.index)
    if index.tz is not None:
        index = index.tz_localize(None)  # exchange-local midnight -> calendar date
    df.index = index.normalize().rename("date")
    return df


# --- returns ------------------------------------------------------------------------------

def total_log_returns(close: pd.Series, dividends: pd.Series) -> pd.Series:
    """Total log return r_t = ln((C_t + D_t) / C_{t-1}); D_t is the cash dividend with ex-date t."""
    return np.log((close + dividends) / close.shift(1)).rename("ret")


def multiplier_log_returns(close: pd.Series, dividends: pd.Series) -> pd.Series:
    """Yahoo's dividend-multiplier convention ln(C_t / (C_{t-1} - D_t)); used only to validate data."""
    return np.log(close / (close.shift(1) - dividends))


# --- validation ---------------------------------------------------------------------------

def validate_raw(raw: pd.DataFrame, data_cfg: dict[str, Any]) -> dict[str, Any]:
    """Check the raw download; raise DataValidationError listing every failed check.

    Returns a summary of the checks for the metadata file.
    """
    if raw.empty:
        raise DataValidationError("raw data is empty")
    failures: list[str] = []
    index = raw.index

    if not index.is_monotonic_increasing:
        failures.append("dates are not in increasing order")
    n_duplicates = int(index.duplicated().sum())
    if n_duplicates:
        failures.append(f"{n_duplicates} duplicate dates")
    core = raw[["close", "adj_close", "dividends", "splits", "volume"]]
    n_missing = int(core.isna().sum().sum())
    if n_missing:
        failures.append(f"{n_missing} missing values in close/adj_close/dividends/splits/volume")
    if (raw["close"] <= 0).any() or (raw["adj_close"] <= 0).any():
        failures.append("non-positive prices")
    if (raw["dividends"] < 0).any():
        failures.append("negative dividends")
    if (raw["splits"] != 0).any():
        failures.append("stock splits present; the return calculation assumes none")
    if (raw["volume"] <= 0).any():
        failures.append(f"{int((raw['volume'] <= 0).sum())} days with zero volume")

    expected_first = pd.Timestamp(data_cfg["expected_first_date"])
    end = pd.Timestamp(data_cfg["end_inclusive"])
    if index[0] != expected_first:
        failures.append(f"first date {index[0].date()} != expected {expected_first.date()}")
    if index[-1] > end:
        failures.append(f"last date {index[-1].date()} is after end_inclusive {end.date()}")
    if (end - index[-1]).days > 7:
        failures.append(f"last date {index[-1].date()} is more than a week before {end.date()}")

    gaps = index.to_series().diff().dt.days
    long_gaps = [
        {"from": prev.date().isoformat(), "to": cur.date().isoformat(), "calendar_days": int(days)}
        for prev, cur, days in zip(index[:-1], index[1:], gaps.iloc[1:])
        if days > 4
    ]
    if any(g["calendar_days"] > MAX_CALENDAR_GAP_DAYS for g in long_gaps):
        failures.append(f"calendar gap longer than {MAX_CALENDAR_GAP_DAYS} days")

    rows_per_year = raw.groupby(index.year).size()
    interior = rows_per_year.loc[index[0].year + 1 : index[-1].year - 1]
    lo, hi = ROWS_PER_FULL_YEAR
    bad_years = interior[(interior < lo) | (interior > hi)]
    if not bad_years.empty:
        failures.append(f"years with unusual row counts: {bad_years.to_dict()}")

    # Yahoo consistency: our raw close + dividends must reproduce Yahoo's adjusted returns.
    # Bad prices are already reported above; silence log(0) warnings from them here.
    tol = data_cfg["yahoo_check_tolerance"]
    with np.errstate(divide="ignore", invalid="ignore"):
        r_yahoo = np.log(raw["adj_close"] / raw["adj_close"].shift(1)).iloc[1:]
        is_ex = (raw["dividends"] > 0).iloc[1:]
        diff_multiplier = (multiplier_log_returns(raw["close"], raw["dividends"]).iloc[1:] - r_yahoo).abs()
        diff_total = (total_log_returns(raw["close"], raw["dividends"]).iloc[1:] - r_yahoo).abs()
    max_multiplier = float(diff_multiplier.max())
    max_total_non_ex = float(diff_total[~is_ex].max())
    if max_multiplier > tol:
        failures.append(f"multiplier-form returns differ from Yahoo by {max_multiplier:.2e} > {tol}")
    if max_total_non_ex > tol:
        failures.append(f"total returns differ from Yahoo on non-ex-dates by {max_total_non_ex:.2e} > {tol}")

    if failures:
        raise DataValidationError("; ".join(failures))
    return {
        "first_date": index[0].date().isoformat(),
        "last_date": index[-1].date().isoformat(),
        "n_rows": int(len(raw)),
        "n_dividend_events": int((raw["dividends"] > 0).sum()),
        "rows_per_year": {int(y): int(n) for y, n in rows_per_year.items()},
        "gaps_over_4_calendar_days": long_gaps,
        "yahoo_check": {
            "tolerance": tol,
            "max_abs_diff_multiplier_form_all_days": max_multiplier,
            "max_abs_diff_total_return_non_ex_dates": max_total_non_ex,
            "max_abs_diff_total_return_ex_dates": float(diff_total[is_ex].max()) if is_ex.any() else 0.0,
        },
    }


# --- processed dataset, hashing, persistence ----------------------------------------------

def build_processed(raw: pd.DataFrame) -> pd.DataFrame:
    """Processed dataset: raw close, dividends and total log return (first return is NaN)."""
    df = raw[["close", "dividends"]].copy()
    df["ret"] = total_log_returns(df["close"], df["dividends"])
    df.index = df.index.rename("date")
    return df[PROCESSED_COLUMNS]


def dataset_hash(processed: pd.DataFrame) -> str:
    """SHA-256 of a canonical text form of the processed dataset (see HASH_SCOPE)."""
    canonical = processed.sort_index()[PROCESSED_COLUMNS]
    canonical.index = canonical.index.rename("date")
    text = canonical.to_csv(
        float_format="%.17g", date_format="%Y-%m-%d", lineterminator="\n", na_rep="NaN"
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _paths(data_cfg: dict[str, Any], root: Path) -> dict[str, Path]:
    return {k: root / data_cfg[f"{k}_path"] for k in ("raw", "processed", "metadata")}


def read_metadata(data_cfg: dict[str, Any], root: Path = PROJECT_ROOT) -> dict[str, Any]:
    return json.loads(_paths(data_cfg, root)["metadata"].read_text())


def load_processed(
    data_cfg: dict[str, Any], root: Path = PROJECT_ROOT, verify: bool = True
) -> pd.DataFrame:
    """Load the processed dataset; by default refuse it if its hash differs from the metadata."""
    df = pd.read_parquet(_paths(data_cfg, root)["processed"])
    if verify:
        expected = read_metadata(data_cfg, root)["sha256"]
        actual = dataset_hash(df)
        if actual != expected:
            raise DataValidationError(f"processed dataset hash {actual} != metadata {expected}")
    return df


def prepare_dataset(
    data_cfg: dict[str, Any],
    root: Path = PROJECT_ROOT,
    force: bool = False,
    downloader: Callable[[str, str, str], pd.DataFrame] = download_raw,
) -> tuple[dict[str, Any], str]:
    """Download (once per data version), validate, build and save the dataset.

    If a processed dataset already exists it is only verified, unless force=True, in which
    case the data is downloaded again and the new hash is compared with the stored one.
    Returns (metadata, status message).
    """
    paths = _paths(data_cfg, root)
    exists = paths["processed"].exists() and paths["metadata"].exists()
    if exists and not force:
        load_processed(data_cfg, root)  # raises if the file no longer matches its hash
        return read_metadata(data_cfg, root), "existing dataset found; hash verified; nothing downloaded"

    previous_hash = read_metadata(data_cfg, root)["sha256"] if paths["metadata"].exists() else None
    downloaded_at = datetime.now(timezone.utc)
    raw = downloader(data_cfg["ticker"], data_cfg["start"], data_cfg["download_end_exclusive"])
    input_was_sorted = bool(raw.index.is_monotonic_increasing)
    raw = raw.sort_index()
    summary = validate_raw(raw, data_cfg)
    processed = build_processed(raw)
    digest = dataset_hash(processed)

    metadata = {
        "ticker": data_cfg["ticker"],
        "source": "Yahoo Finance via yfinance",
        "download_timestamp_utc": downloaded_at.isoformat(timespec="seconds"),
        "request": {
            "start": data_cfg["start"],
            "end_exclusive": data_cfg["download_end_exclusive"],
            "auto_adjust": False,
            "actions": True,
            "repair": False,
        },
        "first_date": summary["first_date"],
        "last_date": summary["last_date"],
        "n_price_rows": summary["n_rows"],
        "n_returns": int(processed["ret"].notna().sum()),
        "return_formula": RETURN_FORMULA,
        "sha256": digest,
        "hash_scope": HASH_SCOPE,
        "input_was_sorted": input_was_sorted,
        "validation": summary,
        "environment": environment_info(),
        "data_config": data_cfg,
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(paths["raw"])
    processed.to_parquet(paths["processed"])
    paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n")

    if previous_hash is None:
        status = "downloaded and saved"
    elif previous_hash == digest:
        status = "downloaded again; hash unchanged"
    else:
        status = f"downloaded again; HASH CHANGED (previous {previous_hash}, new {digest})"
    return metadata, status
