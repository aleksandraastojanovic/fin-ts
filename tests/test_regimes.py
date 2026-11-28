"""Regime rules: thresholds, t-1 information, index construction, episodes and the report."""

import numpy as np
import pandas as pd
import pytest

from conftest import make_data_cfg, make_raw
from fints.data import build_processed, prepare_dataset
from fints.regimes import (
    alternative_regime,
    bear_episodes,
    classify_primary,
    price_index,
    primary_regime,
    regime_counts_by_year,
    regime_labels,
    total_return_index,
    trailing_return,
)


def random_index(n: int = 500, seed: int = 3) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(np.exp(np.cumsum(rng.normal(0.0, 0.012, n))), index=pd.bdate_range("2000-01-03", periods=n))


# --- index construction -------------------------------------------------------------------

def test_total_return_index_matches_cumulative_product(synthetic_raw):
    p = build_processed(synthetic_raw)
    index = total_return_index(p["ret"])
    manual = ((p["close"] + p["dividends"]) / p["close"].shift(1)).fillna(1.0).cumprod()
    assert index.iloc[0] == 1.0
    np.testing.assert_allclose(index.to_numpy(), manual.to_numpy(), rtol=1e-12)


def test_total_return_index_rejects_unexpected_missing_returns():
    with pytest.raises(ValueError):
        total_return_index(pd.Series([np.nan, 0.01, np.nan, 0.02]))
    with pytest.raises(ValueError):
        total_return_index(pd.Series([0.01, 0.02]))


def test_total_return_trailing_return_is_never_below_price_only(synthetic_raw):
    p = build_processed(synthetic_raw)
    r_tr = trailing_return(total_return_index(p["ret"]), 126).dropna()
    r_px = trailing_return(price_index(p["close"]), 126).dropna()
    assert (r_tr >= r_px - 1e-12).all()
    assert (r_tr - r_px).max() > 0  # dividends raise the total-return trailing return


# --- primary rule -------------------------------------------------------------------------

def test_trailing_return_uses_information_through_t_minus_1():
    index = random_index()
    r = trailing_return(index, 126)
    assert r.iloc[:127].isna().all() and r.iloc[127:].notna().all()
    for t in (127, 250, 499):
        assert r.iloc[t] == pytest.approx(index.iloc[t - 1] / index.iloc[t - 127] - 1, rel=1e-12)


def test_primary_thresholds_are_inclusive_for_sideways():
    r = pd.Series([0.0801, 0.08, 0.0, -0.08, -0.0801, np.nan])
    labels = classify_primary(r, 0.08, -0.08)
    assert labels.iloc[:5].tolist() == ["bull", "sideways", "sideways", "sideways", "bear"]
    assert pd.isna(labels.iloc[5])


def test_primary_rule_on_a_synthetic_path():
    # Flat at 1.0, +10% jump on day 130, then -10% (from the peak) on day 400.
    values = np.ones(600)
    values[130:] = 1.10
    values[400:] = 0.99
    index = pd.Series(values, index=pd.bdate_range("2000-01-03", periods=600))
    labels = primary_regime(index, 126, 0.08, -0.08)
    assert labels.iloc[:127].isna().all()
    assert labels.iloc[130] == "sideways"   # jump happens on day 130: not yet known on day 130
    assert labels.iloc[131] == "bull"       # known from day 131 (uses I_130 / I_4)
    assert labels.iloc[256] == "bull" and labels.iloc[257] == "sideways"
    assert labels.iloc[400] == "sideways" and labels.iloc[401] == "bear"  # 0.99 / 1.10 - 1 = -10%


# --- alternative rule ---------------------------------------------------------------------

def test_alternative_rule_matches_definition():
    index = random_index()
    labels = alternative_regime(index, 200)
    assert labels.iloc[:200].isna().all() and labels.iloc[200:].notna().all()
    for t in (200, 321, 499):
        expected = "bull" if index.iloc[t - 1] > index.iloc[t - 200 : t].mean() else "bear"
        assert labels.iloc[t] == expected


def test_alternative_rule_at_the_average_is_bear():
    index = pd.Series(np.ones(300), index=pd.bdate_range("2000-01-03", periods=300))
    assert (alternative_regime(index, 200).dropna() == "bear").all()


# --- no look-ahead ------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rule",
    [lambda i: primary_regime(i, 126, 0.08, -0.08), lambda i: alternative_regime(i, 200)],
    ids=["primary", "alternative"],
)
@pytest.mark.parametrize("day", [210, 333, 499])
def test_labels_ignore_the_target_day_and_the_future(rule, day):
    index = random_index()
    before = rule(index)
    shocked = index.copy()
    shocked.iloc[day:] *= 3.0  # change day t and everything after it
    after = rule(shocked)
    assert after.iloc[: day + 1].equals(before.iloc[: day + 1])


def test_changing_the_close_on_day_t_does_not_change_its_regime(synthetic_raw, main_cfg):
    t = 450
    revised = synthetic_raw.copy()
    revised.loc[revised.index[t], "close"] *= 1.5
    for kind in ("total_return", "price_only"):
        before = regime_labels(build_processed(synthetic_raw), main_cfg["regimes"], kind)
        after = regime_labels(build_processed(revised), main_cfg["regimes"], kind)
        assert after.iloc[: t + 1].equals(before.iloc[: t + 1])
        assert not after.equals(before)  # the shock does change later labels


# --- episodes and counts ------------------------------------------------------------------

def test_bear_episode_grouping():
    pattern = ["bear"] * 5 + ["bull"] * 62 + ["bear"] * 3 + ["sideways"] * 63 + ["bear"] * 2
    labels = pd.Series(pattern, index=pd.bdate_range("2008-01-01", periods=len(pattern)), dtype=object)
    episodes = bear_episodes(labels, gap=63)
    assert episodes["bear_days"].tolist() == [8, 2]       # 62 days apart: merged; 63 days apart: not
    assert episodes["runs"].tolist() == [2, 1]
    assert episodes["trading_days_spanned"].tolist() == [70, 2]
    assert bear_episodes(labels.replace("bear", "bull"), gap=63).empty


def test_regime_counts_cover_every_labelled_day_without_rebalancing(synthetic_raw, main_cfg):
    labels = regime_labels(build_processed(synthetic_raw), main_cfg["regimes"])
    counts = regime_counts_by_year(labels)
    for definition in ("primary", "alternative"):
        total = counts.loc[counts["definition"] == definition, "n_days"].sum()
        assert total == labels[definition].notna().sum()


# --- regime report ------------------------------------------------------------------------

def test_regime_report_writes_all_outputs(tmp_path, main_cfg):
    import report

    raw = make_raw(n=800)
    data_cfg = make_data_cfg(raw)
    prepare_dataset(data_cfg, root=tmp_path, downloader=lambda *_: raw.copy())
    cfg = dict(main_cfg, data=data_cfg, evaluation={"test_years": [1995]},
               run=dict(main_cfg["run"], output_dir="results"))
    out = report.regime_report(cfg, root=tmp_path)
    expected = {"regime_labels.csv", "regime_counts.csv", "regime_counts_by_year.csv",
                "label_comparison.csv", "bear_episodes.csv", "spy_regimes.png",
                "annual_regime_counts.png", "data_hash.txt"}
    assert expected <= {p.name for p in out.iterdir()}
    counts = pd.read_csv(out / "regime_counts.csv")
    test_primary = counts[(counts["index"] == "total_return") & (counts["period"] == "test")
                          & (counts["definition"] == "primary")]
    assert test_primary["n_days"].sum() == (pd.DatetimeIndex(raw.index).year == 1995).sum()
