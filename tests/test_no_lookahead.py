"""No look-ahead: fold boundaries, forecasts that ignore r_t and later, ARIMA update order."""

import numpy as np
import pandas as pd
import pytest

from fints.evaluate import FoldResult, make_folds, run_walk_forward
from fints.models import arima, baselines
from fints.regimes import regime_labels
from fints.utils import PROJECT_ROOT, load_config

FORECASTERS = {
    "zero": baselines.zero_forecast,
    "expanding_mean": baselines.expanding_mean_forecast,
    "always_up": baselines.always_up_direction,
    "arima": arima.forecast_fold,
}


# --- folds --------------------------------------------------------------------------------

def _check_folds(folds):
    for f in folds:
        assert f.tuning_train.max() < f.validation.min()
        assert f.validation.max() < f.test.min()
        assert (f.validation.year == f.test_year - 1).all() and (f.test.year == f.test_year).all()
        assert f.final_train.equals(f.tuning_train.append(f.validation))
        assert f.final_train.max() < f.test.min() and f.test.intersection(f.final_train).empty


def test_fold_boundaries_for_every_test_year():
    dates = pd.bdate_range("1993-02-01", "2025-12-31")
    folds = make_folds(dates, list(range(2005, 2026)))
    assert len(folds) == 21
    _check_folds(folds)
    first = folds[0]
    assert first.tuning_train[0] == pd.Timestamp("1993-02-01")
    assert first.tuning_train[-1] == pd.Timestamp("2003-12-31")
    assert (first.validation.year == 2004).all()
    assert first.final_train[-1] == pd.Timestamp("2004-12-31")
    assert first.test[0] == pd.Timestamp("2005-01-03") and first.test[-1] == pd.Timestamp("2005-12-30")


MAIN = load_config(PROJECT_ROOT / "configs" / "main.yaml")


@pytest.mark.skipif(not (PROJECT_ROOT / MAIN["data"]["processed_path"]).exists(), reason="dataset not downloaded")
def test_fold_boundaries_on_the_real_dataset():
    from fints.data import load_processed

    returns = load_processed(MAIN["data"])["ret"].dropna()
    folds = make_folds(pd.DatetimeIndex(returns.index), MAIN["evaluation"]["test_years"])
    _check_folds(folds)
    assert folds[0].tuning_train[0] == pd.Timestamp("1993-02-01")  # first return (after 1993-01-29)
    assert sum(len(f.test) for f in folds) == int(returns.index.year.isin(range(2005, 2026)).sum())


def test_folds_require_training_and_validation_years():
    with pytest.raises(ValueError, match="not enough data"):
        make_folds(pd.bdate_range("1993-02-01", "1996-12-31"), [1994])


# --- forecasts ignore r_t and everything after it -----------------------------------------

@pytest.mark.parametrize("name", list(FORECASTERS))
def test_forecast_for_day_t_does_not_change_when_r_t_or_later_changes(name, returns, fold_1995, small_cfg):
    forecast = FORECASTERS[name]
    if name == "arima":
        # Force AR(1): on i.i.d. synthetic returns AIC picks a constant model, whose forecasts
        # never react to new data, and the "later forecasts change" check below would be vacuous.
        small_cfg["models"]["arima"].update(p_values=[1], q_values=[0])
    visible = returns.loc[: fold_1995.test[-1]]
    before = forecast(visible, fold_1995, small_cfg).predictions
    day = fold_1995.test[120]
    shocked = visible.copy()
    shocked.loc[day:] = shocked.loc[day:] * 10 + 0.05
    after = forecast(shocked, fold_1995, small_cfg).predictions
    pd.testing.assert_frame_equal(after.loc[:day], before.loc[:day], check_exact=True)
    if name in ("expanding_mean", "arima"):
        assert not after.equals(before)  # later forecasts do react, so the test is not vacuous


def test_arima_order_and_parameters_ignore_test_year_values(returns, fold_1995, small_cfg):
    before = arima.forecast_fold(returns.loc[: fold_1995.test[-1]], fold_1995, small_cfg)
    shocked = returns.loc[: fold_1995.test[-1]].copy()
    shocked.loc[fold_1995.test] = np.random.default_rng(1).normal(0, 0.05, len(fold_1995.test))
    after = arima.forecast_fold(shocked, fold_1995, small_cfg)
    assert after.selected["order"] == before.selected["order"]
    assert after.selected["params_fit_scale"] == before.selected["params_fit_scale"]
    assert [r["aic"] for r in after.log] == [r["aic"] for r in before.log]


class RecordingResults:
    """Stand-in for statsmodels results: records the order of forecast and append calls."""

    def __init__(self, history, events):
        self.history, self.events = list(history), events

    def forecast(self, steps):
        self.events.append(("forecast", len(self.history)))
        return np.array([self.history[-1]])  # naive: last observed value

    def append(self, new, refit):
        assert refit is False
        self.events.append(("append", float(new[0])))
        return RecordingResults(self.history + list(new), self.events)


def test_arima_appends_each_actual_only_after_its_forecast():
    events = []
    forecasts, _ = arima.sequential_forecasts(RecordingResults([0.5], events), np.array([1.0, 2.0, 3.0]))
    assert events == [("forecast", 1), ("append", 1.0), ("forecast", 2), ("append", 2.0), ("forecast", 3)]
    assert forecasts.tolist() == [0.5, 1.0, 2.0]  # day i's forecast only knows values before day i


# --- the walk-forward loop ----------------------------------------------------------------

def test_models_never_receive_data_after_the_test_year(returns, small_cfg, synthetic_raw):
    seen = []

    def spy(visible, fold, cfg):
        seen.append((fold.test_year, visible.index.max(), fold.final_train.max(), fold.test.min()))
        return baselines.zero_forecast(visible, fold, cfg)

    labels = pd.DataFrame({"primary": "bull", "alternative": "bull"}, index=returns.index)
    run_walk_forward(returns, labels, small_cfg, {"spy": spy}, [1995, 1996])
    for year, last_visible, last_train, first_test in seen:
        assert last_visible.year == year and last_train < first_test


def test_walk_forward_rows_are_aligned_with_actuals_and_regimes(returns, small_cfg):
    from conftest import make_raw
    from fints.data import build_processed

    processed = build_processed(make_raw(n=900))
    labels = regime_labels(processed, small_cfg["regimes"])
    out = run_walk_forward(returns, labels, small_cfg,
                           {k: v for k, v in FORECASTERS.items() if k != "arima"}, [1995])
    p = out.predictions
    assert set(p["model"]) == {"zero", "expanding_mean", "always_up"}
    assert (pd.DatetimeIndex(p["date"]).year == 1995).all() and (p["test_year"] == 1995).all()
    np.testing.assert_array_equal(p["actual"].to_numpy(), returns.reindex(p["date"]).to_numpy())
    assert (p["primary_regime"].to_numpy() == labels["primary"].reindex(p["date"]).to_numpy()).all()
    assert (p["alternative_regime"].to_numpy() == labels["alternative"].reindex(p["date"]).to_numpy()).all()
    assert p.groupby("model").size().eq(int((returns.index.year == 1995).sum())).all()


def test_forecasts_outside_the_test_year_are_rejected(returns, small_cfg):
    def leaky(visible, fold, cfg):
        return FoldResult.from_returns(pd.Series(0.0, index=fold.final_train[-5:].append(fold.test)))

    labels = pd.DataFrame({"primary": "bull", "alternative": "bull"}, index=returns.index)
    with pytest.raises(ValueError, match="outside test year"):
        run_walk_forward(returns, labels, small_cfg, {"leaky": leaky}, [1995])


# --- neural networks ----------------------------------------------------------------------

NEURAL = ["lstm", "transformer"]


def _neural(name):
    from fints.models import lstm, transformer

    return {"lstm": lstm.forecast_fold, "transformer": transformer.forecast_fold}[name]


@pytest.mark.parametrize("name", NEURAL)
def test_neural_forecast_for_day_t_ignores_r_t_and_later(name, returns, fold_1995, nn_cfg):
    forecast = _neural(name)
    visible = returns.loc[: fold_1995.test[-1]]
    before = forecast(visible, fold_1995, nn_cfg)
    day = fold_1995.test[120]
    shocked = visible.copy()
    shocked.loc[day:] = shocked.loc[day:] * 10 + 0.05
    after = forecast(shocked, fold_1995, nn_cfg)
    # Each date appears once per seed plus once for the ensemble, so filter rather than slice.
    a, b = after.predictions, before.predictions
    pd.testing.assert_frame_equal(a[a.index <= day], b[b.index <= day], check_exact=True)
    assert not a.equals(b)


@pytest.mark.parametrize("name", NEURAL)
def test_neural_test_year_is_never_used_for_tuning_scaling_or_training(name, returns, fold_1995, nn_cfg):
    forecast = _neural(name)
    visible = returns.loc[: fold_1995.test[-1]]
    before = forecast(visible, fold_1995, nn_cfg).selected
    shocked = visible.copy()
    shocked.loc[fold_1995.test] = np.random.default_rng(5).normal(0, 0.05, len(fold_1995.test))
    after = forecast(shocked, fold_1995, nn_cfg).selected
    grid_keys = list(nn_cfg["models"][name]["grid"])
    for key in ("candidates", *grid_keys, "epochs", "tuning_scaler", "final_scaler", "n_train_final"):
        assert after[key] == before[key], key  # validation losses, early stopping, scalers unchanged
    assert pd.Timestamp(before["train_target_last_date"]) < fold_1995.test[0]


@pytest.mark.parametrize("name", NEURAL)
def test_validation_year_is_not_used_to_fit_the_tuning_scaler(name, returns, fold_1995, nn_cfg):
    forecast = _neural(name)
    visible = returns.loc[: fold_1995.test[-1]]
    before = forecast(visible, fold_1995, nn_cfg).selected
    shocked = visible.copy()
    shocked.loc[fold_1995.validation] = shocked.loc[fold_1995.validation] * 3
    after = forecast(shocked, fold_1995, nn_cfg).selected
    assert after["tuning_scaler"] == before["tuning_scaler"]
    assert after["final_scaler"] != before["final_scaler"]  # Y-1 is final training data, by design
