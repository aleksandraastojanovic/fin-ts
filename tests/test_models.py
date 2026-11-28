"""Baselines and ARIMA: outputs, selection rule, failure handling, sequential forecasting."""

import numpy as np
import pytest
from statsmodels.tsa.arima.model import ARIMA

from fints.models import arima, baselines
from fints.models.arima import CandidateFit, select_order


def arma_series(n: int = 1500, phi: float = 0.4, theta: float = -0.2, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, 1.0, n + 1)
    y = np.zeros(n + 1)
    for t in range(1, n + 1):
        y[t] = 0.05 + phi * y[t - 1] + e[t] + theta * e[t - 1]
    return y[1:]


# --- baselines ----------------------------------------------------------------------------

def test_zero_forecast(returns, fold_1995, main_cfg):
    p = baselines.zero_forecast(returns, fold_1995, main_cfg).predictions
    assert p.index.equals(fold_1995.test)
    assert (p["predicted_return"] == 0).all() and (p["predicted_direction"] == 0).all()
    assert p["seed"].isna().all()


def test_expanding_mean_uses_all_returns_before_each_day(returns, fold_1995, main_cfg):
    p = baselines.expanding_mean_forecast(returns, fold_1995, main_cfg).predictions["predicted_return"]
    assert p.index.equals(fold_1995.test) and np.isfinite(p).all()
    for day in (fold_1995.test[0], fold_1995.test[100], fold_1995.test[-1]):
        assert p[day] == pytest.approx(returns[returns.index < day].mean(), rel=1e-12)


def test_always_up_is_direction_only(returns, fold_1995, main_cfg):
    p = baselines.always_up_direction(returns, fold_1995, main_cfg).predictions
    assert p.index.equals(fold_1995.test)
    assert (p["predicted_direction"] == 1).all() and p["predicted_return"].isna().all()


# --- ARIMA: fitting and selection ---------------------------------------------------------

def test_fit_candidate_converges_and_reports_aic_on_the_original_scale():
    y = arma_series() / 100  # return-like scale
    scaled = arima.fit_candidate(y * 100, (1, 0, 1), "c", 500, 100.0)
    assert scaled.converged and scaled.error is None
    unscaled = arima.fit_candidate(y, (1, 0, 0), "c", 500, 1.0)
    scaled_ar1 = arima.fit_candidate(y * 100, (1, 0, 0), "c", 500, 100.0)
    assert scaled_ar1.aic == pytest.approx(unscaled.aic, abs=0.5)


def test_fit_candidate_records_errors_instead_of_raising(monkeypatch):
    def broken(*args, **kwargs):
        raise np.linalg.LinAlgError("singular matrix")

    monkeypatch.setattr(arima, "ARIMA", broken)
    fit = arima.fit_candidate(np.zeros(50), (1, 0, 0), "c", 500, 100.0)
    assert not fit.converged and np.isnan(fit.aic) and "LinAlgError" in fit.error


def test_select_order_uses_lowest_aic_among_converged_fits():
    fits = [
        CandidateFit((0, 0, 0), -10.0, True, [], None, 0.0),
        CandidateFit((1, 0, 0), -50.0, False, [], None, 0.0),   # best AIC but not converged
        CandidateFit((0, 0, 1), -20.0, True, ["EstimationWarning: x"], None, 0.0),
        CandidateFit((1, 0, 1), float("nan"), False, [], "error", 0.0),
    ]
    assert select_order(fits).order == (0, 0, 1)
    assert select_order([fits[1], fits[3]]) is None
    tie = [CandidateFit((1, 0, 1), -5.0, True, [], None, 0.0), CandidateFit((0, 0, 1), -5.0, True, [], None, 0.0)]
    assert select_order(tie).order == (0, 0, 1)  # ties go to the smaller order


def test_fold_without_a_converged_fit_produces_no_forecasts(returns, fold_1995, small_cfg, monkeypatch):
    monkeypatch.setattr(arima, "fit_candidate",
                        lambda y, order, *a: CandidateFit(order, float("nan"), False, [], "failed", 0.0))
    result = arima.forecast_fold(returns, fold_1995, small_cfg)
    assert result.failure == "ARIMA: no candidate order converged"
    assert result.predictions.empty and len(result.log) == 4  # failures are logged, not replaced


def test_arima_forecasts_are_finite_and_aligned(returns, fold_1995, small_cfg):
    result = arima.forecast_fold(returns, fold_1995, small_cfg)
    p = result.predictions
    assert result.failure is None and p.index.equals(fold_1995.test)
    assert np.isfinite(p["predicted_return"]).all()
    assert sum(row["selected"] for row in result.log) == 1 and len(result.log) == 4
    assert result.selected["n_train"] == len(fold_1995.final_train)
    assert result.selected["order"][1] == 0 and "const" in result.selected["params_fit_scale"]


# --- ARIMA: sequential forecasting --------------------------------------------------------

def test_sequential_forecasts_equal_one_step_predictions_with_fixed_parameters():
    y = arma_series(n=600)
    fitted = ARIMA(y[:500], order=(1, 0, 1), trend="c").fit(method_kwargs={"maxiter": 500})
    sequential, _ = arima.sequential_forecasts(fitted, y[500:])
    one_step = fitted.apply(y, refit=False).predict(start=500, end=599)  # prediction for t uses y[:t]
    np.testing.assert_allclose(sequential, one_step, rtol=1e-8, atol=1e-10)
