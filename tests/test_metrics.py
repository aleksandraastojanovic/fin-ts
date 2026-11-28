"""Metrics: hand-calculated examples and edge cases."""

import numpy as np
import pandas as pd
import pytest

from fints.metrics import common_dates, directional_outcomes, mae, rmse, rmse_skill, summarize

ACTUAL = np.array([0.01, -0.02, 0.03])


def test_rmse_and_mae_hand_example():
    predicted = np.array([0.0, -0.01, 0.01])  # errors 0.01, -0.01, 0.02
    assert rmse(ACTUAL, predicted) == pytest.approx(np.sqrt((1e-4 + 1e-4 + 4e-4) / 3))
    assert mae(ACTUAL, predicted) == pytest.approx((0.01 + 0.01 + 0.02) / 3)


def test_perfect_predictions():
    assert rmse(ACTUAL, ACTUAL) == 0.0 and mae(ACTUAL, ACTUAL) == 0.0
    assert rmse_skill(ACTUAL, ACTUAL) == 1.0
    assert directional_outcomes(ACTUAL, np.sign(ACTUAL))["directional_accuracy"] == 1.0


def test_zero_predictions_have_zero_skill_and_no_directional_accuracy():
    zeros = np.zeros_like(ACTUAL)
    assert rmse_skill(ACTUAL, zeros) == 0.0
    out = directional_outcomes(ACTUAL, np.sign(zeros))
    assert out["n_no_call"] == 3 and out["n_correct"] == 0
    assert np.isnan(out["directional_accuracy"])  # N/A, not 0


def test_negative_skill():
    # Predicting the opposite doubles every error: RMSE = 2 * RMSE_zero, so skill = -1.
    assert rmse_skill(ACTUAL, -ACTUAL) == pytest.approx(-1.0)


def test_zero_realised_returns_are_excluded_from_directional_accuracy():
    out = directional_outcomes([0.01, 0.0, -0.02], [1, 1, 1])
    assert out == {"n_directional": 2, "n_no_call": 0, "n_correct": 1, "directional_accuracy": 0.5}


def test_zero_forecasts_are_never_counted_as_correct():
    out = directional_outcomes([0.01, -0.01], np.sign([0.0, -0.005]))
    assert out == {"n_directional": 2, "n_no_call": 1, "n_correct": 1, "directional_accuracy": 0.5}


def test_empty_samples_return_nan_without_errors():
    assert np.isnan(rmse([], [])) and np.isnan(mae([], [])) and np.isnan(rmse_skill([], []))
    out = directional_outcomes([], [])
    assert out["n_directional"] == 0 and np.isnan(out["directional_accuracy"])


def test_skill_is_undefined_when_all_actuals_are_zero():
    assert np.isnan(rmse_skill([0.0, 0.0], [0.01, -0.01]))


def test_directions_must_not_be_missing():
    with pytest.raises(ValueError):
        directional_outcomes([0.01], [np.nan])


def _predictions():
    dates = pd.bdate_range("2005-01-03", periods=4)
    actual = [0.01, -0.02, 0.03, 0.0]
    primary = ["bull", "bear", "bull", "sideways"]
    rows = []
    for model, preds in (("zero", [0.0] * 4), ("arima", [0.002, 0.001, -0.001, None])):
        for d, a, p, r in zip(dates, actual, preds, primary):
            if p is None:
                continue  # arima has no forecast on the last date
            rows.append({"date": d, "model": model, "seed": pd.NA, "actual": a, "predicted_return": p,
                         "predicted_direction": np.sign(p), "primary_regime": r, "alternative_regime": "bull"})
    for d, a, r in zip(dates, actual, primary):
        rows.append({"date": d, "model": "always_up", "seed": pd.NA, "actual": a, "predicted_return": np.nan,
                     "predicted_direction": 1.0, "primary_regime": r, "alternative_regime": "bull"})
    df = pd.DataFrame(rows)
    df["seed"] = df["seed"].astype("Int64")
    return df


def test_summarize_uses_only_dates_shared_by_all_models():
    preds = _predictions()
    assert len(common_dates(preds)) == 3
    m = summarize(preds)
    assert (m.loc[m["regime"] == "all", "n_obs"] == 3).all()
    arima_all = m[(m["model"] == "arima") & (m["regime"] == "all")].iloc[0]
    assert arima_all["rmse"] == pytest.approx(rmse([0.01, -0.02, 0.03], [0.002, 0.001, -0.001]))
    bear = m[(m["model"] == "arima") & (m["definition"] == "primary") & (m["regime"] == "bear")].iloc[0]
    assert bear["n_obs"] == 1


def test_summarize_marks_not_applicable_metrics_as_nan():
    m = summarize(_predictions()).set_index(["model", "regime", "definition"])
    assert np.isnan(m.loc[("always_up", "all", "all"), "rmse"])          # no return forecast
    assert np.isnan(m.loc[("zero", "all", "all"), "directional_accuracy"])  # no directional call
    assert m.loc[("always_up", "all", "all"), "directional_accuracy"] == pytest.approx(2 / 3)
    assert m.loc[("zero", "all", "all"), "rmse_skill"] == 0.0
