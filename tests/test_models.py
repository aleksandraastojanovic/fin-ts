"""Baselines, ARIMA and the neural models: outputs, selection rules, failure handling,
sequential forecasting, training and reproducibility."""

import numpy as np
import pytest
import torch
from statsmodels.tsa.arima.model import ARIMA

from fints.features import make_windows
from fints.models import arima, baselines, lstm, transformer
from fints.models.arima import CandidateFit, select_order
from fints.reproducibility import set_seed
from fints.training import (
    count_parameters,
    load_model,
    median_epoch,
    predict,
    save_model,
    select_configuration,
    train,
)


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


# --- LSTM ---------------------------------------------------------------------------------

def ar_windows(n: int = 1000, window: int = 10, phi: float = 0.8, seed: int = 0):
    """Windows of a strongly autocorrelated series, so there is something to learn."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    return make_windows(x, np.arange(window, n), window)


FIT = dict(learning_rate=0.01, batch_size=32)


def test_lstm_input_output_shapes_and_parameter_count():
    model = lstm.LSTMForecaster(hidden_dim=32, num_layers=2, dropout=0.2)
    assert model(torch.randn(8, 20, 1)).shape == (8,)
    assert count_parameters(model) == 12_961  # 4,480 + 8,448 (two LSTM layers) + 33 (linear head)


def test_lstm_trains_on_cpu_and_learns_a_simple_pattern():
    X, y = ar_windows()
    set_seed(0)
    model = lstm.LSTMForecaster(8, 2, 0.0)
    out = train(model, (X, y), None, epochs=15, patience=None, seed=0, **FIT)
    assert next(model.parameters()).device.type == "cpu"
    assert out.history[-1]["train_loss"] < 0.8 * float(np.var(y))  # better than predicting the mean
    assert np.isfinite(predict(model, X)).all()


def test_early_stopping_keeps_the_best_epoch():
    X, y = ar_windows(seed=1)
    X_val, _ = ar_windows(n=300, seed=2)
    y_val = np.random.default_rng(3).normal(size=len(X_val)).astype(np.float32)  # unlearnable
    set_seed(1)
    model = lstm.LSTMForecaster(8, 2, 0.0)
    out = train(model, (X, y), (X_val, y_val), epochs=40, patience=3, seed=1, **FIT)
    val_losses = [row["val_loss"] for row in out.history]
    assert out.best_epoch == int(np.argmin(val_losses)) + 1
    assert len(out.history) in (40, out.best_epoch + 3)
    restored = float(np.mean((predict(model, X_val) - y_val) ** 2))
    assert restored == pytest.approx(out.best_val_loss, rel=1e-6)  # best weights restored


def test_without_validation_training_runs_exactly_the_given_epochs():
    X, y = ar_windows(n=200)
    set_seed(0)
    out = train(lstm.LSTMForecaster(4, 2, 0.2), (X, y), None, epochs=4, patience=None, seed=0, **FIT)
    assert len(out.history) == 4 and out.best_epoch == 4 and np.isnan(out.best_val_loss)


def _trained_predictions(seed: int):
    X, y = ar_windows(n=300)
    set_seed(seed)
    model = lstm.LSTMForecaster(8, 2, 0.2)
    train(model, (X, y), None, epochs=3, patience=None, seed=seed, **FIT)
    return predict(model, X)


def test_same_seed_reproduces_predictions_and_different_seeds_differ():
    np.testing.assert_array_equal(_trained_predictions(7), _trained_predictions(7))
    assert not np.array_equal(_trained_predictions(7), _trained_predictions(8))


def test_save_and_load_reproduce_the_same_predictions(tmp_path):
    X, y = ar_windows(n=300)
    set_seed(3)
    model = lstm.LSTMForecaster(8, 2, 0.2)
    train(model, (X, y), None, epochs=2, patience=None, seed=3, **FIT)
    save_model(model, tmp_path / "lstm.pt")
    loaded = load_model(lstm.LSTMForecaster(8, 2, 0.2), tmp_path / "lstm.pt")
    np.testing.assert_array_equal(predict(loaded, X), predict(model, X))


def test_configuration_selection_and_epoch_rule():
    candidates = [{"config": {"window": 20}, "mean_val_mse": 2.0},
                  {"config": {"window": 60}, "mean_val_mse": 1.0},
                  {"config": {"window": 90}, "mean_val_mse": 1.0}]
    assert select_configuration(candidates)["config"] == {"window": 60}  # tie: earlier one
    assert median_epoch([3, 7, 5, 9, 4]) == 5
    assert median_epoch([2, 3]) == 3  # rounded up


# --- Transformer --------------------------------------------------------------------------

@pytest.mark.parametrize("window, n_params", [(20, 68_417), (60, 70_977)])
def test_transformer_input_output_shapes_and_parameter_count(window, n_params):
    model = transformer.TransformerForecaster(window, d_model=64, nhead=4, num_layers=2,
                                              dim_feedforward=128, dropout=0.1)
    assert model(torch.randn(8, window, 1)).shape == (8,)
    # input projection 128 + positions window*64 + two encoder layers 2*33,472 + head 65
    assert count_parameters(model) == n_params
    with pytest.raises(ValueError, match="windows of length"):
        model(torch.randn(8, window + 1, 1))


def test_transformer_layers_are_initialised_independently():
    set_seed(0)
    model = transformer.TransformerForecaster(10, 16, 2, 2, 32, 0.1)
    assert not torch.equal(model.layers[0].linear1.weight, model.layers[1].linear1.weight)


def test_transformer_causal_mask_hides_later_positions():
    set_seed(0)
    model = transformer.TransformerForecaster(12, 16, 2, 2, 32, 0.1).eval()
    x = torch.randn(4, 12, 1)
    changed = x.clone()
    changed[:, 7] += 3.0
    with torch.no_grad():
        before, after = model.encode(x), model.encode(changed)
    torch.testing.assert_close(after[:, :7], before[:, :7], rtol=0, atol=0)  # positions 0..6 unaffected
    assert not torch.allclose(after[:, 7:], before[:, 7:])                    # so the check is not vacuous


def test_transformer_trains_on_cpu_and_learns_a_simple_pattern():
    X, y = ar_windows()
    set_seed(0)
    model = transformer.TransformerForecaster(10, 16, 2, 2, 32, 0.0)
    out = train(model, (X, y), None, epochs=15, patience=None, seed=0, **FIT)
    assert next(model.parameters()).device.type == "cpu"
    assert out.history[-1]["train_loss"] < 0.8 * float(np.var(y))  # better than predicting the mean
    assert np.isfinite(predict(model, X)).all()


def _trained_transformer(seed: int):
    X, y = ar_windows(n=300)
    set_seed(seed)
    model = transformer.TransformerForecaster(10, 16, 2, 2, 32, 0.1)
    train(model, (X, y), None, epochs=3, patience=None, seed=seed, **FIT)
    return model, X


def test_transformer_same_seed_reproduces_predictions_and_different_seeds_differ():
    first, X = _trained_transformer(7)
    again, _ = _trained_transformer(7)
    other, _ = _trained_transformer(8)
    np.testing.assert_array_equal(predict(first, X), predict(again, X))
    assert not np.array_equal(predict(first, X), predict(other, X))


def test_transformer_save_and_load_reproduce_the_same_predictions(tmp_path):
    model, X = _trained_transformer(3)
    save_model(model, tmp_path / "transformer.pt")
    loaded = load_model(transformer.TransformerForecaster(10, 16, 2, 2, 32, 0.1), tmp_path / "transformer.pt")
    np.testing.assert_array_equal(predict(loaded, X), predict(model, X))


# --- both neural models -------------------------------------------------------------------

@pytest.mark.parametrize("name", ["lstm", "transformer"])
def test_forecasting_all_windows_at_once_matches_one_window_at_a_time(name):
    set_seed(0)
    model = (lstm.LSTMForecaster(8, 2, 0.2) if name == "lstm"
             else transformer.TransformerForecaster(10, 16, 2, 2, 32, 0.1))
    X = np.random.default_rng(0).normal(size=(200, 10, 1)).astype(np.float32)
    together = predict(model, X)
    one_by_one = np.concatenate([predict(model, X[i : i + 1]) for i in range(len(X))])
    np.testing.assert_allclose(together, one_by_one, rtol=0, atol=1e-5)  # float32 rounding only


GRID_KEYS = {"lstm": {"window", "hidden_dim"}, "transformer": {"window"}}
FORECAST_FOLD = {"lstm": lstm.forecast_fold, "transformer": transformer.forecast_fold}


@pytest.mark.parametrize("name", ["lstm", "transformer"])
def test_neural_fold_returns_seed_and_ensemble_forecasts(name, returns, fold_1995, nn_cfg):
    result = FORECAST_FOLD[name](returns, fold_1995, nn_cfg)
    p = result.predictions
    seeds = p[p["seed"].notna()]
    ensemble = p[p["seed"].isna()]
    assert sorted(seeds["seed"].unique()) == [1, 2]
    assert ensemble.index.equals(fold_1995.test)
    assert np.isfinite(p["predicted_return"]).all()
    by_date = seeds.groupby(level=0)["predicted_return"].mean()
    np.testing.assert_allclose(ensemble["predicted_return"], by_date.loc[ensemble.index], rtol=1e-12)

    s = result.selected
    assert GRID_KEYS[name] | {"epochs", "n_params", "candidates", "seeds"} <= set(s)
    assert len(s["candidates"]) == 2 and s["seeds"] == [1, 2]
    final_rows = [r for r in result.log if r["stage"] == "final"]
    assert len(final_rows) == s["epochs"] * 2  # each seed trained exactly `epochs` epochs
    assert {r["stage"] for r in result.log} == {"tuning", "final"}
    assert {r["model"] for r in result.log} == {name}
