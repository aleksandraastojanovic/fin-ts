"""Rolling windows and scaling: dimensions, target alignment, training-only scalers."""

import numpy as np
import pandas as pd
import pytest

from fints.features import fit_scaler, make_windows, window_dataset


def test_window_dimensions_and_target_alignment():
    values = np.arange(10, dtype=float)
    X, y = make_windows(values, np.array([3, 7, 9]), window=3)
    assert X.shape == (3, 3, 1) and y.shape == (3,)
    np.testing.assert_array_equal(X[0, :, 0], [0, 1, 2])
    np.testing.assert_array_equal(X[2, :, 0], [6, 7, 8])
    np.testing.assert_array_equal(y, [3, 7, 9])


def test_the_target_day_is_never_part_of_its_own_input():
    values = np.random.default_rng(0).normal(size=200)  # all values distinct
    positions = np.arange(20, 200)
    X, y = make_windows(values, positions, window=20)
    for k, i in enumerate(positions):
        assert X[k, -1, 0] == np.float32(values[i - 1])   # the window ends the day before
        assert np.float32(values[i]) not in X[k, :, 0]


def test_targets_without_a_full_window_are_rejected_or_dropped():
    with pytest.raises(ValueError):
        make_windows(np.arange(10.0), np.array([2]), window=3)
    dates = pd.bdate_range("2000-01-03", periods=30)
    returns = pd.Series(np.linspace(-0.01, 0.01, 30), index=dates)
    scaler = fit_scaler(returns, dates)
    X, y, kept = window_dataset(returns, scaler, dates, window=5)
    assert len(kept) == 25 and kept[0] == dates[5] and X.shape == (25, 5, 1)


def test_windows_are_scaled_with_the_given_scaler():
    dates = pd.bdate_range("2000-01-03", periods=50)
    returns = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 50), index=dates)
    scaler = fit_scaler(returns, dates[:30])
    X, y, kept = window_dataset(returns, scaler, dates[30:], window=4)
    expected = (returns.loc[kept] - scaler.mean_[0]) / scaler.scale_[0]
    np.testing.assert_allclose(y, expected.to_numpy(), rtol=1e-6)


def test_scaler_uses_training_dates_only():
    dates = pd.bdate_range("2000-01-03", periods=100)
    returns = pd.Series(np.random.default_rng(2).normal(0.0, 0.01, 100), index=dates)
    train = dates[:60]
    scaler = fit_scaler(returns, train)
    assert scaler.mean_[0] == pytest.approx(returns[:60].mean())
    assert scaler.scale_[0] == pytest.approx(returns[:60].std(ddof=0))
    changed = returns.copy()
    changed.iloc[60:] = 5.0  # validation/test values must not matter
    refit = fit_scaler(changed, train)
    assert refit.mean_[0] == scaler.mean_[0] and refit.scale_[0] == scaler.scale_[0]
