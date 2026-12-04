"""The configs encode the predeclared methodology; these tests guard against silent edits."""

from pathlib import Path

import pytest
import yaml

from fints.utils import PROJECT_ROOT, load_config

MAIN = PROJECT_ROOT / "configs" / "main.yaml"
SMOKE = PROJECT_ROOT / "configs" / "smoke.yaml"


def _key_paths(d, prefix=""):
    paths = set()
    for k, v in d.items():
        path = f"{prefix}.{k}" if prefix else k
        paths.add(path)
        if isinstance(v, dict):
            paths |= _key_paths(v, path)
    return paths


def test_main_config_matches_predeclared_design():
    cfg = load_config(MAIN)
    assert cfg["run"]["run_type"] == "final"

    data = cfg["data"]
    assert data["ticker"] == "SPY"
    assert (data["start"], data["expected_first_date"]) == ("1993-01-01", "1993-01-29")
    assert (data["end_inclusive"], data["download_end_exclusive"]) == ("2025-12-31", "2026-01-01")
    assert data["auto_adjust"] is False
    assert data["return_formula"] == "total_return"
    assert data["yahoo_check_tolerance"] == 1e-5

    assert cfg["evaluation"]["test_years"] == list(range(2005, 2026))

    regimes = cfg["regimes"]
    assert regimes["index"] == "total_return"
    primary = regimes["primary"]
    assert (primary["lookback"], primary["bull_above"], primary["bear_below"]) == (126, 0.08, -0.08)
    assert regimes["alternative"]["ma_window"] == 200
    assert regimes["bear_episode_gap"] == 63

    arima = cfg["models"]["arima"]
    assert arima["d"] == 0
    assert arima["p_values"] == arima["q_values"] == [0, 1, 2, 3]
    assert (arima["trend"], arima["fit_scale"], arima["maxiter"]) == ("c", 100, 500)
    assert cfg["models"]["lstm"]["grid"] == {"window": [20, 60], "hidden_dim": [32, 64]}
    lstm = cfg["models"]["lstm"]
    assert (lstm["num_layers"], lstm["dropout"]) == (2, 0.2)
    transformer = cfg["models"]["transformer"]
    assert transformer["grid"] == {"window": [20, 60]}
    assert (transformer["num_layers"], transformer["d_model"], transformer["nhead"]) == (2, 64, 4)
    assert (transformer["dim_feedforward"], transformer["dropout"]) == (128, 0.1)

    training = cfg["training"]
    assert training["seeds"] == [42, 123, 2024, 7, 99]
    assert training["device"] == "cpu"
    assert (training["max_epochs"], training["early_stopping_patience"]) == (100, 10)
    assert training["hyperparameter_selection"] == "shared_across_seeds"
    assert training["epoch_rule"] == "median_best_epoch"

    tests = cfg["statistical_tests"]
    assert tests["regime_inference"] == "calendar_preserving"
    assert tests["descriptive_only_groups"] == ["primary.bear"]
    assert tests["exploratory_groups"] == ["alternative.bull", "alternative.bear"]
    dm = tests["diebold_mariano"]
    assert (dm["hac_kernel"], dm["hac_lag"], dm["reference"]) == ("bartlett", 5, "normal")
    assert dm["sensitivity_lags"] == [0, 10, 20]
    assert "hln_correction" not in dm
    boot = tests["bootstrap"]
    assert boot["metrics"] == ["rmse_skill"]
    assert (boot["block_length"], boot["sensitivity_block_lengths"]) == (20, [10, 40])


def test_smoke_config_is_labelled_and_has_same_keys_as_main():
    main = yaml.safe_load(MAIN.read_text())
    smoke = load_config(SMOKE)
    assert smoke["run"]["run_type"] == "smoke"
    assert smoke["evaluation"]["test_years"] == [2005]
    # Same structure, so a smoke run can never silently fall back to a missing parameter.
    assert _key_paths(smoke) == _key_paths(main)
    # Smoke runs use the same dataset and regime rules as the final experiment.
    assert smoke["data"] == main["data"]
    assert smoke["regimes"] == main["regimes"]


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("run", "run_type"), "debug", "run_type"),
        (("data", "download_end_exclusive"), "2025-12-31", "day after"),
        (("data", "expected_first_date"), "1992-12-31", "expected_first_date"),
        (("data", "return_formula"), "price_only", "total-return"),
        (("regimes", "index"), "price_only", "total-return"),
        (("evaluation", "test_years"), [2006, 2005], "sorted"),
        (("evaluation", "test_years"), [1994], "must lie in"),
        (("regimes", "primary", "bear_below"), 0.10, "below"),
        (("models", "enabled"), ["zero", "xgboost"], "unknown models"),
        (("training", "seeds"), [42, 42], "unique"),
        (("statistical_tests", "descriptive_only_groups"), ["primary.crash"], "unknown regime groups"),
        (("statistical_tests", "exploratory_groups"), ["primary.bear"], "both"),
    ],
)
def test_invalid_configs_are_rejected(tmp_path: Path, path, value, message):
    cfg = yaml.safe_load(MAIN.read_text())
    node = cfg
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=message):
        load_config(bad)
