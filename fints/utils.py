"""Shared helpers: project paths and configuration loading."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_SECTIONS = (
    "run",
    "data",
    "target",
    "regimes",
    "evaluation",
    "models",
    "training",
    "statistical_tests",
)
CONFIG_RUN_TYPES = ("final", "smoke")
KNOWN_MODELS = ("zero", "expanding_mean", "always_up", "arima", "lstm", "transformer")
REGIME_GROUPS = (
    "primary.bull",
    "primary.sideways",
    "primary.bear",
    "alternative.bull",
    "alternative.bear",
)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and check the invariants the experiment relies on."""
    with Path(path).open() as f:
        cfg = yaml.safe_load(f)
    validate_config(cfg)
    return cfg


def _as_date(value: str | date) -> date:
    return value if isinstance(value, date) else date.fromisoformat(value)


def validate_config(cfg: dict[str, Any]) -> None:
    """Raise ValueError if the config is incomplete or internally inconsistent."""
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"config is missing sections: {missing}")

    run_type = cfg["run"]["run_type"]
    if run_type not in CONFIG_RUN_TYPES:
        raise ValueError(f"run.run_type must be one of {CONFIG_RUN_TYPES}, got {run_type!r}")

    data = cfg["data"]
    start = _as_date(data["start"])
    end = _as_date(data["end_inclusive"])
    if _as_date(data["download_end_exclusive"]) != end + timedelta(days=1):
        raise ValueError("data.download_end_exclusive must be the day after data.end_inclusive")
    if not start <= _as_date(data["expected_first_date"]) <= end:
        raise ValueError("data.expected_first_date must lie between data.start and data.end_inclusive")
    if data["return_formula"] != "total_return" or cfg["regimes"]["index"] != "total_return":
        raise ValueError("only the approved total-return target and regime index are supported")

    years = cfg["evaluation"]["test_years"]
    if not years or years != sorted(set(years)):
        raise ValueError("evaluation.test_years must be non-empty, sorted and unique")
    # Neural models need a training period before Y-1 and Y-1 itself for validation.
    if years[0] < start.year + 2 or years[-1] > end.year:
        raise ValueError(
            f"evaluation.test_years must lie in [{start.year + 2}, {end.year}], got {years}"
        )

    primary = cfg["regimes"]["primary"]
    if not primary["bear_below"] < primary["bull_above"]:
        raise ValueError("regimes.primary.bear_below must be below bull_above")

    unknown = set(cfg["models"]["enabled"]) - set(KNOWN_MODELS)
    if unknown:
        raise ValueError(f"unknown models in models.enabled: {sorted(unknown)}")

    seeds = cfg["training"]["seeds"]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("training.seeds must be non-empty and unique")

    tests = cfg["statistical_tests"]
    groups = tests["descriptive_only_groups"] + tests["exploratory_groups"]
    unknown_groups = set(groups) - set(REGIME_GROUPS)
    if unknown_groups:
        raise ValueError(f"unknown regime groups: {sorted(unknown_groups)}")
    if set(tests["descriptive_only_groups"]) & set(tests["exploratory_groups"]):
        raise ValueError("a regime group cannot be both descriptive-only and exploratory")
