"""Run the walk-forward forecasting experiment.

Usage:
    python run.py --config configs/main.yaml                  # final experiment
    python run.py --config configs/smoke.yaml                 # smoke test (not results)
    python run.py --config configs/main.yaml --models zero arima --years 2012 2013

Restricting --models or --years produces a partial run that is labelled "debug" in its
outputs and must never be reported as the final experiment. Every run writes to a new
results/<run_type>-<UTC timestamp>/ directory; existing runs are never overwritten.
This script prints no performance numbers; they are saved to metrics.csv.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from fints.data import load_processed, read_metadata
from fints.evaluate import ForecastFunction, run_walk_forward
from fints.metrics import common_dates, summarize
from fints.models import arima, baselines, lstm, transformer
from fints.regimes import regime_counts_by_year, regime_labels
from fints.reproducibility import environment_info, git_info
from fints.utils import KNOWN_MODELS, PROJECT_ROOT, load_config

FORECASTERS: dict[str, ForecastFunction] = {
    "zero": baselines.zero_forecast,
    "expanding_mean": baselines.expanding_mean_forecast,
    "always_up": baselines.always_up_direction,
    "arima": arima.forecast_fold,
    "lstm": lstm.forecast_fold,
    "transformer": transformer.forecast_fold,
}
NEURAL_MODELS = ("lstm", "transformer")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Walk-forward evaluation of daily return forecasting models across market regimes."
    )
    parser.add_argument(
        "--config", default="configs/main.yaml", help="YAML configuration file (default: %(default)s)"
    )
    parser.add_argument(
        "--models", nargs="+", choices=KNOWN_MODELS, help="run only these models (debug run)"
    )
    parser.add_argument(
        "--years", nargs="+", type=int, help="run only these test years (debug run)"
    )
    return parser.parse_args(argv)


def resolve_run(cfg: dict[str, Any], models: list[str] | None, years: list[int] | None):
    """Return (models, years, run_type, overrides); partial final runs become "debug"."""
    all_models, all_years = cfg["models"]["enabled"], cfg["evaluation"]["test_years"]
    models, years = list(models or all_models), sorted(years or all_years)
    unknown_years = sorted(set(years) - set(all_years))
    if unknown_years:
        raise ValueError(f"--years must be among the configured test years; got {unknown_years}")
    missing = [m for m in models if m not in FORECASTERS]
    if missing:
        raise NotImplementedError(
            f"not implemented yet: {missing}. Select implemented models with --models "
            f"({' '.join(FORECASTERS)})."
        )
    overrides = {}
    if models != all_models:
        overrides["models"] = models
    if years != all_years:
        overrides["years"] = years
    base = cfg["run"]["run_type"]
    run_type = "smoke" if base == "smoke" else ("debug" if overrides else "final")
    return models, years, run_type, overrides


def create_run_dir(output_dir: Path, run_type: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    for suffix in [""] + [f"-{i}" for i in range(2, 100)]:
        path = output_dir / f"{run_type}-{stamp}{suffix}"
        try:
            path.mkdir(parents=True, exist_ok=False)  # never reuse an existing run directory
            return path
        except FileExistsError:
            continue
    raise RuntimeError("could not create a new run directory")


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")


def _git_text(info: dict[str, Any]) -> str:
    if not info["available"]:
        return f"not available: {info['reason']}\n"
    dirty = f"true ({info['n_changed_files']} changed files)" if info["dirty"] else "false"
    return f"commit: {info['commit']}\ndirty: {dirty}\n"


def run_experiment(cfg: dict[str, Any], models: list[str], years: list[int], run_type: str,
                   overrides: dict[str, Any], config_path: Path | None = None,
                   root: Path = PROJECT_ROOT, progress=None) -> Path:
    processed = load_processed(cfg["data"], root)  # refuses data whose hash changed
    data_meta = read_metadata(cfg["data"], root)
    returns = processed["ret"].dropna()
    labels = regime_labels(processed, cfg["regimes"])

    run_dir = create_run_dir(root / cfg["run"]["output_dir"], run_type)
    git = git_info(root)
    metadata: dict[str, Any] = {
        "run_id": run_dir.name,
        "run_type": run_type,
        "is_final_experiment": run_type == "final",
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_file": str(config_path) if config_path else None,
        "models": models,
        "test_years": years,
        "overrides": overrides,
        "data": {k: data_meta[k] for k in ("sha256", "first_date", "last_date", "n_returns",
                                           "download_timestamp_utc")},
        "git": git,
        "environment": environment_info(),
    }
    if any(m in NEURAL_MODELS for m in models):
        import torch

        metadata["torch"] = {"num_threads": torch.get_num_threads(), "device": cfg["training"]["device"],
                             "seeds": cfg["training"]["seeds"]}
    if config_path is not None:
        shutil.copyfile(config_path, run_dir / "config.yaml")
    else:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "data_hash.txt").write_text(data_meta["sha256"] + "\n")
    (run_dir / "git_commit.txt").write_text(_git_text(git))
    _write_json(run_dir / "metadata.json", metadata)

    start = time.perf_counter()
    try:
        result = run_walk_forward(returns, labels, cfg, {m: FORECASTERS[m] for m in models}, years,
                                  on_fold_done=progress)
        preds = result.predictions
        preds.to_csv(run_dir / "predictions.csv", index=False, date_format="%Y-%m-%d")
        summarize(preds).assign(run_type=run_type).to_csv(run_dir / "metrics.csv", index=False)
        test_dates = returns.index[returns.index.year.isin(years)]
        regime_counts_by_year(labels.loc[test_dates]).to_csv(run_dir / "regime_counts.csv", index=False)
        _write_json(run_dir / "selected_hyperparameters.json",
                    {m: {str(y): v for y, v in sel.items()} for m, sel in result.selected.items() if sel})
        if result.logs.get("arima"):
            pd.DataFrame(result.logs["arima"]).to_csv(run_dir / "arima_fits.csv", index=False)
        neural_history = [row for m in NEURAL_MODELS for row in result.logs.get(m, [])]
        if neural_history:  # losses are MSE on standardised returns
            pd.DataFrame(neural_history).to_csv(run_dir / "training_history.csv", index=False)

        n_test = len(test_dates)
        coverage = (preds.groupby(["model", "seed"], dropna=False).size()
                    .rename("n_forecasts").reset_index())
        coverage["n_missing"] = n_test - coverage["n_forecasts"]
        arima_log = pd.DataFrame(result.logs.get("arima", []))
        metadata.update(
            status="complete",
            n_test_days=n_test,
            n_common_dates=len(common_dates(preds)),
            coverage=coverage.astype({"seed": "object"}).where(coverage.notna(), None).to_dict("records"),
            failures=result.failures,
            arima_fit_summary=(
                {"fits": len(arima_log), "not_converged": int((~arima_log["converged"]).sum()),
                 "errors": int(arima_log["error"].notna().sum()),
                 "with_warnings": int((arima_log["warnings"] != "").sum())}
                if not arima_log.empty else None
            ),
            timings=result.timings,
        )
    except Exception as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        metadata["duration_seconds"] = round(time.perf_counter() - start, 1)
        _write_json(run_dir / "metadata.json", metadata)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    try:
        models, years, run_type, overrides = resolve_run(cfg, args.models, args.years)
    except (ValueError, NotImplementedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Run type: {run_type}" + (" (NOT the final experiment)" if run_type != "final" else ""))
    print(f"Models: {', '.join(models)} | test years: {years[0]}-{years[-1]} ({len(years)})")
    run_dir = run_experiment(cfg, models, years, run_type, overrides, Path(args.config),
                             progress=lambda m, y, s: print(f"  {m} {y}: {s:.1f} s", flush=True))
    meta = json.loads((run_dir / "metadata.json").read_text())
    print(f"Saved to {run_dir} in {meta['duration_seconds']} s")
    print(f"  test days: {meta['n_test_days']}, common forecast dates: {meta['n_common_dates']}")
    for failure in meta["failures"]:
        print(f"  FAILURE {failure['model']} {failure['test_year']}: {failure['reason']}")
    if meta["arima_fit_summary"]:
        s = meta["arima_fit_summary"]
        print(f"  ARIMA fits: {s['fits']}, not converged {s['not_converged']}, errors {s['errors']}, "
              f"with warnings {s['with_warnings']} (details in arima_fits.csv)")
    if meta["git"].get("dirty"):
        print("  note: working tree has uncommitted changes (recorded in git_commit.txt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
