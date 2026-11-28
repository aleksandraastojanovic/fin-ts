"""Run the walk-forward forecasting experiment.

Usage:
    python run.py --config configs/main.yaml                  # final experiment
    python run.py --config configs/smoke.yaml                 # smoke test (not results)
    python run.py --config configs/main.yaml --models zero arima --years 2012 2013

Restricting --models or --years produces a partial run that is labelled "debug"
in its outputs and must never be reported as the final experiment.
"""

from __future__ import annotations

import argparse
import sys

from fints.utils import KNOWN_MODELS, load_config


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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    print(f"Loaded {args.config} (run_type={cfg['run']['run_type']}).")
    print("The experiment pipeline is not implemented yet (Phase 2 onwards).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
