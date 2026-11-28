"""Download and preprocess SPY daily prices once per data version.

Usage:
    python scripts/download_data.py --config configs/main.yaml          # download once, then verify
    python scripts/download_data.py --config configs/main.yaml --force  # download again and compare hashes
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/download_data.py` from the repository root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fints.data import prepare_dataset  # noqa: E402
from fints.utils import load_config  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download, validate and save the SPY dataset.")
    parser.add_argument(
        "--config", default="configs/main.yaml", help="YAML configuration file (default: %(default)s)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="download again even if the processed dataset exists (the new hash is compared with the stored one)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    meta, status = prepare_dataset(cfg["data"], force=args.force)
    check = meta["validation"]["yahoo_check"]
    print(f"Status: {status}")
    print(f"  {meta['ticker']} {meta['first_date']} .. {meta['last_date']}: "
          f"{meta['n_price_rows']} price rows, {meta['n_returns']} returns, "
          f"{meta['validation']['n_dividend_events']} dividend events")
    print(f"  downloaded at (UTC): {meta['download_timestamp_utc']}")
    print(f"  Yahoo check: multiplier form max |diff| {check['max_abs_diff_multiplier_form_all_days']:.2e}, "
          f"total return on non-ex-dates {check['max_abs_diff_total_return_non_ex_dates']:.2e} "
          f"(tolerance {check['tolerance']})")
    print(f"  SHA-256: {meta['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
