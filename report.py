"""Generate figures and tables from saved outputs, without retraining.

Usage:
    python report.py --regimes                 # regime report from the processed dataset only
    python report.py                           # full report from the latest final run (Phase 6)
    python report.py --run-dir results/<run-id>
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from fints.data import load_processed, read_metadata
from fints.plots import plot_annual_regime_counts, plot_price_with_regimes
from fints.regimes import bear_episodes, regime_counts_by_year, regime_labels
from fints.utils import PROJECT_ROOT, load_config


def regime_report(cfg: dict[str, Any], root: Path = PROJECT_ROOT, config_path: Path | None = None) -> Path:
    """Write regime labels, counts, the price-only comparison, bear episodes and two figures."""
    processed = load_processed(cfg["data"], root)  # refuses data whose hash changed
    digest = read_metadata(cfg["data"], root)["sha256"]
    labels = {
        "total_return": regime_labels(processed, cfg["regimes"], "total_return"),
        "price_only": regime_labels(processed, cfg["regimes"], "price_only"),
    }
    test_years = cfg["evaluation"]["test_years"]
    in_test = processed.index.year.isin(test_years) & processed["ret"].notna()
    out = root / cfg["run"]["output_dir"] / f"regimes-{digest[:12]}"
    out.mkdir(parents=True, exist_ok=True)

    tr, px = labels["total_return"], labels["price_only"]
    daily = pd.DataFrame(
        {
            "ret": processed["ret"],
            "primary": tr["primary"],
            "alternative": tr["alternative"],
            "primary_price_only": px["primary"],
            "alternative_price_only": px["alternative"],
        }
    )
    daily.to_csv(out / "regime_labels.csv", date_format="%Y-%m-%d")

    count_rows = []
    for index_kind, lab in labels.items():
        for period, mask in (("test", in_test), ("all_labelled", slice(None))):
            for definition in ("primary", "alternative"):
                s = lab.loc[mask, definition].dropna()
                for regime, n in s.value_counts().items():
                    count_rows.append(
                        {"index": index_kind, "period": period, "definition": definition,
                         "regime": regime, "n_days": int(n), "share": n / len(s)}
                    )
    counts = pd.DataFrame(count_rows).sort_values(["index", "period", "definition", "regime"])
    counts.to_csv(out / "regime_counts.csv", index=False, float_format="%.4f")

    by_year = regime_counts_by_year(tr)
    by_year.to_csv(out / "regime_counts_by_year.csv", index=False)

    comparison = []
    for definition in ("primary", "alternative"):
        table = pd.crosstab(tr.loc[in_test, definition], px.loc[in_test, definition])
        for tr_label in table.index:
            for px_label in table.columns:
                comparison.append({"definition": definition, "total_return_label": tr_label,
                                   "price_only_label": px_label, "n_days": int(table.loc[tr_label, px_label])})
    pd.DataFrame(comparison).to_csv(out / "label_comparison.csv", index=False)

    episodes = []
    for index_kind, lab in labels.items():
        for definition in ("primary", "alternative"):
            ep = bear_episodes(lab.loc[in_test, definition], cfg["regimes"]["bear_episode_gap"])
            episodes.append(ep.assign(index=index_kind, definition=definition))
    episode_table = pd.concat(episodes, ignore_index=True)
    first_cols = ["index", "definition"]
    episode_table = episode_table[first_cols + [c for c in episode_table.columns if c not in first_cols]]
    episode_table.to_csv(out / "bear_episodes.csv", index=False)

    plot_price_with_regimes(processed["close"], tr, pd.Timestamp(f"{test_years[0]}-01-01"),
                            out / "spy_regimes.png")
    plot_annual_regime_counts(by_year, test_years[0], out / "annual_regime_counts.png")

    (out / "data_hash.txt").write_text(digest + "\n")
    if config_path is not None:
        shutil.copyfile(config_path, out / "config.yaml")
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build report figures and tables from saved outputs (no retraining)."
    )
    parser.add_argument(
        "--config", default="configs/main.yaml", help="YAML configuration file (default: %(default)s)"
    )
    parser.add_argument(
        "--regimes", action="store_true", help="only build the regime report from the processed dataset"
    )
    parser.add_argument(
        "--run-dir", help="results/<run-id> directory to report on (default: latest final run)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if not args.regimes:
        print("The full experiment report is not implemented yet (Phase 6). Use --regimes.", file=sys.stderr)
        return 1
    out = regime_report(cfg, config_path=Path(args.config))
    counts = pd.read_csv(out / "regime_counts.csv")
    test = counts[(counts["index"] == "total_return") & (counts["period"] == "test")]
    print(f"Regime report written to {out}")
    for definition, group in test.groupby("definition", sort=False):
        parts = ", ".join(f"{r.regime} {r.n_days}" for r in group.itertuples())
        print(f"  {definition} (test years): {parts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
