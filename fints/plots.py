"""Report figures (static PNG on a light chart surface).

Regime colours follow a diverging scheme: bull blue, bear red, sideways neutral grey.
The CSV files written next to each figure are the table view of the same numbers.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
REGIME_COLORS = {"bull": "#2a78d6", "sideways": "#c3c2b7", "bear": "#e34948"}
REGIMES = {"primary": ("bull", "sideways", "bear"), "alternative": ("bull", "bear")}
TITLES = {
    "primary": "Primary regimes: trailing 126-day total return (bull > +8%, bear < -8%)",
    "alternative": "Alternative regimes: total-return index vs. its 200-day average",
}


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _legend(ax: plt.Axes, regimes: tuple[str, ...]) -> None:
    # Above the plot area, right-aligned, so it never covers data.
    handles = [Patch(facecolor=REGIME_COLORS[r], label=r.capitalize()) for r in regimes]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False,
              fontsize=9, ncol=len(regimes), borderaxespad=0.2)


def plot_price_with_regimes(
    close: pd.Series, labels: pd.DataFrame, test_start: pd.Timestamp, path: Path
) -> None:
    """SPY close (log scale) with each day shaded by the regime assigned to it."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, facecolor=SURFACE)
    for ax, definition in zip(axes, ("primary", "alternative")):
        lab = labels[definition]
        run_id = (lab != lab.shift()).cumsum()
        for _, run in lab.groupby(run_id):
            regime = run.iloc[0]
            if not isinstance(regime, str):
                continue  # not yet labelled (start of the sample)
            end_pos = labels.index.get_loc(run.index[-1]) + 1
            end = labels.index[end_pos] if end_pos < len(labels) else run.index[-1] + pd.Timedelta(days=1)
            ax.axvspan(run.index[0], end, color=REGIME_COLORS[regime], alpha=0.28, linewidth=0)
        ax.plot(close.index, close.to_numpy(), color=INK, linewidth=1.0)
        ax.set_yscale("log")
        ticks = [t for t in (25, 50, 100, 200, 400, 800) if close.min() / 1.5 <= t <= close.max() * 1.5]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.set_yticklabels([f"{t:,}" for t in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_formatter(NullFormatter())
        _style(ax)
        ax.axvline(test_start, color=INK_SECONDARY, linewidth=1.0)
        ax.text(test_start, 0.04, "  test period starts", transform=ax.get_xaxis_transform(),
                fontsize=8.5, color=INK_SECONDARY)
        ax.set_title(TITLES[definition], loc="left", fontsize=10.5, color=INK)
        ax.set_ylabel("SPY close, USD (log scale)", color=INK_SECONDARY, fontsize=9)
        _legend(ax, REGIMES[definition])
    fig.suptitle("SPY daily close with regimes (labels for day t use data through t-1)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_annual_regime_counts(counts: pd.DataFrame, first_test_year: int, path: Path) -> None:
    """Stacked bars: labelled trading days per year in each regime."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, facecolor=SURFACE)
    for ax, definition in zip(axes, ("primary", "alternative")):
        regimes = REGIMES[definition]
        table = (
            counts[counts["definition"] == definition]
            .pivot(index="year", columns="regime", values="n_days")
            .reindex(columns=list(regimes))
            .fillna(0)
        )
        bottom = pd.Series(0.0, index=table.index)
        for regime in regimes:
            ax.bar(table.index, table[regime], bottom=bottom, width=0.8,
                   color=REGIME_COLORS[regime], edgecolor=SURFACE, linewidth=1.0)
            bottom += table[regime]
        _style(ax)
        ax.axvline(first_test_year - 0.5, color=INK_SECONDARY, linewidth=1.0)
        ax.text(first_test_year - 0.35, 286, "test period", fontsize=8.5, color=INK_SECONDARY, va="top")
        ax.set_ylim(0, 290)
        ax.set_title(TITLES[definition], loc="left", fontsize=10.5, color=INK)
        ax.set_ylabel("Trading days", color=INK_SECONDARY, fontsize=9)
        _legend(ax, regimes)
    fig.suptitle("Labelled trading days per year by regime (1993 is partial: labels need 126/200 prior days)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
