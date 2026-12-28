"""Draw the README figure from results/firm_years.csv."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
INK, QUIET, GRID = "#1d2733", "#5c6875", "#e3e7ec"
PANELS = [("mentions_zoning_or_permitting", "Zoning or permits", "#0072B2"),
          ("mentions_local_opposition", "Local opposition", "#C4500A"),
          ("mentions_moratorium", "Moratorium", "#6A51A3")]


def draw(panel: pd.DataFrame, path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
                         "xtick.color": QUIET, "ytick.color": INK})
    years = sorted(panel["year"].unique())
    order = panel.sort_values(["group", "firm"])["firm"].unique()
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.6), dpi=170, sharey=True)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.77, bottom=0.12, wspace=0.07)
    for ax, (column, title, colour) in zip(axes, PANELS):
        counts = panel.pivot(index="firm", columns="year", values=column).loc[order, years].to_numpy(float)
        top = max(np.nanmax(counts), 1)
        ax.imshow(np.ma.masked_invalid(counts), aspect="auto", vmin=0, vmax=top,
                  cmap=LinearSegmentedColormap.from_list("one", ["#f7f8fa", colour]))
        for i, j in np.ndindex(counts.shape):
            value = counts[i, j]
            ax.text(j, i, "no 10-K" if np.isnan(value) else f"{value:.0f}", ha="center", va="center",
                    fontsize=7.5 if np.isnan(value) else 10,
                    color="#9aa5b1" if np.isnan(value) else "white" if value > 0.55 * top else INK)
        ax.set_xticks(range(len(years)), [f"{y}\n{np.nansum(counts[:, j]):.0f}" for j, y in enumerate(years)])
        ax.set_yticks(range(len(order)), order)
        ax.set_xticks(np.arange(-0.5, len(years)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        split = (panel.drop_duplicates("firm").set_index("firm").loc[order, "group"] == "data centres").sum()
        ax.axhline(split - 0.5, color=INK, lw=1.1)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=colour)
    fig.text(0.015, 0.93, "How often do risk factors mention permits, local opposition and moratoria?", fontsize=15, fontweight="bold")
    fig.text(0.015, 0.875, "Paragraphs of Item 1A that a language model flagged, by firm and fiscal year. Data-centre firms above the line, "
             "power producers below. Totals under the years.", fontsize=9.6, color=QUIET)
    fig.text(0.015, 0.02, "Source: 43 annual reports from SEC EDGAR. A fiscal year is placed in the calendar year that holds its midpoint. "
             "CoreWeave and Talen filed fewer than five reports in the period.", fontsize=8.3, color=QUIET)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(pd.read_csv(ROOT / "results" / "firm_years.csv"), ROOT / "figures" / "mentions_by_firm_year.png")
