"""Draw the README figure from the daily test export with Matplotlib."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

DOCS = Path(__file__).resolve().parent
REPORT = DOCS.parent / "runs" / "train_seed0" / "eval_all" / "daily_all.csv"
INK, MUTED, GRID = "#132E45", "#435D72", "#DCE6ED"
ORANGE, TEAL = "#B54824", "#00786F"


def main():
    with REPORT.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["day0"]))

    def series(field):
        return np.asarray([float(r[field]) for r in rows])

    days = series("day0")
    np.testing.assert_array_equal(days, np.arange(270, 365))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12})
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 6.35), dpi=180)
    fig.subplots_adjust(left=0.083, right=0.97, top=0.88, bottom=0.14, hspace=0.42)

    for ax, field, title, bounds, ticks, fmt in [
        (axes[0], "rmse", "Daily voltage RMSE", (0, 0.050),
         [0, 0.01, 0.02, 0.03, 0.04, 0.05], "%.2f"),
        (axes[1], "min_v", "Lowest bus voltage each day", (0.875, 1.0),
         [0.875, 0.900, 0.925, 0.950, 0.975, 1.0], "%.3f"),
    ]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=8, colors=MUTED, labelsize=10.5)
        ax.set_title(title + "  (p.u.)", color=INK, fontweight="bold", fontsize=14,
                     loc="left", pad=16)
        ax.set(xlim=(270, 364), ylim=bounds, yticks=ticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        for name, label, color, style in [
            ("baseline", "No control", ORANGE, "o"),
            ("control", "Two-stage MADDPG", TEAL, "s"),
        ]:
            ax.plot(days, series(name + "_" + field), color=color, lw=1.65,
                    marker=style, markersize=3.1, markeredgewidth=0,
                    label=label, zorder=3)
    axes[0].legend(loc="lower right", ncol=2, bbox_to_anchor=(1.01, 1.045),
                   frameon=False, labelcolor=INK, fontsize=11, markerscale=1.6,
                   columnspacing=1.7, handlelength=2.2, handletextpad=0.6)
    ax = axes[1]
    ax.axhline(0.95, color=MUTED, dashes=(4, 4), lw=1.2)
    ax.text(363.7, 0.955, "Lower limit  0.95", color=MUTED, ha="right", va="bottom",
            fontsize=10, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_xticks([270, 280, 290, 300, 310, 320, 330, 340, 350, 360, 364])
    ax.set_xlabel("Source day index", color=MUTED, fontsize=11, labelpad=12)
    fig.savefig(DOCS / "held-out-days.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
