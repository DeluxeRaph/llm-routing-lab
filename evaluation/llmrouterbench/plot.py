"""Plot the two independent model pools from the cached replay results."""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


def chart(folder):
    with (folder / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    fig.subplots_adjust(top=0.74, bottom=0.20, left=0.08, right=0.98, wspace=0.10)
    ink = "#18283e"
    fig.text(
        0.055,
        0.90,
        "Routing quality and simulated cost",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.055,
        0.84,
        f"LLMRouterBench   /   {int(rows[0]['n']):,} held-out prompts   /   higher and farther left is better",
        fontsize=12,
        color="#53647a",
    )
    markers = {
        "Ridge": ("Ridge", "#087b69", "o"),
        "Jev": ("Jev", "#9f4686", "o"),
        "cheapest": ("Cheapest", "#53647a", "s"),
        "strongest": ("Strongest", "#53647a", "s"),
        "oracle": ("Hindsight", "#596678", "*"),
        "random expectation": ("Random", "#647895", "D"),
    }
    for ax, pool, title in zip(
        axes, ["binary", "multi"], ["Two models", "Five models"]
    ):
        points = {
            r["policy"]: (
                float(r["solver_usd"]) + float(r["router_usd"]),
                100 * float(r["mean_score"]),
            )
            for r in rows
            if r["pool"] == pool and r["scenario"] == "all"
        }
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5eaf0")
        ax.plot(
            *zip(points["cheapest"], points["strongest"]),
            color="#a8b1bd",
            ls="--",
            lw=1.2,
        )
        for k, (label, color, marker) in markers.items():
            x, y = points[k]
            ax.scatter(
                x, y, c=color, s=120 if k == "oracle" else 64, marker=marker, zorder=3
            )
            dx, dy, align = {
                "cheapest": (4, -18, "left"),
                "strongest": (0, 10, "right"),
                "Ridge": (1, 19, "left"),
                "Jev": (-6, -19, "right") if pool == "binary" else (-6, 10, "right"),
                "random expectation": (-6, 12, "right")
                if pool == "binary"
                else (8, -13, "left"),
                "oracle": (9, 0, "left"),
            }[k]
            ax.annotate(
                f"{label} {y:.1f}%",
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
                ha=align,
                fontsize=10,
                color=color,
                weight="bold" if k in ("Ridge", "Jev") else "normal",
            )
        ax.set_xlim(0, max(x for x, y in points.values()) * 1.09)
        ax.set_ylim(36, 81)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
        ax.tick_params(colors="#53647a", length=0, pad=7)
        ax.set_xlabel("Simulated total cost (USD)", color=ink, labelpad=10)
    axes[0].set_ylabel("Mean benchmark score", color=ink, labelpad=9)
    fig.text(
        0.055,
        0.035,
        "Dashed line = random mix of cheapest and strongest fixed models. Hindsight uses known outcomes.",
        color="#53647a",
        fontsize=10,
    )
    fig.savefig(folder / "routing.png", dpi=160)


if __name__ == "__main__":
    chart(Path(sys.argv[1]))
