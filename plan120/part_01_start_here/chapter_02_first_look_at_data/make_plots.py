"""Draw the Day 2 charts and save them in plots/.

Run from this folder:
    ..\\..\\..\\venv\\Scripts\\python.exe make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save files, do not open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)

BLUE, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#6b6a66", "#e4e3df"
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)

bill = pd.read_csv(HERE / "datasets" / "tips.csv")["total_bill"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=130)
    plt.close(fig)
    print("saved", name)


# 1. Histogram with the mean and the median
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.hist(bill, bins=20, color=BLUE, edgecolor="white", linewidth=1)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
top = ax.get_ylim()[1]
for value, label, style, side, height in (
    (bill.median(), "median", "-", "right", 0.97),
    (bill.mean(), "mean", "--", "left", 0.89),
):
    ax.axvline(value, color=INK, linestyle=style, linewidth=1.5)
    gap = -0.4 if side == "right" else 0.4
    ax.text(value + gap, top * height, f"{label} {value:.2f}", ha=side, color=INK)
ax.set_title("Total bill: a long tail to the right", color=INK, loc="left")
ax.set_xlabel("Total bill")
ax.set_ylabel("Number of bills")
save(fig, "bill_histogram.png")

# 2. Box plot
fig, ax = plt.subplots(figsize=(8, 2.4))
ax.boxplot(
    bill,
    orientation="horizontal",
    widths=0.5,
    patch_artist=True,
    boxprops={"facecolor": "#cfe0f5", "edgecolor": BLUE},
    medianprops={"color": INK, "linewidth": 2},
    whiskerprops={"color": BLUE},
    capprops={"color": BLUE},
    flierprops={"marker": "o", "markerfacecolor": BLUE, "markeredgecolor": "white"},
)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_title("Total bill: dots are beyond the 1.5 x IQR limit", color=INK, loc="left")
ax.set_xlabel("Total bill")
save(fig, "bill_boxplot.png")

# 3. Central Limit Theorem (same random numbers as the lesson)
values = bill.to_numpy()
rng = np.random.default_rng(42)
fig, axes = plt.subplots(2, 2, figsize=(8, 5.5), sharex=True)
bins = np.linspace(3, 51, 81)
for ax, n in zip(axes.flat, (2, 5, 30, 100)):
    means = rng.choice(values, size=(10_000, n), replace=True).mean(axis=1)
    ax.hist(means, bins=bins, color=BLUE)
    ax.set_title(f"samples of n = {n}", color=INK, loc="left")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("Sample mean of total bill")
fig.suptitle("10,000 sample means: narrower and more bell-shaped as n grows", color=INK)
save(fig, "clt.png")
