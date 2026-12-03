"""Make the Day 9 pictures. Only the training rows are drawn.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_05_preparing_data/day_09_missing_values_outliers/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
DARK = "#222222"
GRID = {"color": "#dddddd", "linewidth": 0.6}

CARS = pd.read_csv(HERE / "datasets" / "automobile.csv", na_values=["?"]).dropna(subset=["price"])
TRAIN = CARS.iloc[np.random.default_rng(42).permutation(len(CARS))[:121]]
CYLINDERS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "twelve": 12}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def mean_fill():
    column = TRAIN["normalized_losses"]
    filled = column.fillna(column.mean())
    bins = np.arange(60, 270, 10)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    for ax, values, title in [
        (axes[0], column.dropna(), f"Observed values only (std {column.std():.1f})"),
        (axes[1], filled, f"After mean filling (std {filled.std():.1f})"),
    ]:
        ax.hist(values, bins=bins, color=BLUE, edgecolor="white")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("normalized_losses (insurance loss rating)")
        tidy(ax)
    axes[0].set_ylabel("Number of cars")
    spike = column.isna().sum()
    peak = np.histogram(filled, bins=bins)[0].max()
    axes[1].annotate(
        f"{spike} filled rows\nall at {column.mean():.1f}",
        xy=(column.mean() + 4, peak), xytext=(170, peak * 0.8),
        arrowprops={"arrowstyle": "->", "color": DARK},
    )
    fig.suptitle("Mean filling makes a spike (training rows)")
    fig.tight_layout()
    fig.savefig(PLOTS / "mean_fill.png", dpi=110)
    plt.close(fig)


def mechanisms():
    size = TRAIN["engine_size"]
    chances = {
        "MCAR": np.full(len(TRAIN), 0.4),
        "MAR (hidden more when weight is high)": 0.8 * TRAIN["curb_weight"].rank(pct=True).to_numpy(),
        "MNAR (hidden more when engine is big)": 0.8 * size.rank(pct=True).to_numpy(),
    }
    bins = np.arange(60, 340, 20)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, (name, chance) in zip(axes, chances.items()):
        hidden = np.random.default_rng(0).random(len(TRAIN)) < chance
        ax.hist(size, bins=bins, histtype="step", color=DARK, linewidth=1.5, linestyle="--",
                label="all cars")
        ax.hist(size[~hidden], bins=bins, color=BLUE, alpha=0.8, label="still visible")
        ax.set_title(f"{name}\nmean: all {size.mean():.0f}, visible {size[~hidden].mean():.0f}",
                     loc="left", fontsize=10)
        ax.set_xlabel("Engine size")
        tidy(ax)
    axes[0].set_ylabel("Number of cars")
    axes[2].legend(frameon=False)
    fig.suptitle("What you still see after hiding values (one random run, training rows)")
    fig.tight_layout()
    fig.savefig(PLOTS / "mechanisms.png", dpi=105)
    plt.close(fig)


def engine_check():
    implied = np.pi / 4 * TRAIN["bore"] ** 2 * TRAIN["stroke"] * TRAIN["num_of_cylinders"].map(CYLINDERS)
    size = TRAIN["engine_size"]
    ratio = size / implied
    bad = (ratio - 1).abs() > 0.25
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(implied[~bad], size[~bad], s=16, color=BLUE, alpha=0.6, label="other training cars")
    ax.scatter(implied[bad], size[bad], s=110, marker="X", color=DARK, label="fail the check (off by more than 25%)")
    top = float(max(implied.max(), size.max())) * 1.03
    ax.plot([0, top], [0, top], color=DARK, linestyle="--", linewidth=1.2, label="engine size = implied size")
    # Number each failing car (left to right) next to its marker. The list sits in an empty corner,
    # so no arrow can cross a label.
    lines = []
    for number, index in enumerate(implied[bad].sort_values().index, start=1):
        row = TRAIN.loc[index]
        lines.append(f"{number}  {row.make}: bore {row.bore}, stroke {row.stroke}, engine_size {row.engine_size}")
        ax.annotate(str(number), xy=(implied[index], size[index]), xytext=(-12, 8),
                    textcoords="offset points", fontsize=11, fontweight="bold", color=DARK)
    ax.text(0.02, 0.97, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=9.5,
            linespacing=1.6, bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": "#bbbbbb"})
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_title("Four cars whose engine numbers do not fit together", loc="left")
    ax.set_xlabel("Implied size: cylinders x pi/4 x bore^2 x stroke")
    ax.set_ylabel("engine_size in the file")
    ax.legend(frameon=False, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "engine_check.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    mean_fill()
    mechanisms()
    engine_check()
    print("Saved 3 pictures in", PLOTS)
