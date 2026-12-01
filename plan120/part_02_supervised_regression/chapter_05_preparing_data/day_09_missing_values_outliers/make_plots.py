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
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
DARK = "#222222"
GRID = {"color": "#dddddd", "linewidth": 0.6}

HOUSES = pd.read_csv(HERE / "datasets" / "ames_houses.csv", keep_default_na=False, na_values=[""])
TRAIN = HOUSES.iloc[np.random.default_rng(42).permutation(len(HOUSES))[:1022]]


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def mean_fill():
    column = TRAIN["LotFrontage"]
    filled = column.fillna(column.mean())
    bins = np.arange(0, 205, 5)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
    for ax, values, title in [
        (axes[0], column.dropna(), f"Observed values only (std {column.std():.1f})"),
        (axes[1], filled, f"After mean filling (std {filled.std():.1f})"),
    ]:
        ax.hist(values, bins=bins, color=BLUE, edgecolor="white")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("LotFrontage (feet)")
        tidy(ax)
    axes[0].set_ylabel("Number of houses")
    spike = column.isna().sum()
    axes[1].annotate(
        f"{spike} filled rows\nall at {column.mean():.1f}",
        xy=(column.mean() + 4, 215), xytext=(115, 190),
        arrowprops={"arrowstyle": "->", "color": DARK},
    )
    over = int((column > 200).sum())
    fig.suptitle(f"Mean filling makes a spike (training rows; {over} values above 200 feet not shown)")
    fig.tight_layout()
    fig.savefig(PLOTS / "mean_fill.png", dpi=110)
    plt.close(fig)


def mechanisms():
    area = TRAIN["GrLivArea"]
    chances = {
        "MCAR": np.full(len(TRAIN), 0.4),
        "MAR (hidden more when quality is high)": 0.8 * TRAIN["OverallQual"].rank(pct=True).to_numpy(),
        "MNAR (hidden more when area is large)": 0.8 * area.rank(pct=True).to_numpy(),
    }
    bins = np.arange(300, 4100, 200)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=True, sharey=True)
    for ax, (name, chance) in zip(axes, chances.items()):
        hidden = np.random.default_rng(0).random(len(TRAIN)) < chance
        ax.hist(area, bins=bins, histtype="step", color=DARK, linewidth=1.5, linestyle="--",
                label="all houses")
        ax.hist(area[~hidden], bins=bins, color=BLUE, alpha=0.8, label="still visible")
        ax.set_title(f"{name}\nmean: all {area.mean():.0f}, visible {area[~hidden].mean():.0f}",
                     loc="left", fontsize=10)
        ax.set_xlabel("Living area (sq ft)")
        tidy(ax)
    axes[0].set_ylabel("Number of houses")
    axes[2].legend(frameon=False)
    fig.suptitle("What you still see after hiding values (one random run, training rows)")
    fig.tight_layout()
    fig.savefig(PLOTS / "mechanisms.png", dpi=105)
    plt.close(fig)


def giant_houses():
    area, price = TRAIN["GrLivArea"], TRAIN["SalePrice"]
    q1, q3 = area.quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    big = TRAIN[area > 4000]
    rest = TRAIN[area <= 4000]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(rest["GrLivArea"], rest["SalePrice"], s=14, color=BLUE, alpha=0.55,
               label="other training houses")
    ax.scatter(big["GrLivArea"], big["SalePrice"], s=110, marker="X", color=DARK,
               label="more than 4000 sq ft")
    ax.axvline(fence, color=DARK, linestyle="--", linewidth=1.2, label=f"IQR fence ({fence:.0f} sq ft)")
    for _, row in big.iterrows():
        right = row["SalePrice"] < 400_000
        ax.annotate(
            f"{row['SaleCondition']} sale\n{row['GrLivArea']} sq ft, {row['SalePrice']:,}",
            xy=(row["GrLivArea"], row["SalePrice"]),
            xytext=(-150, 45) if right else (14, -18),
            textcoords="offset points", fontsize=9,
            arrowprops={"arrowstyle": "->", "color": DARK} if right else None,
        )
    ax.set_xlim(200, 6500)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_title("Two very large houses: one expensive, one cheap", loc="left")
    ax.set_xlabel("Living area above ground (sq ft)")
    ax.set_ylabel("Sale price (US dollars)")
    ax.legend(frameon=False, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "giant_houses.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    mean_fill()
    mechanisms()
    giant_houses()
    print("Saved 3 pictures in", PLOTS)
