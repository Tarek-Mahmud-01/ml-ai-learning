"""Make the Day 10 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_05_preparing_data/day_10_encoding/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
DARK = "#444444"
GRID = {"color": "#dddddd", "linewidth": 0.6}
ORDER = ["Poor", "Fair", "Typical", "Good", "Excellent"]


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def kitchen_steps():
    houses = pd.read_csv(HERE / "datasets" / "ames_houses.csv")
    train = houses.iloc[np.random.default_rng(42).permutation(len(houses))[:2051]]
    table = train.groupby("Kitchen_Qual").Sale_Price.agg(["count", "mean"]).loc[ORDER]
    codes = train.Kitchen_Qual.map({name: i for i, name in enumerate(ORDER)})
    slope, start = np.polyfit(codes, train.Sale_Price, 1)
    x = np.arange(len(ORDER))

    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(x, table["mean"] / 1000, color=BLUE, marker="o", markersize=8, linewidth=2,
            label="real average of each level")
    ax.plot(x, (slope * x + start) / 1000, color=DARK, marker="s", markersize=5, linewidth=1.5,
            linestyle="--", label="line on ordinal codes (equal steps)")
    for i, (n, mean) in enumerate(zip(table["count"], table["mean"])):
        ax.annotate(f"n = {n}", (i, mean / 1000), textcoords="offset points", xytext=(-6, 10),
                    ha="right", fontsize=9)
    ax.set_xticks(x, [f"{name}\n(code {i})" for i, name in enumerate(ORDER)])
    ax.set_xlim(-0.45, 4.25)
    ax.set_ylabel("Average sale price (thousand dollars)")
    ax.set_xlabel("Kitchen quality")
    ax.set_title("The steps between quality levels are not equal (Ames training rows)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "kitchen_steps.png", dpi=115)
    plt.close(fig)


def leakage_fake_id():
    data = pd.read_csv(HERE / "datasets" / "hospital_payments.csv",
                       dtype={"drg_code": str, "provider_id": str})
    train = data.iloc[np.random.default_rng(42).permutation(len(data))[:8400]]
    y = np.log(train.total_payment.to_numpy())
    fake = np.random.default_rng(42).integers(0, 3000, len(y)).reshape(-1, 1)
    enc = TargetEncoder(smooth=0.0, target_type="continuous", cv=5, random_state=42)
    oof = enc.fit_transform(fake, y)[:, 0]
    naive = enc.fit(fake, y).transform(fake)[:, 0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    for ax, column, title in zip(axes, [naive, oof], ["Naive encoding", "Out-of-fold encoding"]):
        ax.scatter(column, y, s=5, color=BLUE, alpha=0.25, linewidths=0)
        ax.set_title(f"{title}:  r = {np.corrcoef(column, y)[0, 1]:.3f}", loc="left")
        ax.set_xlabel("Encoded value of the fake ID")
        tidy(ax)
    axes[0].set_ylabel("Target: log of total payment")
    fig.suptitle("A random fake ID has no information. Only the naive encoding seems to know the target.")
    fig.tight_layout()
    fig.savefig(PLOTS / "leakage_fake_id.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    kitchen_steps()
    leakage_fake_id()
    print("Saved 2 pictures in", PLOTS)
