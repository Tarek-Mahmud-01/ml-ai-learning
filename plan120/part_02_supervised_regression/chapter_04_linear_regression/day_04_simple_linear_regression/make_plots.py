"""Make the Day 4 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_04_linear_regression/day_04_simple_linear_regression/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#f47230"
INK = "#222222"
GREY = "#777777"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def diabetes_train():
    data = load_diabetes(as_frame=True, scaled=False).frame
    order = np.random.default_rng(42).permutation(len(data))
    return data.iloc[order[:309]]


def delivery_lines():
    x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
    y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    for ax, (w, b, title) in zip(axes, [(4, 10, "A friend's guess: y = 4x + 10"),
                                        (3, 15, "Best line: y = 3x + 15")]):
        y_hat = w * x + b
        sse = np.sum((y - y_hat) ** 2)
        ax.vlines(x, y_hat, y, color=ORANGE, linewidth=2.2, label="residual")
        ends = np.array([0.5, 9.5])
        ax.plot(ends, w * ends + b, color=INK, linewidth=2, label="line")
        ax.scatter(x, y, s=55, color=BLUE, edgecolors="white", linewidths=1, zorder=3,
                   label="order (actual)")
        ax.scatter([x.mean()], [y.mean()], marker="X", s=90, color=INK, zorder=4,
                   label="point of means (5, 30)")
        ax.set_title(f"{title}\nSSE = {sse}", loc="left")
        ax.set_xlabel("Distance (km)")
        tidy(ax)
    axes[0].set_ylabel("Delivery time (minutes)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS / "delivery_lines.png", dpi=115)
    plt.close(fig)


def diabetes_line():
    train = diabetes_train()
    x, y = train["bmi"].to_numpy(), train["target"].to_numpy()
    w, b = np.polyfit(x, y, 1)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.scatter(x, y, s=22, color=BLUE, alpha=0.6, label="patient (training row)")
    ends = np.array([x.min(), x.max()])
    ax.plot(ends, w * ends + b, color=INK, linewidth=2.2,
            label=f"fitted line: {w:.2f} x bmi - {abs(b):.2f}")
    ax.axhline(y.mean(), color=ORANGE, linestyle="--", linewidth=2,
               label=f"mean baseline: {y.mean():.2f}")
    ax.set_title("Diabetes data, 309 training rows", loc="left")
    ax.set_xlabel("BMI")
    ax.set_ylabel("Progression score one year later")
    ax.legend(frameon=False, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "diabetes_line.png", dpi=115)
    plt.close(fig)


def diabetes_residuals():
    train = diabetes_train().copy()
    w, b = np.polyfit(train["bmi"], train["target"], 1)
    train["pred"] = w * train["bmi"] + b
    train["resid"] = train["target"] - train["pred"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)

    axes[0].scatter(train["pred"], train["resid"], s=20, color=BLUE, alpha=0.6)
    axes[0].set_title("Residuals against the prediction", loc="left")
    axes[0].set_xlabel("Predicted score")
    axes[0].set_ylabel("Residual (actual - predicted)")

    axes[1].scatter(train["s5"], train["resid"], s=20, color=BLUE, alpha=0.5, label="patient")
    groups = pd.qcut(train["s5"], 3)
    means = train.groupby(groups, observed=True)[["s5", "resid"]].mean()
    axes[1].plot(means["s5"], means["resid"], color=ORANGE, marker="D", markersize=10,
                 markeredgecolor=INK, linewidth=2.5, label="mean of each s5 third")
    for _, row in means.iterrows():
        axes[1].annotate(f"{row['resid']:+.1f}", (row["s5"], row["resid"]),
                         textcoords="offset points", xytext=(6, -16), fontsize=10, color=INK,
                         bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"})
    axes[1].set_title("The same residuals against s5 (not used by the line)", loc="left")
    axes[1].set_xlabel("s5")
    axes[1].legend(frameon=False, loc="upper left", ncols=2)

    for ax in axes:
        ax.axhline(0, color=INK, linewidth=1.2)
        ax.set_ylim(-180, 215)                      # free space at the top for the legend
        tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "diabetes_residuals.png", dpi=115)
    plt.close(fig)


def residual_shapes():
    """One made-up healthy cloud, and two real residual plots."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1))

    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 150)
    y = 2 * x + 5 + rng.normal(0, 2, 150)        # made up for teaching: a line plus equal noise
    panels = [(x, y, "Healthy: random cloud\n(made-up data)", "Predicted value")]

    cars = pd.read_csv(HERE / "datasets" / "mpg.csv")
    order = np.random.default_rng(42).permutation(len(cars))
    cars = cars.iloc[order[:278]]
    panels.append((cars["weight"], cars["mpg"],
                   "Curve: car weight and fuel use\n(real data, 278 training cars)",
                   "Predicted miles per gallon"))

    tips = pd.read_csv(HERE / "datasets" / "tips.csv")
    order = np.random.default_rng(42).permutation(len(tips))
    tips = tips.iloc[order[:170]]
    panels.append((tips["total_bill"], tips["tip"],
                   "Funnel: bill and tip\n(real data, 170 training bills)", "Predicted tip"))

    for ax, (xs, ys, title, label) in zip(axes, panels):
        w, b = np.polyfit(xs, ys, 1)
        pred = w * np.asarray(xs) + b
        ax.scatter(pred, np.asarray(ys) - pred, s=18, color=BLUE, alpha=0.6)
        ax.axhline(0, color=INK, linewidth=1.2)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(label)
        tidy(ax)
    axes[0].set_ylabel("Residual")
    fig.tight_layout()
    fig.savefig(PLOTS / "residual_shapes.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    delivery_lines()
    diabetes_line()
    diabetes_residuals()
    residual_shapes()
    print("Saved 4 pictures in", PLOTS)
