"""Make the Day 31 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_16_boosting/day_31_gradient_boosting/make_plots.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from boost_tools import MyGradientBoosting, diabetes_split, rmse

PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#c9621a"
DARK = "#222222"
PURPLE = "#7a4fb3"


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def cv_curves():
    X, y, _, _, _ = diabetes_split()
    cv = KFold(5, shuffle=True, random_state=42)
    styles = [(1.0, 200, DARK, "-", "^"), (0.3, 200, ORANGE, "--", "s"), (0.1, 300, BLUE, "-", "o"), (0.03, 600, PURPLE, ":", "D")]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for rate, allowed, colour, line, marker in styles:
        folds = []
        for fit_rows, score_rows in cv.split(X):
            model = MyGradientBoosting(allowed, rate).fit(X[fit_rows], y[fit_rows])
            folds.append([rmse(y[score_rows], p) for p in model.staged_predict(X[score_rows])])
        curve = np.mean(folds, axis=0)
        best = int(np.argmin(curve))
        trees = np.arange(1, allowed + 1)
        ax.plot(trees, curve, color=colour, linestyle=line, linewidth=1.8, label=f"learning rate {rate}")
        ax.plot(best + 1, curve[best], marker=marker, markersize=8, color=colour, markeredgecolor="white", markeredgewidth=1)
    ax.set_xscale("log")
    ax.set_ylim(53, 82)
    ax.set_xlabel("Number of trees (log scale)")
    ax.set_ylabel("CV RMSE on the training rows (lower is better)")
    ax.set_title("diabetes: too many trees raise the CV error (the marker is the best number of trees)", loc="left")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "cv_curves.png", dpi=115)
    plt.close(fig)


def rounds():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 2 * np.pi, 60)).reshape(-1, 1)
    y = np.sin(x[:, 0]) + rng.normal(0, 0.25, 60)
    grid = np.linspace(0, 2 * np.pi, 400).reshape(-1, 1)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharex=True, sharey=True)
    for ax, n in zip(axes, [1, 3, 10, 200]):
        model = GradientBoostingRegressor(n_estimators=n, learning_rate=0.3, max_depth=2, criterion="squared_error", random_state=0).fit(x, y)
        ax.scatter(x[:, 0], y, s=16, color="#888888", alpha=0.8, label="60 noisy points")
        ax.plot(grid[:, 0], np.sin(grid[:, 0]), color=DARK, linestyle="--", linewidth=1.4, label="true curve")
        ax.plot(grid[:, 0], model.predict(grid), color=BLUE, linewidth=2.2, label="boosting")
        ax.set_title(f"{n} tree{'s' if n > 1 else ''}", loc="left")
        ax.set_xlabel("x")
        tidy(ax)
    axes[0].set_ylabel("y")
    axes[0].legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "rounds.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    cv_curves()
    rounds()
    print("Saved 2 pictures in", PLOTS)
