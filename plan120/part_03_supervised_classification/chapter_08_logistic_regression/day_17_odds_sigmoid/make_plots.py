"""Make the Day 17 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_17_odds_sigmoid/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LinearRegression, LogisticRegression

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
RED = "#c43c39"
DARK = "#333333"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def logistic(x, y):
    return LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(x, y)


def sigmoid_picture():
    z = np.linspace(-8, 8, 400)
    points = np.array([-4, -2, -1, 0, 1, 2, 4])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axhline(0.5, color="#999999", linewidth=1, linestyle=":")
    ax.axvline(0, color="#999999", linewidth=1, linestyle=":")
    ax.plot(z, expit(z), color=BLUE, linewidth=2.4)
    ax.scatter(points, expit(points), s=55, color=BLUE, edgecolors="black", zorder=3)
    for z0 in points:
        p = expit(z0)
        text = f"{p:.1f}" if z0 == 0 else f"{p:.3f}"
        ax.annotate(text, (z0, p), xytext=(z0 + 0.25, p - 0.075), fontsize=9)
    ax.set_xlim(-8, 8)
    ax.set_ylim(-0.1, 1.08)
    ax.set_xlabel("score z = w·x + b  (the log-odds)")
    ax.set_ylabel("probability p = σ(z)")
    ax.set_title("The sigmoid squashes any score into 0 to 1", loc="left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "sigmoid.png", dpi=115)
    plt.close(fig)


def linear_vs_logistic():
    data = load_breast_cancer(as_frame=True)
    radius = data.data[["mean radius"]].to_numpy()
    label = (data.target == 0).astype(int).to_numpy()
    train = np.random.default_rng(42).permutation(len(label))[:398]
    jitter = np.random.default_rng(0).uniform(-0.04, 0.04, len(train))

    panels = []
    for extra, title_start in [([], "Six points"), ([30], "Six points and one easy far point")]:
        x = np.array([1, 2, 3, 4, 5, 6] + extra, dtype=float)[:, None]
        y = np.array([0, 0, 0, 1, 1, 1] + [1] * len(extra))
        panels.append((x, y, np.zeros(len(y)), title_start, np.linspace(0, x.max() + 1, 1500)))
    panels.append((radius[train], label[train], jitter, "Real data: mean radius only", np.linspace(6, 29, 800)))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, (x, y, shake, title, grid) in zip(axes, panels):
        line = LinearRegression().fit(x, y)
        curve = logistic(x, y)
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.axhline(1, color="#999999", linewidth=0.8)
        ax.axhline(0.5, color="#999999", linewidth=0.8, linestyle=":")
        ax.scatter(x[:, 0], y + shake, s=26 if len(y) > 50 else 55, color=DARK, alpha=0.55 if len(y) > 50 else 1,
                   edgecolors="white", linewidths=0.6, zorder=3, label="labels (0 or 1)")
        ax.plot(grid, line.predict(grid[:, None]), color=RED, linewidth=2, linestyle="--", label="linear regression")
        ax.plot(grid, curve.predict_proba(grid[:, None])[:, 1], color=BLUE, linewidth=2.4, label="logistic regression")
        if len(y) < 50:
            cross_line = (0.5 - line.intercept_) / line.coef_[0]
            cross_curve = -curve.intercept_[0] / curve.coef_[0, 0]
            title += f"\nline = 0.5 at x = {cross_line:.2f}, logistic at x = {cross_curve:.2f}"
        else:
            title += "\n(training rows, dots shaken up and down a little)"
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylim(-0.4, 1.4)
        tidy(ax)
    axes[0].set_xlabel("x")
    axes[1].set_xlabel("x")
    axes[2].set_xlabel("mean radius")
    axes[0].set_ylabel("label 0/1, and the model output")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "linear_vs_logistic.png", dpi=105)
    plt.close(fig)


def decision_boundary():
    data = load_breast_cancer(as_frame=True)
    X = data.data[["mean radius", "mean texture"]].to_numpy()
    y = (data.target == 0).astype(int).to_numpy()
    order = np.random.default_rng(42).permutation(len(y))
    train, val = order[:398], order[398:483]
    model = logistic(X[train], y[train])
    w, b = model.coef_[0], model.intercept_[0]
    wrong = model.predict(X[val]) != y[val]

    radius = np.linspace(6, 29, 200)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True, sharey=True)
    for ax, (title, rows) in zip(axes, [("Training rows (398)", train), ("Validation rows (85)", val)]):
        grid_r, grid_t = np.meshgrid(radius, np.linspace(8, 41, 200))
        score = w[0] * grid_r + w[1] * grid_t + b
        ax.contourf(grid_r, grid_t, score, levels=[-100, 0, 100], colors=[BLUE, RED], alpha=0.09)
        for level, style, width in [(0, "-", 2.2), (np.log(9), "--", 1.2), (-np.log(9), "--", 1.2)]:
            ax.plot(radius, (level - b - w[0] * radius) / w[1], color=DARK, linestyle=style, linewidth=width)
        for label, name, colour, marker in [(0, "benign", BLUE, "o"), (1, "malignant", RED, "^")]:
            keep = y[rows] == label
            ax.scatter(X[rows][keep, 0], X[rows][keep, 1], s=24, color=colour, marker=marker,
                       edgecolors="white", linewidths=0.5, alpha=0.9, label=name)
        if rows is val:
            ax.scatter(X[val][wrong, 0], X[val][wrong, 1], s=150, facecolors="none", edgecolors="black",
                       linewidths=1.6, label="on the wrong side (8)")
        ax.set_xlim(6, 29)
        ax.set_ylim(8, 41)
        ax.set_xlabel("mean radius")
        ax.set_title(title, loc="left")
        tidy(ax)
        ax.legend(frameon=True, framealpha=0.9, edgecolor="#cccccc", loc="upper right", fontsize=9)
    axes[0].set_ylabel("mean texture")
    fig.suptitle("Fitted model: solid line p = 0.5, dashed lines p = 0.1 and p = 0.9", x=0.07, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "decision_boundary.png", dpi=105)
    plt.close(fig)


if __name__ == "__main__":
    sigmoid_picture()
    linear_vs_logistic()
    decision_boundary()
    print("Saved 3 pictures in", PLOTS)
