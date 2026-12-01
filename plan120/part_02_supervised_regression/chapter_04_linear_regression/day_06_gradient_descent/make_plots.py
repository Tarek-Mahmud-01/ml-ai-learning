"""Make the Day 6 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_04_linear_regression/day_06_gradient_descent/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#f47230"
AQUA = "#00b894"
INK = "#222222"
GRID = {"color": "#dddddd", "linewidth": 0.6}

# The 10 delivery orders from Day 4 (made for practice).
X = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9], float)
Y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44], float)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def path(x, y, alpha, steps, beta=0.0, decay=0.0):
    """Full-batch gradient descent from (0, 0). Returns all points and the cost gaps."""
    w_best, b_best = np.polyfit(x, y, 1)
    lowest = np.mean((w_best * x + b_best - y) ** 2) / 2
    p, v = np.zeros(2), np.zeros(2)
    points, gaps = [p.copy()], []
    for step in range(steps):
        d = p[0] * x + p[1] - y
        v = beta * v + np.array([np.mean(d * x), np.mean(d)])
        p = p - alpha / (1 + decay * step) * v
        points.append(p.copy())
        gaps.append(np.mean((p[0] * x + p[1] - y) ** 2) / 2 - lowest)
    return np.array(points), np.array(gaps)


def gd_one_variable():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    settings = [(0.001, 20, "alpha = 0.001: tiny steps\n(20 steps shown)"),
                (0.1, 10, "alpha = 0.1: walks to the bottom\n(10 steps shown)"),
                (1.1, 5, "alpha = 1.1: diverges\n(5 steps shown)")]
    for ax, (alpha, steps, title) in zip(axes, settings):
        values = [0.0]
        for _ in range(steps):
            values.append(values[-1] - alpha * 2 * (values[-1] - 3))
        values = np.array(values)
        left, right = min(values.min(), -0.5) - 0.5, max(values.max(), 6.5) + 0.5
        grid = np.linspace(left, right, 300)
        ax.plot(grid, (grid - 3) ** 2, color=INK, linewidth=1.4)
        ax.plot(values, (values - 3) ** 2, color=BLUE, marker="o", markersize=6, linewidth=1.4)
        ax.scatter([values[0]], [9], s=90, marker="s", color=ORANGE, edgecolors=INK, zorder=3,
                   label="start x = 0")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("x")
        ax.legend(frameon=False, loc="upper center", fontsize=9)
        tidy(ax)
    axes[0].set_ylabel("loss (x - 3) squared")
    fig.tight_layout()
    fig.savefig(PLOTS / "gd_one_variable.png", dpi=115)
    plt.close(fig)


def contour(ax, x, y, w_range, b_range, count=14):
    ws, bs = np.meshgrid(np.linspace(*w_range, 300), np.linspace(*b_range, 300))
    costs = np.mean((ws[..., None] * x + bs[..., None] - y) ** 2, axis=2) / 2
    levels = np.geomspace(costs.min() + 0.5, costs.max(), count)
    ax.contour(ws, bs, costs, levels=levels, colors="#9a9a9a", linewidths=0.7)


def gd_paths_bowl():
    z = (X - X.mean()) / X.std()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    ax = axes[0]
    contour(ax, X, Y, (-2, 13), (-3, 24))
    for alpha, steps, colour, style, marker in [(0.062, 40, ORANGE, "--", "s"),
                                                (0.05, 886, BLUE, "-", "o")]:
        points, _ = path(X, Y, alpha, steps)
        ax.plot(points[:, 0], points[:, 1], color=colour, linestyle=style, marker=marker,
                markersize=3.5, linewidth=1.5,
                label=f"alpha = {alpha} ({'first 40' if steps == 40 else steps} steps)")
    ax.scatter([3], [15], marker="X", s=150, color=INK, zorder=4, label="minimum (3, 15)")
    ax.scatter([0], [0], marker="D", s=60, color="white", edgecolors=INK, zorder=4, label="start (0, 0)")
    ax.set_aspect("equal")
    ax.set_title("Raw x: a long, narrow bowl. The path zigzags.", loc="left")
    ax.set_xlabel("w")
    ax.set_ylabel("b")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)

    ax = axes[1]
    w_best, b_best = np.polyfit(z, Y, 1)
    contour(ax, z, Y, (-12, 27), (-6, 63), count=12)
    for alpha, steps, colour, style, marker in [(1.9, 60, ORANGE, "--", "s"),
                                                (0.1, 95, BLUE, "-", "o")]:
        points, _ = path(z, Y, alpha, steps)
        ax.plot(points[:, 0], points[:, 1], color=colour, linestyle=style, marker=marker,
                markersize=3.5, linewidth=1.5, label=f"alpha = {alpha} ({steps} steps)")
    ax.scatter([w_best], [b_best], marker="X", s=150, color=INK, zorder=4, label="minimum")
    ax.scatter([0], [0], marker="D", s=60, color="white", edgecolors=INK, zorder=4, label="start (0, 0)")
    ax.set_aspect("equal")
    ax.set_title("Standardised x: a round bowl. The path is straight.", loc="left")
    ax.set_xlabel("w for z")
    ax.set_ylabel("b for z")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS / "gd_paths_bowl.png", dpi=115)
    plt.close(fig)


def ladder():
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, beta, decay, colour, style in [("fixed alpha = 0.05", 0.0, 0.0, BLUE, "-"),
                                              ("decaying alpha (0.001)", 0.0, 0.001, ORANGE, "--"),
                                              ("momentum 0.8", 0.8, 0.0, AQUA, "-.")]:
        _, gaps = path(X, Y, 0.05, 1600, beta=beta, decay=decay)
        steps = np.arange(1, len(gaps) + 1)
        shown = gaps > 1e-9
        ax.semilogy(steps[shown], gaps[shown], color=colour, linestyle=style, linewidth=2.2, label=label)
    ax.axhline(1e-6, color=INK, linewidth=1, linestyle=":")
    ax.text(330, 1.7e-6, "target: gap = 1e-6", fontsize=10, color=INK)
    ax.set_ylim(1e-8, 1e3)
    ax.set_title("10 orders, raw x: gap above the lowest cost at each step", loc="left")
    ax.set_xlabel("step")
    ax.set_ylabel("J minus lowest J (log scale)")
    ax.legend(frameon=False)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "ladder.png", dpi=115)
    plt.close(fig)


def batch_sgd():
    data = load_diabetes(as_frame=True, scaled=False).frame
    order = np.random.default_rng(42).permutation(len(data))
    train = data.iloc[order[:309]]
    x, y = train["bmi"].to_numpy(), train["target"].to_numpy()
    z = (x - x.mean()) / x.std()
    w_best, b_best = np.polyfit(z, y, 1)
    lowest = np.mean((w_best * z + b_best - y) ** 2) / 2

    def fit(batch, decay=0.0):                       # the same loop as lesson section 10
        rng = np.random.default_rng(0)
        w = b = 0.0
        t, gaps = 0, []
        for _ in range(100):
            shuffled = rng.permutation(len(z))
            for start in range(0, len(z), batch):
                rows = shuffled[start:start + batch]
                d = w * z[rows] + b - y[rows]
                step = 0.1 / (1 + decay * t)
                w, b = w - step * np.mean(d * z[rows]), b - step * np.mean(d)
                t += 1
            gaps.append(np.mean((w * z + b - y) ** 2) / 2 - lowest)
        return np.array(gaps)

    epochs = np.arange(1, 101)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    panels = [(axes[0], "Fixed alpha = 0.1", 0.0), (axes[1], "SGD and mini-batch with decay 0.01", 0.01)]
    for ax, title, decay in panels:
        ax.semilogy(epochs, fit(309), color=BLUE, linewidth=2.2, label="batch (fixed alpha)")
        ax.semilogy(epochs, fit(32, decay), color=ORANGE, linestyle="--", linewidth=1.8,
                    marker="s", markevery=10, markersize=5, label="mini-batch 32")
        ax.semilogy(epochs, fit(1, decay), color=AQUA, linestyle="-.", linewidth=1.8,
                    marker="^", markevery=10, markersize=6, label="SGD (1 row)")
        ax.set_title(title, loc="left")
        ax.set_xlabel("epoch (one pass over the training rows)")
        tidy(ax)
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    axes[0].set_ylabel("J minus lowest J (log scale)")
    axes[0].set_ylim(1e-5, 1e6)
    fig.tight_layout()
    fig.savefig(PLOTS / "batch_sgd.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    gd_one_variable()
    gd_paths_bowl()
    ladder()
    batch_sgd()
    print("Saved 4 pictures in", PLOTS)
