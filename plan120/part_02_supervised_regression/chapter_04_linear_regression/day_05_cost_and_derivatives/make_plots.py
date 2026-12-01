"""Make the Day 5 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_04_linear_regression/day_05_cost_and_derivatives/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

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


def cost(w, b):
    return np.sum((w * X + b - Y) ** 2) / (2 * len(X))


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def derivative_slope():
    f = lambda v: v ** 2
    x0 = 1.0
    xs = np.linspace(-0.5, 3.4, 300)
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.plot(xs, f(xs), color=BLUE, linewidth=2.6, label="f(x) = x squared")
    for h, colour, style in [(2.0, ORANGE, "--"), (1.0, AQUA, "-.")]:
        slope = (f(x0 + h) - f(x0)) / h
        ax.plot(xs, f(x0) + slope * (xs - x0), color=colour, linestyle=style, linewidth=2,
                label=f"secant, h = {h:g}: slope {slope:g}")
        ax.scatter([x0 + h], [f(x0 + h)], s=55, color=colour, edgecolors=INK, zorder=3)
    ax.plot(xs, f(x0) + 2 * (xs - x0), color=INK, linewidth=1.8, label="tangent at x = 1: slope 2")
    ax.scatter([x0], [f(x0)], s=75, color=INK, zorder=4)
    ax.annotate("point at x = 1", (x0, f(x0)), textcoords="offset points", xytext=(12, -16))
    ax.set_xlim(-0.5, 3.4)
    ax.set_ylim(-2.5, 11.5)
    ax.set_title("As h gets smaller, the secant turns into the tangent", loc="left")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.legend(frameon=False, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "derivative_slope.png", dpi=115)
    plt.close(fig)


def cost_bowl():
    w_values = np.linspace(0, 6, 241)
    b_values = np.linspace(0, 30, 241)
    grid = np.array([[cost(w, b) for w in w_values] for b in b_values])
    ws, bs = np.meshgrid(w_values, b_values)
    blues = LinearSegmentedColormap.from_list("blues", ["#0e3d7e", "#2a78d6", "#9dc8f7", "#eef5fd"])

    fig = plt.figure(figsize=(12.5, 5.2))
    ax = fig.add_subplot(1, 2, 1)
    levels = [1.9, 2.5, 4, 7, 12, 20, 35, 60, 100, 170, 300, 520]
    ax.contourf(ws, bs, grid, levels=levels, cmap=blues, norm=LogNorm(vmin=1.9, vmax=520))
    lines = ax.contour(ws, bs, grid, levels=levels[1:-1], colors=INK, linewidths=0.6)
    ax.clabel(lines, levels=[12, 35, 100], fmt="J=%g", fontsize=8)
    ax.scatter([3], [15], marker="X", s=140, color=ORANGE, edgecolors=INK, zorder=3,
               label="minimum (3, 15), J = 1.9")
    ax.scatter([4], [10], marker="o", s=80, color="white", edgecolors=INK, zorder=3,
               label="friend's line (4, 10), J = 4.9")
    ax.set_title("Contour map: each line has one height J", loc="left")
    ax.set_xlabel("w (slope)")
    ax.set_ylabel("b (intercept)")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.95)

    ax3 = fig.add_subplot(1, 2, 2, projection="3d")
    ax3.plot_surface(ws, bs, grid, cmap=blues, linewidth=0, antialiased=True, alpha=0.95,
                     rcount=60, ccount=60)
    ax3.scatter([3], [15], [1.9], marker="X", s=120, color=ORANGE, edgecolors=INK,
                depthshade=False, zorder=10)
    ax3.view_init(elev=28, azim=-62)
    ax3.set_title("The same cost as a 3D bowl\n(X = minimum)", loc="left")
    ax3.set_xlabel("w")
    ax3.set_ylabel("b")
    ax3.set_zlabel("J")
    ax3.computed_zorder = False
    fig.tight_layout()
    fig.savefig(PLOTS / "cost_bowl.png", dpi=115)
    plt.close(fig)


def error_vs_h():
    hs = 10.0 ** -np.arange(1, 14)
    true = np.cos(1.0)
    fwd = np.abs((np.sin(1 + hs) - np.sin(1)) / hs - true)
    cen = np.abs((np.sin(1 + hs) - np.sin(1 - hs)) / (2 * hs) - true)
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.loglog(hs, fwd, marker="o", color=BLUE, linewidth=2, label="forward difference")
    ax.loglog(hs, cen, marker="s", color=ORANGE, linewidth=2, linestyle="--",
              label="central difference")
    ax.set_title("Error of the numeric derivative of sin x at x = 1", loc="left")
    ax.set_xlabel("step size h (log scale)")
    ax.set_ylabel("absolute error (log scale)")
    ax.text(3e-13, 3e-10, "left side:\nround-off error wins\n(h too small)", fontsize=10, color=INK)
    ax.text(2e-4, 2e-11, "right side:\nformula error wins\n(h too big)", fontsize=10, color=INK)
    ax.legend(frameon=False, loc="upper center")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "error_vs_h.png", dpi=115)
    plt.close(fig)


def mse_vs_mae():
    ws = np.linspace(0, 6, 1201)
    errors = ws[:, None] * X + 15 - Y
    panels = [
        ((errors ** 2).mean(axis=1) / 2, "Squared cost J(w, 15): smooth", "cost"),
        (np.abs(errors).mean(axis=1), "Absolute cost: corners and a flat bottom", "cost"),
        ((errors * X).mean(axis=1), "Slope of the squared cost: falls smoothly to 0", "slope"),
        ((np.sign(errors) * X).mean(axis=1), "Slope of the absolute cost: jumps", "slope"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (values, title, label) in zip(axes.ravel(), panels):
        if title.endswith("jumps"):
            ax.plot(ws, values, linestyle="none", marker=".", markersize=2.5, color=BLUE)
        else:
            ax.plot(ws, values, color=BLUE, linewidth=2.2)
        if label == "slope":
            ax.axhline(0, color=INK, linewidth=1)
            ax.set_xlabel("w (slope of the line)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(label)
        tidy(ax)
    fig.suptitle("The 10 orders, with b fixed at 15")
    fig.tight_layout()
    fig.savefig(PLOTS / "mse_vs_mae.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    derivative_slope()
    cost_bowl()
    error_vs_h()
    mse_vs_mae()
    print("Saved 4 pictures in", PLOTS)
