"""Make the Day 7 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_04_linear_regression/day_07_matrices_normal_equation/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
DARK = "#222222"
GRID = {"color": "#dddddd", "linewidth": 0.6}

DATA = load_diabetes(as_frame=True, scaled=False).frame
TRAIN = DATA.iloc[np.random.default_rng(42).permutation(442)[:309]]
FEATURES = list(DATA.columns[:-1])


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def cost_gaps(X1, y, rate, steps, best_cost):
    """Run gradient descent. Return (step numbers, cost minus best cost)."""
    keep = set(np.unique(np.round(np.logspace(0, np.log10(steps), 200)).astype(int)))
    w = np.zeros(X1.shape[1])
    numbers, gaps = [], []
    for step in range(1, steps + 1):
        w -= rate * X1.T @ (X1 @ w - y) / len(y)
        if step in keep:
            numbers.append(step)
            gaps.append(np.mean((X1 @ w - y) ** 2) / 2 - best_cost)
    return np.array(numbers), np.array(gaps)


def gd_scaling():
    X = TRAIN[FEATURES].to_numpy()
    y = TRAIN["target"].to_numpy()
    raw = np.column_stack([np.ones(len(X)), X])
    scaled = np.column_stack([np.ones(len(X)), (X - X.mean(axis=0)) / X.std(axis=0)])
    best = np.linalg.lstsq(raw, y, rcond=None)[0]
    best_cost = np.mean((raw @ best - y) ** 2) / 2
    raw_rate = 1 / np.linalg.eigvalsh(raw.T @ raw / len(y)).max()

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for matrix, rate, label, style, colour in [
        (scaled, 0.4, "z-scores, learning rate 0.4", "-", BLUE),
        (raw, raw_rate, f"raw columns, learning rate {raw_rate:.7f}", "--", DARK),
    ]:
        steps, gaps = cost_gaps(matrix, y, rate, 100_000, best_cost)
        show = gaps > 1e-8                      # below this it is only rounding noise
        ax.plot(steps[show], gaps[show], style, color=colour, linewidth=2, label=label)
        print(f"{label}: gap after the last step = {max(gaps[-1], 0):.4f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Step number (log scale)")
    ax.set_ylabel("Cost minus best cost (log scale)")
    ax.set_title("Gradient descent: scaled columns arrive, raw columns crawl", loc="left")
    ax.text(0.02, 0.04, "Lines below 0.00000001 are not drawn", transform=ax.transAxes, fontsize=8)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.3))
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "gd_scaling.png", dpi=115)
    plt.close(fig)


def s1_s2_weights():
    rng = np.random.default_rng(0)
    pairs = []
    for _ in range(200):
        sample = TRAIN.iloc[rng.integers(0, 309, 309)]
        model = LinearRegression().fit(sample[FEATURES], sample["target"])
        pairs.append((model.coef_[FEATURES.index("s1")], model.coef_[FEATURES.index("s2")]))
    pairs = np.array(pairs)
    full = LinearRegression().fit(TRAIN[FEATURES], TRAIN["target"])

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(pairs[:, 0], pairs[:, 1], s=22, color=BLUE, alpha=0.65, label="200 re-samples")
    ax.scatter(
        full.coef_[FEATURES.index("s1")], full.coef_[FEATURES.index("s2")],
        s=130, marker="X", color=DARK, edgecolors="white", label="all 309 training rows",
    )
    ax.axhline(0, color="#888888", linewidth=1)
    ax.axvline(0, color="#888888", linewidth=1)
    r = np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]
    ax.set_title(f"Weights of s1 and s2 move against each other (r = {r:.2f})", loc="left")
    ax.set_xlabel("Weight of s1")
    ax.set_ylabel("Weight of s2")
    ax.legend(frameon=False)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "s1_s2_weights.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    gd_scaling()
    s1_s2_weights()
    print("Saved 2 pictures in", PLOTS)
