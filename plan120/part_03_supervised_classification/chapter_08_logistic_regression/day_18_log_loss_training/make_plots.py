"""Make the Day 18 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_18_log_loss_training/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from logistic_tools import mean_log_loss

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


def load():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data.to_numpy(), (data.target == 0).astype(int).to_numpy()      # 1 = malignant
    order = np.random.default_rng(42).permutation(len(y))
    train, val = order[:398], order[398:483]                                    # the test rows are not used
    Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
    return X, Z, y, train, val


def walk(F, y, train, val, alpha, steps, lam=0.0):
    """Gradient descent that records the log loss of the training rows and of the validation rows at every step."""
    w, b = np.zeros(F.shape[1]), 0.0
    seen, checked = [], []
    for _ in range(steps):
        p = expit(F[train] @ w + b)
        seen.append(mean_log_loss(y[train], p))
        checked.append(mean_log_loss(y[val], expit(F[val] @ w + b)))
        w = w - alpha * (F[train].T @ (p - y[train]) / len(train) + lam * w)
        b = b - alpha * np.mean(p - y[train])
    return np.array(seen), np.array(checked)


def coin_likelihood():
    grid = np.linspace(0.001, 0.999, 999)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    left.plot(grid, grid ** 7 * (1 - grid) ** 3, color=BLUE, linewidth=2.4)
    left.axvline(0.7, color=DARK, linestyle=":", linewidth=1.2)
    left.scatter([0.7], [0.7 ** 7 * 0.3 ** 3], s=70, color=BLUE, edgecolors="black", zorder=3)
    left.annotate("peak at p = 0.7", (0.7, 0.7 ** 7 * 0.3 ** 3), xytext=(0.08, 0.0021), fontsize=10,
                  arrowprops={"arrowstyle": "-", "color": "#777777"})
    left.set_xlabel("bias p of the coin")
    left.set_ylabel("likelihood  p⁷ (1 − p)³")
    left.set_title("7 heads in 10 flips: the likelihood", loc="left")
    tidy(left)

    for flips, style, marker in [(10, ":", None), (100, "--", None), (1000, "-", None)]:
        heads = int(0.7 * flips)
        total = heads * np.log(grid) + (flips - heads) * np.log(1 - grid)
        right.plot(grid, total - total.max(), color=BLUE if flips == 1000 else (RED if flips == 100 else DARK),
                   linestyle=style, linewidth=2.2, label=f"{heads} heads in {flips} flips")
    right.axvline(0.7, color=DARK, linestyle=":", linewidth=1.0)
    right.set_ylim(-12, 0.5)
    right.set_xlabel("bias p of the coin")
    right.set_ylabel("log-likelihood minus its best value")
    right.set_title("70% heads, more and more flips: the peak gets sharper", loc="left")
    right.legend(frameon=False, loc="upper left", fontsize=9)
    tidy(right)
    fig.tight_layout()
    fig.savefig(PLOTS / "coin_likelihood.png", dpi=110)
    plt.close(fig)


def one_row_loss():
    q = np.linspace(0.005, 1.0, 400)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(q, -np.log(q), color=BLUE, linewidth=2.4, label="log loss  −ln(q)")
    ax.plot(q, (1 - q) ** 2, color=RED, linewidth=2.2, linestyle="--", label="squared error  (1 − q)²")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 5.5)
    ax.set_xlabel("probability q that the model gives to the TRUE label")
    ax.set_ylabel("loss of one row")
    ax.set_title("A confident mistake costs a lot with log loss", loc="left")
    ax.annotate("q = 0.01: log loss 4.6,\nsquared error 0.98", (0.01, 4.6), xytext=(0.2, 4.2), fontsize=10,
                arrowprops={"arrowstyle": "-", "color": "#777777"})
    ax.legend(frameon=False, loc="upper right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "one_row_loss.png", dpi=115)
    plt.close(fig)


def loss_curves():
    X, Z, y, train, val = load()
    raw, _ = walk(X, y, train, val, 1e-5, 2000)
    scaled, _ = walk(Z, y, train, val, 0.1, 2000)
    penalised, _ = walk(Z, y, train, val, 2.0, 2000, lam=1 / 398)
    steps = np.arange(1, 2001)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(steps, raw, color=RED, linestyle="--", linewidth=2.2, label="raw numbers, α = 0.00001")
    ax.plot(steps, scaled, color=DARK, linestyle=":", linewidth=2.4, label="scaled numbers, α = 0.1")
    ax.plot(steps, penalised, color=BLUE, linestyle="-", linewidth=2.4, label="scaled, α = 2, penalty C = 1 (section 7)")
    ax.set_xscale("log")
    ax.set_xlabel("step (log scale)")
    ax.set_ylabel("log loss of the training rows")
    ax.set_title("Training loss: scaled numbers learn fast, raw numbers crawl", loc="left")
    ax.legend(frameon=False, loc="upper right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "loss_curves.png", dpi=115)
    plt.close(fig)


def penalty_effect():
    X, Z, y, train, val = load()
    seen, checked = walk(Z, y, train, val, 0.1, 10_000)
    _, checked_penalised = walk(Z, y, train, val, 0.1, 10_000, lam=1 / (0.3 * 398))
    steps = np.arange(1, 10_001)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    left.plot(steps, seen, color=BLUE, linewidth=2.2, label="no penalty: training rows")
    left.plot(steps, checked, color=RED, linestyle="--", linewidth=2.2, label="no penalty: validation rows")
    left.plot(steps, checked_penalised, color=DARK, linestyle=":", linewidth=2.6, label="penalty C = 0.3: validation rows")
    left.set_xscale("log")
    left.set_ylim(0, 0.3)
    left.set_xlabel("step (log scale), α = 0.1")
    left.set_ylabel("log loss")
    left.set_title("Without a penalty, a longer walk hurts validation", loc="left")
    left.legend(frameon=False, loc="upper right", fontsize=9)
    tidy(left)

    cs = np.logspace(-2, 4, 25)
    train_loss, val_loss = [], []
    for c in cs:
        model = LogisticRegression(C=c, tol=1e-10, max_iter=100_000).fit(Z[train], y[train])
        train_loss.append(log_loss(y[train], model.predict_proba(Z[train])[:, 1]))
        val_loss.append(log_loss(y[val], model.predict_proba(Z[val])[:, 1]))
    right.plot(cs, train_loss, color=BLUE, linewidth=2.2, marker="o", markersize=4, label="training rows")
    right.plot(cs, val_loss, color=RED, linewidth=2.2, linestyle="--", marker="s", markersize=4, label="validation rows")
    best = cs[int(np.argmin(val_loss))]
    right.axvline(best, color=DARK, linestyle=":", linewidth=1.2)
    right.annotate(f"lowest validation loss\nat C = {best:.1f} (about)", (best, min(val_loss)), xytext=(0.6, 0.62), fontsize=10,
                   arrowprops={"arrowstyle": "-", "color": "#777777"})
    right.set_xscale("log")
    right.set_ylim(0, 1.15)
    right.set_xlabel("C (log scale): small C = strong penalty")
    right.set_ylabel("log loss")
    right.set_title("Choosing C on the validation rows", loc="left")
    right.legend(frameon=False, loc="upper left")
    tidy(right)
    fig.tight_layout()
    fig.savefig(PLOTS / "penalty_effect.png", dpi=105)
    plt.close(fig)


if __name__ == "__main__":
    coin_likelihood()
    one_row_loss()
    loss_curves()
    penalty_effect()
    print("Saved 4 pictures in", PLOTS)
