"""Make the Day 30 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_16_boosting/day_30_adaboost/make_plots.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from boost_tools import adaboost_fit, cancer_split, spam_split, stump_predict, to_signed

PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#c9621a"
DARK = "#222222"
GREY = "#8a8a8a"


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def sample_weights():
    X, y01, _, _, names = cancer_split()
    columns = [names.index("mean texture"), names.index("worst concave points")]
    A, y = X[:, columns], to_signed(y01)
    model, history, _ = adaboost_fit(A, y, 25, record_weights=True)
    rounds = [1, 2, 5, 25]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9), sharex=True, sharey=True)
    for ax, t in zip(axes, rounds):
        w = history[t - 1] * len(y)                                  # 1.0 means "the start weight"
        for label, marker, colour, name in [(1, "o", BLUE, "malignant"), (-1, "^", GREY, "benign")]:
            rows = y == label
            ax.scatter(A[rows, 0], A[rows, 1], s=14 * w[rows], marker=marker, color=colour, alpha=0.65,
                       edgecolors="white", linewidths=0.4, label=name)
        column, cut, polarity, alpha = model[t - 1]
        (ax.axvline if column == 0 else ax.axhline)(cut, color=ORANGE, linestyle="--", linewidth=2)
        ax.set_title(f"round {t}: biggest dot = {w.max():.1f} × the start size", loc="left", fontsize=9)
        ax.set_xlabel("mean texture")
        tidy(ax)
    axes[0].set_ylabel("worst concave points")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8, markerscale=0.7)
    fig.suptitle("Breast-cancer training rows: the size of a dot is its weight; the dashed line is the stump of the round", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(PLOTS / "sample_weights.png", dpi=115)
    plt.close(fig)


def rounds_curve():
    X, y01, X_val, yv01, _ = spam_split()
    y, y_val = to_signed(y01), to_signed(yv01)
    model = adaboost_fit(X, y, 500)
    train_score, val_score = np.zeros(len(y)), np.zeros(len(y_val))
    train_acc, val_acc = [], []
    for column, cut, polarity, alpha in model:
        train_score += alpha * stump_predict(X, column, cut, polarity)
        val_score += alpha * stump_predict(X_val, column, cut, polarity)
        train_acc.append((np.where(train_score >= 0, 1, -1) == y).mean())
        val_acc.append((np.where(val_score >= 0, 1, -1) == y_val).mean())
    counts = np.arange(1, 501)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(counts, train_acc, color=DARK, linewidth=1.6, linestyle="--", label="training rows")
    ax.plot(counts, val_acc, color=BLUE, linewidth=1.8, label="validation rows")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
    ax.set_ylim(0.7, 1.0)
    ax.set_xlabel("number of rounds (stumps)")
    ax.set_ylabel("Accuracy")
    ax.set_title("AdaBoost with stumps: fast gain, then a slow rise", loc="left")
    ax.legend(frameon=False, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "rounds_curve.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    sample_weights()
    rounds_curve()
    print("Saved 2 pictures in", PLOTS)
