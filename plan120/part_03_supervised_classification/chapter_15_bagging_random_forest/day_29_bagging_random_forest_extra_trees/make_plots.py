"""Make the Day 29 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_15_bagging_random_forest/day_29_bagging_random_forest_extra_trees/make_plots.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from forest_tools import spam_split

PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#c9621a"
DARK = "#222222"


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def max_features_plot():
    X, y, X_val, y_val, _ = spam_split()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    ms = [1, 2, 4, 7, 14, 28, 57]
    one_tree, forest_cv, rho = [], [], []
    for m in ms:
        forest = RandomForestClassifier(100, max_features=m, random_state=0, n_jobs=-1).fit(X, y)
        wrong = np.array([tree.predict(X_val.astype(np.float32)) != y_val for tree in forest.estimators_], dtype=float)
        corr = np.corrcoef(wrong)
        rho.append(corr[np.triu_indices_from(corr, k=1)].mean())
        one_tree.append(1 - wrong.mean())
        forest_cv.append(cross_val_score(RandomForestClassifier(100, max_features=m, random_state=0, n_jobs=-1), X, y, cv=cv).mean())
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    left.plot(ms, forest_cv, color=BLUE, marker="o", linewidth=2, label="forest of 100 trees (5-fold CV)")
    left.plot(ms, one_tree, color=DARK, marker="^", linewidth=1.6, linestyle="--", label="one tree of the forest (validation)")
    left.axvline(7, color="#777777", linewidth=1, linestyle=":")
    left.text(7.4, 0.865, "√57 = 7", color="#333333")
    left.set_xscale("log")
    left.set_xticks(ms, [str(m) for m in ms])
    left.set_xlabel("m = columns tried at each question")
    left.set_ylabel("Accuracy")
    left.set_title("Single trees get stronger with m, the forest does not", loc="left", fontsize=10)
    left.legend(frameon=False, loc="center right", fontsize=8)
    tidy(left)
    right.plot(ms, rho, color=ORANGE, marker="s", linewidth=2)
    right.set_xscale("log")
    right.set_xticks(ms, [str(m) for m in ms])
    right.set_xlabel("m = columns tried at each question")
    right.set_ylabel("Average correlation of the tree errors (rho)")
    right.set_title("The trees look more alike when m is big", loc="left", fontsize=10)
    tidy(right)
    fig.tight_layout()
    fig.savefig(PLOTS / "max_features.png", dpi=115)
    plt.close(fig)


def trees_curve():
    X, y, X_val, y_val, _ = spam_split()
    counts = [10, 15, 25, 40, 60, 100, 150, 200, 300, 500, 750, 1000]
    oob, val = [], []
    for trees in counts:
        forest = RandomForestClassifier(trees, oob_score=True, random_state=0, n_jobs=-1).fit(X, y)
        oob.append(forest.oob_score_)
        val.append(forest.score(X_val, y_val))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(counts, oob, color=BLUE, marker="o", linewidth=2, label="OOB accuracy (training rows)")
    ax.plot(counts, val, color=ORANGE, marker="s", linewidth=1.5, linestyle="--", label="validation accuracy")
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100, 200, 500, 1000], ["10", "25", "50", "100", "200", "500", "1000"])
    ax.set_xlabel("number of trees")
    ax.set_ylabel("Accuracy")
    ax.set_title("More trees help until a plateau, and then they do no harm", loc="left")
    ax.legend(frameon=False, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "trees_curve.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    max_features_plot()
    trees_curve()
    print("Saved 2 pictures in", PLOTS)
