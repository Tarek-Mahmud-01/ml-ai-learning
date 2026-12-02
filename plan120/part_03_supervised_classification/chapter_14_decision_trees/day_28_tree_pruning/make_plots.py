"""Make the Day 28 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_14_decision_trees/day_28_tree_pruning/make_plots.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from tree_tools import spam_split

PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#c9621a"
DARK = "#222222"


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def depth_curve():
    X, y, X_val, y_val, _ = spam_split()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    depths = list(range(1, 21))
    train, folds, val = [], [], []
    for d in depths:
        tree = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X, y)
        train.append(tree.score(X, y))
        val.append(tree.score(X_val, y_val))
        folds.append(cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=0), X, y, cv=cv).mean())
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(depths, train, color=DARK, marker="^", markersize=4, linewidth=1.6, label="training rows")
    ax.plot(depths, folds, color=BLUE, marker="o", markersize=4, linewidth=1.8, label="5-fold CV on the training rows")
    ax.plot(depths, val, color=ORANGE, marker="s", markersize=4, linewidth=1.4, linestyle="--", label="validation rows")
    best = depths[int(np.argmax(folds))]
    ax.axvline(best, color="#777777", linewidth=1, linestyle=":")
    ax.text(best + 0.3, 0.80, f"best CV: depth {best}", color="#333333")
    ax.set_xticks(range(1, 21, 2))
    ax.set_xlabel("max_depth of the tree")
    ax.set_ylabel("Accuracy")
    ax.set_title("spambase: training accuracy keeps rising, the other two stop", loc="left")
    ax.legend(frameon=False, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "depth_curve.png", dpi=115)
    plt.close(fig)


def prune_path():
    X, y, X_val, y_val, _ = spam_split()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    alphas = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X, y).ccp_alphas[:-1]
    leaves, train, folds, val = [], [], [], []
    for a in alphas:
        tree = DecisionTreeClassifier(ccp_alpha=a, random_state=0).fit(X, y)
        leaves.append(tree.get_n_leaves())
        train.append(tree.score(X, y))
        val.append(tree.score(X_val, y_val))
        folds.append(cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=0), X, y, cv=cv).mean())
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(leaves, train, color=DARK, marker="^", markersize=3.5, linewidth=1.5, markevery=4, label="training rows")
    ax.plot(leaves, folds, color=BLUE, marker="o", markersize=3.5, linewidth=1.8, markevery=4, label="5-fold CV on the training rows")
    ax.plot(leaves, val, color=ORANGE, marker="s", markersize=3.5, linewidth=1.3, linestyle="--", markevery=4, label="validation rows")
    best = int(np.argmax(folds))
    ax.axvline(leaves[best], color="#777777", linewidth=1, linestyle=":")
    ax.text(leaves[best] + 3, 0.80, f"best CV: {leaves[best]} leaves", color="#333333")
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
    ax.set_xlabel("Leaves of the tree fitted on all training rows (log scale; a bigger alpha gives fewer leaves)")
    ax.set_ylabel("Accuracy")
    ax.set_title("spambase: cutting a full tree from 208 leaves down to about 64 helps", loc="left")
    ax.legend(frameon=False, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "prune_path.png", dpi=115)
    plt.close(fig)


def pruned_tree_top():
    X, y, _, _, names = spam_split()
    tree = DecisionTreeClassifier(ccp_alpha=0.00081, random_state=0).fit(X, y)
    fig, ax = plt.subplots(figsize=(15, 6.5))
    plot_tree(tree, max_depth=2, feature_names=names, class_names=["not spam", "spam"], filled=True,
              rounded=True, fontsize=8, ax=ax, impurity=False, precision=2)
    ax.set_title("The first three levels of the pruned tree (64 leaves in all). value = [not spam, spam]", loc="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "pruned_tree_top.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    depth_curve()
    prune_path()
    pruned_tree_top()
    print("Saved 3 pictures in", PLOTS)
