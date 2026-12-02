"""Make the Day 27 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_14_decision_trees/day_27_tree_splits/make_plots.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from tree_tools import best_threshold, cancer_split, information_gain

PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#c9621a"


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def impurity_curves():
    p = np.linspace(0.001, 0.999, 400)
    gini = 1 - p ** 2 - (1 - p) ** 2
    entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(p, entropy, color=BLUE, linewidth=2.2, label="entropy (highest value 1)")
    ax.plot(p, gini, color=ORANGE, linewidth=2.2, linestyle="--", label="Gini (highest value 0.5)")
    ax.plot([9 / 14], [0.9403], marker="o", color=BLUE, markersize=8)
    ax.plot([9 / 14], [0.4592], marker="s", color=ORANGE, markersize=8)
    ax.annotate("9 yes and 5 no:\nentropy 0.940, Gini 0.459", (9 / 14, 0.9403), xytext=(0.37, 0.63),
                arrowprops={"arrowstyle": "->", "color": "#555555"})
    ax.set_xlabel("Share of class 'yes' in the group")
    ax.set_ylabel("Impurity")
    ax.set_title("Two classes: both are 0 for a pure group and highest at 50 / 50", loc="left")
    ax.legend(frameon=False, loc="lower center")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "impurity_curves.png", dpi=115)
    plt.close(fig)


def gain_curve():
    X, y, _, _ = cancer_split()
    x = X["worst radius"].to_numpy()
    values = np.unique(x)
    cuts = (values[:-1] + values[1:]) / 2
    fig, ax = plt.subplots(figsize=(8, 4.2))
    styles = [("gini", BLUE, "o", "-", "Gini gain"), ("entropy", ORANGE, "s", "--", "entropy gain (information gain)")]
    for kind, colour, marker, line, label in styles:
        gains = np.array([information_gain(y, [y[x <= c], y[x > c]], kind) for c in cuts])
        ax.plot(cuts, gains / gains.max(), color=colour, linestyle=line, linewidth=1.6, marker=marker,
                markersize=3.5, markevery=12, label=label)
    best, _ = best_threshold(x, y, "gini")
    ax.axvline(best, color="#555555", linewidth=1, linestyle=":")
    ax.text(best + 0.3, 0.12, f"best cut {best:.3f}", color="#333333")
    ax.set_xlabel("Cut point for 'worst radius' (question: worst radius <= cut)")
    ax.set_ylabel("Gain, divided by its own highest value")
    ax.set_title("Both criteria rise and fall together and peak at the same cut", loc="left")
    ax.legend(frameon=False, loc="upper right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "gain_curve.png", dpi=115)
    plt.close(fig)


def tree_picture():
    X, y, _, _ = cancer_split()
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    fig, ax = plt.subplots(figsize=(17, 7.5))
    plot_tree(tree, feature_names=list(X.columns), class_names=["benign", "malignant"], filled=True,
              rounded=True, fontsize=8, ax=ax, impurity=True, precision=2)
    ax.set_title("Tree of depth 3 on the 398 training rows (Gini). value = [benign, malignant]", loc="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "tree_depth3.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    impurity_curves()
    gain_curve()
    tree_picture()
    print("Saved 3 pictures in", PLOTS)
