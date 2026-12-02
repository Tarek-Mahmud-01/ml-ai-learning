"""Make the Day 26 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_13_choosing_models/day_26_model_shootout/make_plots.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from shootout_tools import DATASETS, MODELS, folds, new_model, train_and_validation, with_prep

PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
STYLES = {"raw": {"color": BLUE, "marker": "o", "label": "raw"},
          "scaled": {"color": "#c9621a", "marker": "s", "label": "standard scaled"},
          "log+scaled": {"color": "#222222", "marker": "^", "label": "log, then scaled"}}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def cv_scores():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    shifts = {"raw": -0.22, "scaled": 0.0, "log+scaled": 0.22}
    for ax, data in zip(axes, DATASETS):
        X, y, _, _ = train_and_validation(data)
        preps = ["raw", "scaled"] + (["log+scaled"] if data == "spambase" else [])
        for prep in preps:
            means, stds = [], []
            for model in MODELS:
                s = cross_val_score(with_prep(prep, new_model(model)), X, y, cv=folds())
                means.append(s.mean())
                stds.append(s.std())
            style = STYLES[prep]
            ax.errorbar(means, np.arange(len(MODELS)) + shifts[prep], xerr=stds, linestyle="none",
                        marker=style["marker"], color=style["color"], markersize=7, capsize=3,
                        label=style["label"])
        ax.set_title(data, loc="left")
        ax.set_xlabel("5-fold CV accuracy (line = ± 1 std of the folds)")
        tidy(ax)
    axes[0].set_yticks(range(len(MODELS)), MODELS)
    axes[0].set_ylabel("Model (default settings)")
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.93), frameon=False)
    fig.suptitle("The best model and the best preparation change with the dataset")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(PLOTS / "cv_scores.png", dpi=115)
    plt.close(fig)


def spam_folds():
    X, y, _, _ = train_and_validation("spambase")
    pairs = [("SVM (C=10, gamma=0.01)", SVC(C=10, gamma=0.01), "o", "-", BLUE),
             ("logistic (C=1)", LogisticRegression(max_iter=5000), "s", "--", "#c9621a")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, model, marker, line, colour in pairs:
        s = cross_val_score(with_prep("log+scaled", model), X, y, cv=folds())
        ax.plot(range(1, 6), s, marker=marker, linestyle=line, color=colour, linewidth=2, label=name)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Fold number")
    ax.set_ylabel("Accuracy on the held-out fold")
    ax.set_title("spambase: the folds differ more than the two models do", loc="left")
    ax.legend(frameon=False)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "spam_folds.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    cv_scores()
    spam_folds()
    print("Saved 2 pictures in", PLOTS)
