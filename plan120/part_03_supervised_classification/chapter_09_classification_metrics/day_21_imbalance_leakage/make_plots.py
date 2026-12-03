"""Make the Day 21 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_21_imbalance_leakage/make_plots.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from fraud_tools import payments_split

PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#c9621a"
DARK = "#222222"
GREY = "#b8b8b8"


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def smote(X_min, n_new, k=5, seed=0):
    """The same SMOTE as in the lesson (section 3). It also returns the two parents of each new point."""
    rng = np.random.default_rng(seed)
    d = np.linalg.norm(X_min[:, None, :] - X_min[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    nearest = np.argsort(d, axis=1)[:, :k]
    i = rng.integers(0, len(X_min), n_new)
    j = nearest[i, rng.integers(0, k, n_new)]
    lam = rng.random((n_new, 1))
    return X_min[i] + lam * (X_min[j] - X_min[i]), i, j


def smote_idea():
    X, y, _, _, names = payments_split()
    two = np.c_[X[:, names.index("distance_km")], np.log10(X[:, names.index("amount")])]
    scale = two.std(axis=0)                                    # distances need columns on the same scale
    fraud = two[y == 1] / scale
    new, i, j = smote(fraud, 25, k=5, seed=3)
    new, fraud_plot = new * scale, fraud * scale
    rng = np.random.default_rng(0)
    normal = two[y == 0][rng.choice((y == 0).sum(), 600, replace=False)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(normal[:, 0], normal[:, 1], s=7, color=GREY, alpha=0.5, label="normal payments (600 of them)")
    for a, b in zip(i, j):
        ax.plot(*zip(fraud_plot[a], fraud_plot[b]), color=ORANGE, linewidth=0.9, alpha=0.8, zorder=2)
    ax.scatter(*fraud_plot.T, s=22, color=BLUE, edgecolors="white", linewidths=0.5, zorder=3, label="real fraud rows (422)")
    ax.scatter(new[:, 0], new[:, 1], s=36, marker="^", color=ORANGE, edgecolors=DARK, linewidths=0.7, zorder=4,
               label="25 new rows made by SMOTE (each on a line)")
    ax.set_xlim(0, 110)
    ax.set_xlabel("distance from home (km)")
    ax.set_ylabel("log10 of the amount")
    ax.set_title("SMOTE puts new points on lines between real fraud rows", loc="left")
    ax.legend(frameon=False, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "smote_idea.png", dpi=115)
    plt.close(fig)


def pr_curves():
    X, y, X_val, y_val, _ = payments_split()
    logistic = lambda **options: LogisticRegression(max_iter=2000, **options)
    models = [
        ("plain", make_pipeline(StandardScaler(), logistic()), BLUE, "-", "o", 2.4, 90),
        ("class weights", make_pipeline(StandardScaler(), logistic(class_weight="balanced")), ORANGE, "--", "s", 1.8, 230),
        ("SMOTE", make_pipeline(StandardScaler(), SMOTE(random_state=0), logistic()), DARK, ":", "^", 1.8, 80),
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, model, colour, style, marker, width, size in models:
        score = model.fit(X, y).predict_proba(X_val)[:, 1]
        precision, recall, _ = precision_recall_curve(y_val, score)
        ax.plot(recall, precision, color=colour, linestyle=style, linewidth=width, label=f"{name}: the curve")
        pred = score >= 0.5
        ax.scatter(recall_score(y_val, pred), precision_score(y_val, pred), s=size, marker=marker, color=colour,
                   edgecolors="white", linewidths=1.2, zorder=5, label=f"{name}: the point at cut 0.5")
    plain = models[0][1]
    out_of_fold = cross_val_predict(plain, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    p, r, cuts = precision_recall_curve(y, out_of_fold)
    best = cuts[np.nanargmax(2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1]))]
    score = plain.predict_proba(X_val)[:, 1]
    pred = score >= best
    ax.scatter(recall_score(y_val, pred), precision_score(y_val, pred), s=110, marker="D", color="white",
               edgecolors=BLUE, linewidths=2, zorder=6, label=f"plain: the point at the tuned cut {best:.3f}")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Weights and SMOTE move the point along one curve (validation rows)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "pr_curves.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    smote_idea()
    pr_curves()
    print("Saved 2 pictures in", PLOTS)
