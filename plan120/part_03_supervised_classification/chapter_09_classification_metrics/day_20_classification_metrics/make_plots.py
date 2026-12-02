"""Make the Day 20 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_20_classification_metrics/make_plots.py

Only validation rows are drawn. The test rows are not used.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN, INK = "#2a78d6", "#d9822b", "#2b8a5a", "#222222"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def split(n):
    order = np.random.default_rng(42).permutation(n)
    a = int(0.70 * n)
    return order[:a], order[a:a + int(0.15 * n)]


def threshold_sweep():
    data = pd.read_csv(HERE / "datasets" / "spambase.csv")
    X, y = data.drop(columns="class").to_numpy(), data["class"].to_numpy()
    train, val = split(len(y))
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)).fit(X[train], y[train])
    scores, truth = model.predict_proba(X[val])[:, 1], y[val]
    thresholds = np.linspace(0.01, 0.99, 99)
    precision, recall, fpr = [], [], []
    for t in thresholds:
        pred = scores >= t
        tp, fp = (pred & (truth == 1)).sum(), (pred & (truth == 0)).sum()
        precision.append(tp / (tp + fp) if tp + fp else np.nan)
        recall.append(tp / (truth == 1).sum())
        fpr.append(fp / (truth == 0).sum())
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(thresholds, precision, color=BLUE, linestyle="-", marker="o", markevery=10, markersize=5, label="precision")
    ax.plot(thresholds, recall, color=ORANGE, linestyle="--", marker="s", markevery=10, markersize=5, label="recall")
    ax.plot(thresholds, fpr, color=INK, linestyle=":", marker="^", markevery=10, markersize=5, label="false-positive rate")
    ax.axvline(0.5, color="#999999", linewidth=1)
    ax.text(0.51, 0.3, "threshold 0.5", color="#555555", fontsize=9)
    ax.set_xlabel("Threshold: say 'spam' when the score is at least this")
    ax.set_ylabel("Value (0 to 1)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Spam model, 690 validation emails: one threshold, three numbers", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), frameon=False)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "threshold_sweep.png", dpi=115)
    plt.close(fig)


def roc_pr_churn():
    data = pd.read_csv(HERE / "datasets" / "churn.csv")
    X, y = data.drop(columns="churn"), data["churn"].to_numpy()
    train, val = split(len(y))
    models = [("logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)), BLUE, "-", "o"),
              ("gradient boosting", HistGradientBoostingClassifier(random_state=0), ORANGE, "--", "s"),
              ("random forest", RandomForestClassifier(300, random_state=0), GREEN, ":", "^")]
    truth = y[val]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
    for name, model, colour, style, marker in models:
        scores = model.fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
        fpr, tpr, _ = roc_curve(truth, scores)
        precision, recall, _ = precision_recall_curve(truth, scores)
        left.plot(fpr, tpr, color=colour, linestyle=style, linewidth=2, marker=marker, markevery=max(len(fpr) // 8, 1),
                  markersize=5, label=f"{name}: AUC {roc_auc_score(truth, scores):.3f}")
        right.plot(recall, precision, color=colour, linestyle=style, linewidth=2, marker=marker, markevery=max(len(recall) // 8, 1),
                   markersize=5, label=f"{name}: AP {average_precision_score(truth, scores):.3f}")
    left.plot([0, 1], [0, 1], color="#999999", linewidth=1, label="random: AUC 0.5")
    right.axhline(truth.mean(), color="#999999", linewidth=1, label=f"random: AP {truth.mean():.3f}")
    left.set_xlabel("False-positive rate")
    left.set_ylabel("Recall (true-positive rate)")
    left.set_title("ROC curve", loc="left")
    right.set_xlabel("Recall")
    right.set_ylabel("Precision")
    right.set_ylim(0, 1.02)
    right.set_title("Precision-recall curve", loc="left")
    for ax in (left, right):
        ax.legend(loc="lower right" if ax is left else "lower left", frameon=False, fontsize=9)
        tidy(ax)
    fig.suptitle("Churn, 472 validation customers (77 left): the same three models")
    fig.tight_layout()
    fig.savefig(PLOTS / "roc_pr_churn.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    threshold_sweep()
    roc_pr_churn()
    print("Saved 2 pictures in", PLOTS)
