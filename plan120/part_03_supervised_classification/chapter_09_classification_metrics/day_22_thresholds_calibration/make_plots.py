"""Make the Day 22 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_22_thresholds_calibration/make_plots.py

Only validation rows are drawn. The test rows are not used.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN, INK = "#2a78d6", "#d9822b", "#2b8a5a", "#222222"
GRID = {"color": "#dddddd", "linewidth": 0.6}
C_FP, C_FN = 20, 200

data = pd.read_csv(HERE / "datasets" / "churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
truth = y[val]


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def cost_at(scores, t):
    called = scores >= t
    return C_FP * (called & (truth == 0)).sum() + C_FN * (~called & (truth == 1)).sum()


def cost_curve():
    scores = RandomForestClassifier(300, random_state=0).fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
    grid = np.linspace(0, 0.8, 401)
    costs = [cost_at(scores, t) for t in grid]
    candidates = np.unique(np.r_[scores, np.inf])
    candidate_costs = np.array([cost_at(scores, t) for t in candidates])
    best = candidates[np.flatnonzero(candidate_costs == candidate_costs.min())[-1]]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(grid, costs, color=BLUE, linewidth=2)
    marks = [(0.5, "default 0.5", "o", (0.28, 6200)), (C_FP / (C_FP + C_FN), "formula 0.091", "s", (0.14, 4500)),
             (best, f"best {best:.3f}", "^", (0.14, 3700))]
    for t, label, marker, text_at in marks:
        ax.plot([t], [cost_at(scores, t)], marker=marker, markersize=9, color=INK, markerfacecolor="white", markeredgewidth=1.8)
        ax.annotate(f"{label}: cost {cost_at(scores, t):,}", (t, cost_at(scores, t)), xytext=text_at, fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": "#777777"})
    ax.set_xlabel("Threshold: send the offer when the score is at least this")
    ax.set_ylabel("Cost on the validation rows (20 per false alarm, 200 per miss)")
    ax.set_title("Random forest, 472 validation customers: the cost at every threshold", loc="left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "cost_curve.png", dpi=115)
    plt.close(fig)


def reliability():
    balanced = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000, class_weight="balanced"))
    curves = [("random forest", RandomForestClassifier(300, random_state=0), BLUE, "-", "o"),
              ("logistic, balanced", balanced, ORANGE, "--", "s"),
              ("logistic, balanced + sigmoid map", CalibratedClassifierCV(balanced, method="sigmoid", cv=5), GREEN, ":", "^")]
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, label="perfect calibration")
    for name, model, colour, style, marker in curves:
        p = model.fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
        real, predicted = calibration_curve(truth, p, n_bins=8, strategy="quantile")
        ax.plot(predicted, real, color=colour, linestyle=style, marker=marker, markersize=6, linewidth=2, label=name)
    ax.set_xlabel("Mean predicted probability in the bin")
    ax.set_ylabel("Real share of churners in the bin")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Reliability diagram on the 472 validation customers", loc="left")
    ax.legend(loc="upper left", frameon=False)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "reliability.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    cost_curve()
    reliability()
    print("Saved 2 pictures in", PLOTS)
