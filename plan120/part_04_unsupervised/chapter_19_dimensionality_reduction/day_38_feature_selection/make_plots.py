"""Make the Day 38 picture.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_04_unsupervised/chapter_19_dimensionality_reduction/day_38_feature_selection/make_plots.py
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from select_tools import cancer_tables, cv_splitter, method_makers, scaled_logistic

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
STYLES = [(BLUE, "o", "-"), ("#d9822b", "s", "--"), ("#2e9b5a", "^", "-."), ("#8a4fb3", "D", ":")]
GRID = {"color": "#dddddd", "linewidth": 0.6}


def score_curve():
    real, extended, y, names, train, val = cancer_tables()
    X, t = extended[train], y[train]
    methods = method_makers()
    sizes = [1, 2, 3, 5, 8, 10, 15, 20, 30, 72]
    everything = cross_val_score(scaled_logistic(), X, t, cv=cv_splitter(), scoring="roc_auc").mean()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (name, make), (colour, marker, line) in zip(methods.items(), STYLES):
        row = [cross_val_score(make_pipeline(StandardScaler(), make(k), scaled_logistic()[-1]), X, t, cv=cv_splitter(), scoring="roc_auc").mean() for k in sizes]
        ax.plot(range(len(sizes)), row, color=colour, marker=marker, linestyle=line, label=name)
    ax.axhline(everything, color="#555555", linewidth=1, linestyle=":", label="all 72 columns, no selection")
    ax.set_xticks(range(len(sizes)), [str(k) for k in sizes])
    ax.set_ylim(0.95, 1.0)
    ax.set_xlabel("Number of columns kept (of 72)")
    ax.set_ylabel("CV AUC on the training rows")
    ax.set_title("Score against the number of columns kept (selection inside each fold)", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(PLOTS / "score_curve.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    score_curve()
    print("Saved 1 picture in", PLOTS)
