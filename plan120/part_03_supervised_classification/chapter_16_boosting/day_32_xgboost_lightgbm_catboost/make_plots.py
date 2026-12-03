"""Make the Day 32 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_16_boosting/day_32_xgboost_lightgbm_catboost/make_plots.py
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from gbm_tools import adult_split, fitted_models

warnings.filterwarnings("ignore")
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#c9621a"
DARK = "#222222"


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)


def curves(models):
    history = {
        "XGBoost": (models["xgboost"].evals_result()["validation_0"]["logloss"], models["xgboost"].best_iteration + 1, BLUE, "-", "o"),
        "LightGBM": (models["lightgbm"].evals_result_["valid_0"]["binary_logloss"], models["lightgbm"].best_iteration_, ORANGE, "--", "s"),
        "CatBoost": (models["catboost"].get_evals_result()["validation"]["Logloss"], models["catboost"].get_best_iteration() + 1, DARK, ":", "^"),
    }
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for name, (loss, best, colour, line, marker) in history.items():
        loss = np.asarray(loss)
        ax.plot(np.arange(1, len(loss) + 1), loss, color=colour, linestyle=line, linewidth=1.9, label=name)
        ax.plot(best, loss[best - 1], marker=marker, markersize=9, color=colour, markeredgecolor="white", markeredgewidth=1.2)
    ax.set_xscale("log")
    ax.set_ylim(0.255, 0.45)
    ax.set_xlabel("Number of trees (log scale)")
    ax.set_ylabel("Log loss on the watched rows (lower is better)")
    ax.set_title("Adult: all fall, then go flat. The marker is the tree that is kept", loc="left")
    ax.legend(frameon=False, loc="upper right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "curves.png", dpi=115)
    plt.close(fig)


def importance(models):
    booster = models["xgboost"].get_booster()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, kind, title in zip(axes, ["weight", "gain"], ["weight: how often a column is used", "gain: loss saved by its questions"]):
        scores = pd.Series(booster.get_score(importance_type=kind))
        top = (scores / scores.sum()).sort_values(ascending=False).head(8)[::-1]
        ax.barh(top.index, top.values * 100, color=BLUE, height=0.65)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Share of the total (%)")
        tidy(ax)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(PLOTS / "importance.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    X, y, _, _ = adult_split()
    fitted = fitted_models(X, y, ["xgboost", "lightgbm", "catboost"])
    curves(fitted)
    importance(fitted)
    print("Saved 2 pictures in", PLOTS)
