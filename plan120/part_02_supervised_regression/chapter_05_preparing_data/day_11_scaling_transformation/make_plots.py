"""Make the Day 11 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_05_preparing_data/day_11_scaling_transformation/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, QuantileTransformer,
                                   RobustScaler, StandardScaler)
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
GRID = {"color": "#dddddd", "linewidth": 0.6}
SKEWED = ["MedInc", "AveRooms", "AveBedrms", "Population", "AveOccup"]


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)


def load():
    data = pd.read_csv(HERE / "datasets" / "california_housing.csv")
    rows = np.random.default_rng(42).permutation(len(data))
    return data.iloc[rows[:14448]], data.iloc[rows[14448:17544]]


def skew_log(train):
    raw = train.Population
    logged = np.log1p(raw)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, values, title, label in [(axes[0], raw, "Raw", "Population"),
                                     (axes[1], logged, "After log1p", "ln(1 + Population)")]:
        ax.hist(values, bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
        ax.set_title(f"{title}:  skew = {values.skew():.2f}", loc="left")
        ax.set_xlabel(label)
        tidy(ax)
    axes[0].set_ylabel("Number of areas")
    fig.suptitle("Population of the training areas (California, 1990)")
    fig.tight_layout()
    fig.savefig(PLOTS / "skew_log.png", dpi=115)
    plt.close(fig)


def shapes(train):
    x = train[["MedInc"]]
    versions = [
        ("raw", x.to_numpy()),
        ("min-max", MinMaxScaler().fit_transform(x)),
        ("standard", StandardScaler().fit_transform(x)),
        ("robust", RobustScaler().fit_transform(x)),
        ("log1p (new shape)", np.log1p(x.to_numpy())),
        ("quantile to normal (new shape)",
         QuantileTransformer(output_distribution="normal", subsample=None).fit_transform(x)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    for ax, (name, values) in zip(axes.ravel(), versions):
        ax.hist(values[:, 0], bins=50, color=BLUE, edgecolor="white", linewidth=0.4)
        ax.set_title(name, loc="left")
        tidy(ax)
    fig.suptitle("MedInc (training rows): three scalers keep the shape, log and quantile change it")
    fig.supxlabel("Value of the column after the change")
    fig.supylabel("Number of areas")
    fig.tight_layout()
    fig.savefig(PLOTS / "shapes.png", dpi=115)
    plt.close(fig)


def knn_vs_tree(train, val):
    X_train, X_val = train.drop(columns="MedHouseVal"), val.drop(columns="MedHouseVal")
    log_then_standard = make_pipeline(
        ColumnTransformer([("log", FunctionTransformer(np.log1p), SKEWED)], remainder="passthrough"),
        StandardScaler())
    steps = {"none": "passthrough", "standard": StandardScaler(), "robust": RobustScaler(),
             "log + standard": log_then_standard}
    models = {"KNN (k = 10)": lambda: KNeighborsRegressor(10),
              "decision tree (depth 8)": lambda: DecisionTreeRegressor(max_depth=8, random_state=42),
              "linear regression": lambda: LinearRegression()}
    styles = [{"color": BLUE}, {"color": "#bbbbbb", "hatch": "///"}, {"color": "#444444", "hatch": ".."}]
    positions, width = np.arange(len(steps)), 0.27

    fig, ax = plt.subplots(figsize=(10, 5.2))
    for j, ((name, make), style) in enumerate(zip(models.items(), styles)):
        scores = []
        for step in steps.values():
            pred = make_pipeline(step, make()).fit(X_train, train.MedHouseVal).predict(X_val)
            scores.append(np.sqrt(np.mean((val.MedHouseVal - pred) ** 2)))
        bars = ax.bar(positions + (j - 1) * width, scores, width, label=name, edgecolor="white", **style)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
    baseline = np.sqrt(np.mean((val.MedHouseVal - train.MedHouseVal.mean()) ** 2))
    ax.axhline(baseline, color="#222222", linestyle="--", linewidth=1)
    ax.text(3.45, baseline + 0.02, f"baseline {baseline:.2f}", ha="right", fontsize=9)
    ax.set_xticks(positions, list(steps))
    ax.set_xlabel("What was done to the features")
    ax.set_ylabel("Validation RMSE (lower is better)")
    ax.set_ylim(0, 1.45)
    ax.set_title("Scaling changes KNN a lot, the tree hardly at all", loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "knn_vs_tree.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    train_rows, val_rows = load()
    skew_log(train_rows)
    shapes(train_rows)
    knn_vs_tree(train_rows, val_rows)
    print("Saved 3 pictures in", PLOTS)
