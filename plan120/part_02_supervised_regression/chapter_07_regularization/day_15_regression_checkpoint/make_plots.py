"""Make the Day 15 pictures. Same data, split and settings as the lesson.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_07_regularization/day_15_regression_checkpoint/make_plots.py

Only training and validation rows are used here. The test rows are not.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.model_selection import KFold, cross_val_score

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from price_tools import FEATURES, load_diamonds, price_model, split_rows  # noqa: E402

PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#f47230"
INK = "#222222"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=115)
    plt.close(fig)


def enet():
    return price_model(ElasticNet(alpha=0.001, l1_ratio=0.8, max_iter=20000), degree=2)


table = load_diamonds(HERE / "datasets" / "diamonds_sample.csv")
train, val, _ = split_rows(len(table))
X, y = table[FEATURES], table.price.to_numpy(float)
v3a = price_model(LinearRegression(), log_price=False).fit(X.iloc[train], y[train])
v3b = price_model(LinearRegression()).fit(X.iloc[train], y[train])
v4 = enet().fit(X.iloc[train], y[train])


def rmse(p):
    return np.sqrt(np.mean((y[val] - p) ** 2))


def ladder():
    one =LinearRegression().fit(X[["carat"]].iloc[train], y[train])
    steps = [("V1 mean baseline", rmse(np.full(len(val), y[train].mean()))),
             ("V2 carat only", rmse(one.predict(X[["carat"]].iloc[val]))),
             ("V3a all features, price", rmse(v3a.predict(X.iloc[val]))),
             ("V3b + log(price)", rmse(v3b.predict(X.iloc[val]))),
             ("V4 polynomial + ElasticNet", rmse(v4.predict(X.iloc[val])))]
    fig, ax = plt.subplots(figsize=(9, 4))
    names = [name for name, _ in steps]
    values = [value for _, value in steps]
    bars = ax.barh(names, values, color=BLUE, height=0.65)
    ax.bar_label(bars, labels=[f"{v:,.0f}" for v in values], padding=4)
    ax.invert_yaxis()
    ax.set_xlim(0, 4700)
    ax.set_xlabel("Validation RMSE in US dollars (shorter is better)")
    ax.set_title("Price predictor ladder, 1,199 validation diamonds", loc="left")
    tidy(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "ladder.png")


def predicted_vs_true():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharex=True, sharey=True)
    for ax, model, title in zip(axes, (v3a, v4), ("V3a: linear on price", "V4: polynomial + ElasticNet on log(price)")):
        p = model.predict(X.iloc[val])
        bad = p <= 0
        ax.scatter(y[val][~bad], p[~bad], s=10, color=BLUE, alpha=0.5, label="prediction above 0")
        ax.scatter(y[val][bad], p[bad], s=26, color=ORANGE, marker="x", label=f"0 or below ({bad.sum()})")
        ax.plot([0, 20000], [0, 20000], color=INK, linewidth=1.5, linestyle="--", label="perfect prediction")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("True price (US dollars)")
        ax.legend(frameon=False, loc="upper left", fontsize=9)
        tidy(ax)
    axes[0].set_ylabel("Predicted price (US dollars)")
    fig.tight_layout()
    save(fig, "predicted_vs_true.png")


def cv_folds():
    cv = KFold(5, shuffle=True, random_state=42)
    models = [("V3b linear, log price", price_model(LinearRegression()), BLUE, "o"),
              ("V4 no penalty", price_model(LinearRegression(), degree=2), ORANGE, "X"),
              ("V4 ElasticNet", enet(), INK, "s")]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for shift, (name, model, colour, marker) in zip((-0.12, 0.0, 0.12), models):
        with np.errstate(over="ignore"):
            folds = -cross_val_score(model, X.iloc[train], y[train], cv=cv, scoring="neg_root_mean_squared_error")
        ax.scatter(np.arange(1, 6) + shift, folds, s=70, color=colour, marker=marker, label=name)
    ax.set_yscale("log")
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Cross-validation fold")
    ax.set_ylabel("Fold RMSE in US dollars (log scale)")
    ax.set_title("One unpenalized fold explodes (training rows only)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    save(fig, "cv_folds.png")


if __name__ == "__main__":
    ladder()
    predicted_vs_true()
    cv_folds()
    print("Saved 3 pictures in", PLOTS)
