"""Make the Day 14 pictures. The data and settings are the same as in the lesson.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_07_regularization/day_14_regularization_polynomial/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#f47230"
INK = "#222222"
GREY = "#777777"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=115)
    plt.close(fig)


def log_ticks(ax, values):
    ax.set_xscale("log")
    ax.set_xticks(values, [f"{v:g}" for v in values])
    ax.minorticks_off()


def penalty_one_weight():
    lam = np.linspace(0, 5, 501)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(lam, 2 / (1 + lam), color=BLUE, linewidth=2.2, label="Ridge: never reaches 0 here")
    ax.plot(lam, np.maximum(2 - lam, 0), color=ORANGE, linewidth=2.2, linestyle="--",
            label="Lasso: exactly 0 from λ = 2")
    ax.plot(lam, np.maximum(2 - 0.5 * lam, 0) / (1 + 0.5 * lam), color=INK, linewidth=2.2, linestyle=":",
            label="ElasticNet (ρ = 0.5): exactly 0 from λ = 4")
    ax.axhline(0, color=GREY, linewidth=1)
    ax.set_xlabel("Penalty strength λ")
    ax.set_ylabel("Best weight w")
    ax.set_title("One weight: least squares gives w = 2 at λ = 0", loc="left")
    ax.legend(frameon=False)
    tidy(ax)
    fig.tight_layout()
    save(fig, "penalty_one_weight.png")


def taxi_pace():
    t = pd.read_csv(HERE / "datasets" / "taxis.csv", parse_dates=["pickup", "dropoff"])
    minutes = (t.dropoff - t.pickup).dt.total_seconds() / 60
    train = np.random.default_rng(42).permutation(len(t))[:4503]
    pace = (minutes / t.distance)[train][t.distance[train] > 0]
    by_hour = pace.groupby(t.pickup.dt.hour).median()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axvspan(7.6, 18.4, color="#eeeeee", label="hours 8 to 18")
    ax.plot(by_hour.index, by_hour.values, color=BLUE, marker="o", linewidth=2, label="median pace")
    ax.set_xticks(range(0, 24))
    ax.set_ylim(0, 8.5)
    ax.set_xlabel("Pickup hour")
    ax.set_ylabel("Minutes per mile (median)")
    ax.set_title("Taxi trips, training rows: each mile takes longer in the daytime", loc="left")
    ax.legend(frameon=False, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    save(fig, "taxi_pace.png")


def diabetes_65():
    data = load_diabetes(as_frame=True, scaled=False)
    X, y = data.data, data.target.to_numpy()
    order = np.random.default_rng(42).permutation(442)
    train, val = order[:309], order[309:375]
    maker = PolynomialFeatures(2, include_bias=False).fit(X.iloc[train])
    scaler = StandardScaler().fit(maker.transform(X.iloc[train]))
    A = scaler.transform(maker.transform(X))
    return A, y, train, val, list(maker.get_feature_names_out())


def fit(kind, lam, A, y):
    model = Ridge(alpha=lam) if kind == "Ridge" else Lasso(alpha=lam, max_iter=100000)
    return model.fit(A, y)


def coef_paths():
    A, y, train, _, names = diabetes_65()
    shown = [("bmi", ORANGE, "--"), ("s5", INK, "-"), ("bmi bp", BLUE, "-.")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    settings = [("Ridge", np.logspace(0, 4, 60), [1, 10, 100, 1000, 10000]),
                ("Lasso", np.logspace(-1, np.log10(60), 60), [0.1, 0.3, 1, 3, 10, 30, 60])]
    for ax, (kind, lambdas, ticks) in zip(axes, settings):
        paths = np.array([fit(kind, lam, A[train], y[train]).coef_ for lam in lambdas])
        ax.plot(lambdas, paths, color="#c9c9c9", linewidth=0.9)
        for name, colour, style in shown:
            ax.plot(lambdas, paths[:, names.index(name)], color=colour, linestyle=style, linewidth=2.4, label=name)
        ax.plot([], [], color="#c9c9c9", label="the other 62 weights")
        ax.axhline(0, color=GREY, linewidth=1)
        log_ticks(ax, ticks)
        ax.set_xlabel("λ (scikit-learn alpha)")
        ax.set_title(f"{kind}: " + ("weights shrink together" if kind == "Ridge" else "weights drop to exactly 0"),
                     loc="left")
        tidy(ax)
    axes[0].set_ylabel("Weight (standardized columns)")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "coef_paths.png")


def rmse_vs_lambda():
    A, y, train, val, _ = diabetes_65()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    # the last number is the lambda that cross-validation chose in lesson section 10
    settings = [("Ridge", np.logspace(-2, 4, 61), [0.01, 0.1, 1, 10, 100, 1000, 10000], 10 ** 1.2),
                ("Lasso", np.logspace(-1, np.log10(60), 50), [0.1, 0.3, 1, 3, 10, 30, 60], 10 ** -0.5)]
    for ax, (kind, lambdas, ticks, chosen) in zip(axes, settings):
        train_score, val_score = [], []
        for lam in lambdas:
            model = fit(kind, lam, A[train], y[train])
            train_score.append(np.sqrt(np.mean((y[train] - model.predict(A[train])) ** 2)))
            val_score.append(np.sqrt(np.mean((y[val] - model.predict(A[val])) ** 2)))
        ax.plot(lambdas, train_score, color=BLUE, linewidth=2, label="training")
        ax.plot(lambdas, val_score, color=ORANGE, linewidth=2, linestyle="--", label="validation")
        ax.axhline(48.53, color=GREY, linewidth=1.8, linestyle=":", label="linear OLS, validation (48.53)")
        ax.axvline(chosen, color=INK, linewidth=1, linestyle="-.", label="λ chosen by CV")
        log_ticks(ax, ticks)
        ax.set_ylim(45, 80)
        ax.set_xlabel("λ (scikit-learn alpha)")
        ax.set_title(f"{kind}, 65 columns", loc="left")
        tidy(ax)
    axes[0].set_ylabel("RMSE")
    # "upper center" is empty space, so the legend does not sit on the vertical line
    axes[1].legend(frameon=False, loc="upper center")
    fig.tight_layout()
    save(fig, "rmse_vs_lambda.png")


if __name__ == "__main__":
    penalty_one_weight()
    taxi_pace()
    coef_paths()
    rmse_vs_lambda()
    print("Saved 4 pictures in", PLOTS)
