"""Make the Day 13 pictures. The data and seeds are the same as in the lesson.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_06_measuring_models/day_13_bias_variance/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#f47230"
INK = "#222222"
GREY = "#777777"
GRID = {"color": "#dddddd", "linewidth": 0.6}
TRAIN = {"color": BLUE, "marker": "o", "linestyle": "-", "linewidth": 2, "markersize": 6}
VALID = {"color": ORANGE, "marker": "s", "linestyle": "--", "linewidth": 2, "markersize": 6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=115)
    plt.close(fig)


def true_f(x):
    return np.sin(2.5 * x + 1)


def columns(x, d):
    return np.vander(x, d + 1, increasing=True)


def fit(x, y, d):
    return np.linalg.lstsq(columns(x, d), y, rcond=None)[0]


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


def practice_data():
    rng = np.random.default_rng(42)
    x_train = rng.uniform(-1, 1, 30)
    y_train = true_f(x_train) + rng.normal(0, 0.3, 30)
    x_val = rng.uniform(-1, 1, 100)
    y_val = true_f(x_val) + rng.normal(0, 0.3, 100)
    return x_train, y_train, x_val, y_val


def three_fits():
    x, y, _, _ = practice_data()
    line = np.linspace(x.min(), x.max(), 400)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for ax, d, label in zip(axes, (1, 3, 15), ("too simple", "close to the truth", "too flexible")):
        ax.scatter(x, y, s=28, color=GREY, label="30 training points")
        ax.plot(line, true_f(line), color=INK, linestyle=":", linewidth=2, label="true curve")
        ax.plot(line, columns(line, d) @ fit(x, y, d), color=BLUE, linewidth=2, label="fitted model")
        ax.set_title(f"Degree {d}: {label}", loc="left")
        ax.set_xlabel("x")
        ax.set_ylim(-2.1, 2.1)
        tidy(ax)
    axes[0].set_ylabel("y")
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    save(fig, "three_fits.png")


def validation_curve_plot():
    x, y, xv, yv = practice_data()
    degrees = range(1, 16)
    train = [rmse(y, columns(x, d) @ fit(x, y, d)) for d in degrees]
    val = [rmse(yv, columns(xv, d) @ fit(x, y, d)) for d in degrees]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(degrees, train, label="training", **TRAIN)
    ax.plot(degrees, val, label="validation", **VALID)
    ax.axhline(0.3, color=GREY, linestyle=":", linewidth=2, label="noise level (0.3)")
    ax.set_xticks(list(degrees))
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Polynomial degree (more flexible to the right)")
    ax.set_ylabel("RMSE")
    ax.set_title("Validation curve: 30 training rows, 100 validation rows", loc="left")
    ax.legend(frameon=False, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    save(fig, "validation_curve.png")


def learning_curves():
    rng = np.random.default_rng(42)
    x_val = rng.uniform(-1, 1, 2000)
    y_val = true_f(x_val) + rng.normal(0, 0.3, 2000)
    sizes = (20, 30, 50, 100, 200, 500)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, d, label in zip(axes, (1, 9), ("high bias", "high variance")):
        rng = np.random.default_rng(100)
        train, val = [], []
        for n in sizes:
            a, b = [], []
            for _ in range(300):
                x = rng.uniform(-1, 1, n)
                y = true_f(x) + rng.normal(0, 0.3, n)
                w = fit(x, y, d)
                a.append(rmse(y, columns(x, d) @ w))
                b.append(rmse(y_val, columns(x_val, d) @ w))
            train.append(np.median(a))
            val.append(np.median(b))
        ax.plot(sizes, train, label="training", **TRAIN)
        ax.plot(sizes, val, label="validation", **VALID)
        ax.axhline(0.3, color=GREY, linestyle=":", linewidth=2, label="noise level (0.3)")
        ax.set_xscale("log")
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.minorticks_off()
        ax.set_ylim(0, 1.1)
        ax.set_title(f"Degree {d}: {label}", loc="left")
        ax.set_xlabel("Training rows (log scale)")
        tidy(ax)
    axes[0].set_ylabel("RMSE (median of 300 repeats)")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "learning_curves.png")


def simulation(degrees):
    """The fixed-position simulation of lesson section 7."""
    x_train = np.linspace(-1, 1, 30)
    x_test = np.linspace(-1, 1, 201)
    rng = np.random.default_rng(42)
    many_y = true_f(x_train) + rng.normal(0, 0.3, (2000, 30))
    for d in degrees:
        weights = np.linalg.lstsq(columns(x_train, d), many_y.T, rcond=None)[0]
        yield d, x_test, (columns(x_test, d) @ weights).T


def bias_variance_plot():
    degrees = range(1, 16)
    bias2, variance = [], []
    for _, x_test, preds in simulation(degrees):
        bias2.append(np.mean((preds.mean(axis=0) - true_f(x_test)) ** 2))
        variance.append(np.mean(preds.var(axis=0)))
    total = np.array(bias2) + np.array(variance) + 0.09
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(degrees, total, color=INK, marker="D", markersize=5, linewidth=2, label="total = bias² + variance + noise")
    ax.plot(degrees, bias2, label="bias²", **TRAIN)
    ax.plot(degrees, variance, label="variance", **VALID)
    ax.axhline(0.09, color=GREY, linestyle=":", linewidth=2, label="noise (0.09)")
    ax.set_xticks(list(degrees))
    ax.set_ylim(0, 0.40)
    ax.set_xlabel("Polynomial degree")
    ax.set_ylabel("Mean squared error")
    ax.set_title("Bias falls and variance rises (2,000 training sets)", loc="left")
    ax.legend(frameon=False, loc="upper right")
    tidy(ax)
    fig.tight_layout()
    save(fig, "bias_variance.png")


def many_fits():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    labels = ("high bias, low variance", "low bias, low variance", "low bias, high variance")
    for ax, (d, x_test, preds), label in zip(axes, simulation((1, 4, 15)), labels):
        for row in preds[:20]:
            ax.plot(x_test, row, color=BLUE, linewidth=0.8, alpha=0.45)
        ax.plot([], [], color=BLUE, linewidth=1.5, label="20 fitted curves")
        ax.plot(x_test, true_f(x_test), color=INK, linestyle="--", linewidth=2.2, label="true curve")
        ax.set_title(f"Degree {d}: {label}", loc="left", fontsize=11)
        ax.set_xlabel("x")
        ax.set_ylim(-2.1, 2.1)
        tidy(ax)
    axes[0].set_ylabel("y")
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    save(fig, "many_fits.png")


def diabetes_learning_curves():
    data = load_diabetes(as_frame=True, scaled=False)
    X, y = data.data, data.target.to_numpy()
    order = np.random.default_rng(42).permutation(442)
    train, val = order[:309], order[309:375]
    recipes = [("age only: high bias", ["age"], 1), ("all 10 columns", list(X.columns), 1),
               ("65 columns: high variance", list(X.columns), 2)]
    sizes = (20, 40, 80, 100, 150, 200, 309)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), sharey=True)
    for ax, (title, cols, degree) in zip(axes, recipes):
        A = X[cols].to_numpy()
        rng = np.random.default_rng(0)
        curve_train, curve_val = [], []
        for n in sizes:
            a, b = [], []
            for _ in range(200 if n < 309 else 1):
                rows = rng.choice(train, n, replace=False)
                model = make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False),
                                      LinearRegression()).fit(A[rows], y[rows])
                a.append(rmse(y[rows], model.predict(A[rows])))
                b.append(rmse(y[val], model.predict(A[val])))
            curve_train.append(np.median(a))
            curve_val.append(np.median(b))
        shown = [i for i, n in enumerate(sizes) if n >= 100]
        ax.plot([sizes[i] for i in shown], [curve_train[i] for i in shown], label="training", **TRAIN)
        ax.plot([sizes[i] for i in shown], [curve_val[i] for i in shown], label="validation", **VALID)
        ax.axhline(75.30, color=GREY, linestyle=":", linewidth=2, label="mean baseline, validation")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Training rows (from 100)")
        ax.set_xticks([100, 150, 200, 250, 309])
        ax.set_ylim(0, 175)
        tidy(ax)
    axes[0].set_ylabel("RMSE (median of 200 random groups)")
    axes[2].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "diabetes_learning_curves.png")


if __name__ == "__main__":
    three_fits()
    validation_curve_plot()
    learning_curves()
    bias_variance_plot()
    many_fits()
    diabetes_learning_curves()
    print("Saved 6 pictures in", PLOTS)
