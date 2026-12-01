"""Make the Day 12 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_06_measuring_models/day_12_regression_metrics/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
DARK = "#444444"
GREY = "#999999"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def diabetes_predictions():
    """Day 1 split. Return the true and the predicted validation values (10 features)."""
    frame = load_diabetes(as_frame=True, scaled=False).frame
    order = np.random.default_rng(42).permutation(442)
    train, val = frame.iloc[order[:309]], frame.iloc[order[309:375]]
    features = [c for c in frame.columns if c != "target"]
    pred = LinearRegression().fit(train[features], train.target).predict(val[features])
    return val.target.to_numpy(), pred


def pred_vs_actual(y, pred):
    r2 = metrics.r2_score(y, pred)
    close = int((np.abs(y - pred) / y <= 0.20).sum())
    low = min(y.min(), pred.min()) - 15
    high = max(y.max(), pred.max()) + 15
    line = np.array([low, high])
    print(f"true values {y.min():.0f} to {y.max():.0f}, predictions {pred.min():.1f} to {pred.max():.1f}")

    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.fill_between(line, line * 0.8, line * 1.2, color="#e6e6e6", label="prediction within 20% of the truth")
    ax.plot(line, line, color=DARK, linewidth=1.2, linestyle="--", label="perfect prediction")
    ax.scatter(y, pred, s=36, color=BLUE, edgecolors="white", linewidths=0.8, label="one patient")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_xlabel("True value")
    ax.set_ylabel("Predicted value")
    ax.set_title(f"R² = {r2:.2f}, but only {close} of {len(y)} patients are within 20%", loc="left")
    ax.legend(frameon=False, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "pred_vs_actual.png", dpi=115)
    plt.close(fig)


def outliers(y, pred):
    three = np.random.default_rng(0).choice(len(y), 3, replace=False)
    sizes = np.arange(0, 1001, 50)
    series = {"RMSE": [], "MAE": [], "median absolute error": []}
    for added in sizes:
        changed = y.astype(float).copy()
        changed[three] += added
        series["RMSE"].append(metrics.root_mean_squared_error(changed, pred))
        series["MAE"].append(metrics.mean_absolute_error(changed, pred))
        series["median absolute error"].append(metrics.median_absolute_error(changed, pred))
    styles = [dict(color=BLUE, marker="o", linestyle="-"),
              dict(color=DARK, marker="s", linestyle="--"),
              dict(color=GREY, marker="^", linestyle=":")]

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for (name, values), style in zip(series.items(), styles):
        ax.plot(sizes, values, label=name, linewidth=2, markersize=5, **style)
    ax.set_xlabel("Amount added to the true value of 3 of the 66 patients (made-up error)")
    ax.set_ylabel("Metric value (units of the target)")
    ax.set_ylim(0, 235)
    ax.set_title("Three bad rows: RMSE rises fastest, MAE also rises", loc="left")
    ax.legend(frameon=False, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "outliers.png", dpi=115)
    plt.close(fig)


def bike_mape():
    bikes = pd.read_csv(HERE / "datasets" / "bike_hourly.csv")
    train = bikes[bikes.year == 2011]
    val = bikes[(bikes.year == 2012) & (bikes.month <= 6)]
    table = train.groupby(["hour", "workingday"]).rentals.mean().rename("forecast")
    val = val.join(table, on=["hour", "workingday"])
    error = (val.rentals - val.forecast).abs()
    labels = ["1-10", "11-50", "51-200", "201-400", "401+"]
    band = pd.cut(val.rentals, [0, 10, 50, 200, 400, 1000], labels=labels)
    mae = error.groupby(band, observed=False).mean()
    mape = (100 * error / val.rentals).groupby(band, observed=False).mean()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, values, title, ylabel, fmt in [
            (axes[0], mae, "MAE: busy hours look worst", "MAE (bikes)", "%.0f"),
            (axes[1], mape, "MAPE: quiet hours look worst", "MAPE (percent)", "%.0f%%")]:
        bars = ax.bar(labels, values.to_numpy(), color=BLUE, edgecolor="white")
        ax.bar_label(bars, fmt=fmt, fontsize=9, padding=2)
        ax.set_title(title, loc="left")
        ax.set_xlabel("True rentals in the hour")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, values.max() * 1.15)
        tidy(ax)
        ax.grid(axis="x", visible=False)
    fig.suptitle("The same forecast, two stories (bike rentals, January to June 2012)")
    fig.tight_layout()
    fig.savefig(PLOTS / "bike_mape.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    truth, predicted = diabetes_predictions()
    pred_vs_actual(truth, predicted)
    outliers(truth, predicted)
    bike_mape()
    print("Saved 3 pictures in", PLOTS)
