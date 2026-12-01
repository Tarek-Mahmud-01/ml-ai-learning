"""Make the Day 8 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_02_supervised_regression/chapter_04_linear_regression/day_08_assumptions_p_values/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from scipy import stats
from sklearn.datasets import load_diabetes

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
DARK = "#222222"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def residual_panel(ax, x, residuals, title, x_label, size=16):
    ax.scatter(x, residuals, s=size, color=BLUE, alpha=0.65)
    ax.axhline(0, color=DARK, linewidth=1.2)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Residual")
    tidy(ax)


def residual_patterns():
    """Made-up data. Each panel breaks one rule on purpose."""
    rng = np.random.default_rng(3)
    n = 150
    fitted = np.sort(rng.uniform(0, 10, n))
    good = rng.normal(0, 1, n)
    curve = 0.16 * (fitted - 5) ** 2 - 1.33 + rng.normal(0, 0.6, n)
    funnel = rng.normal(0, 1, n) * (0.15 + 0.3 * fitted)
    wave = np.zeros(n)
    for i in range(1, n):
        wave[i] = 0.9 * wave[i - 1] + rng.normal(0, 0.5)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    residual_panel(axes[0, 0], fitted, good, "Good: an even band around 0", "Fitted value")
    residual_panel(axes[0, 1], fitted, curve, "Linearity broken: a curve", "Fitted value")
    residual_panel(axes[1, 0], fitted, funnel, "Equal variance broken: a funnel", "Fitted value")
    residual_panel(axes[1, 1], np.arange(n), wave, "Independence broken: waves over time", "Row number (time order)")
    axes[1, 1].plot(np.arange(n), wave, color=BLUE, linewidth=0.8, alpha=0.5)
    fig.suptitle("What residual plots look like (made-up data)")
    fig.tight_layout()
    fig.savefig(PLOTS / "residual_patterns.png", dpi=110)
    plt.close(fig)


def diabetes_diagnostics():
    data = load_diabetes(as_frame=True, scaled=False).frame
    train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
    res = sm.OLS(train["target"], sm.add_constant(train.drop(columns="target"))).fit()

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    residual_panel(left, res.fittedvalues, res.resid, "Residuals vs fitted values", "Fitted value")

    sample = np.sort(res.resid / res.resid.std())
    theory = stats.norm.ppf((np.arange(1, len(sample) + 1) - 0.5) / len(sample))
    right.scatter(theory, sample, s=16, color=BLUE, alpha=0.75, label="residuals")
    right.plot([-3, 3], [-3, 3], color=DARK, linewidth=1.2, linestyle="--", label="exactly normal")
    right.set_title("Q-Q plot", loc="left", fontsize=11)
    right.set_xlabel("Value expected if normal")
    right.set_ylabel("Residual / its std")
    right.legend(frameon=False)
    tidy(right)
    fig.suptitle("Diabetes, all 10 features, 309 training rows")
    fig.tight_layout()
    fig.savefig(PLOTS / "diabetes_diagnostics.png", dpi=110)
    plt.close(fig)


def engel():
    data = sm.datasets.engel.load_pandas().data
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, d, title in [
        (axes[0], data, "Raw: a funnel"),
        (axes[1], np.log(data), "Log of both: a much weaker funnel"),
    ]:
        res = sm.OLS(d["foodexp"], sm.add_constant(d["income"])).fit()
        residual_panel(ax, res.fittedvalues, res.resid, title, "Fitted value")
    fig.suptitle("Food spending and income, 235 Belgian households (1857)")
    fig.tight_layout()
    fig.savefig(PLOTS / "engel.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    residual_patterns()
    diabetes_diagnostics()
    engel()
    print("Saved 3 pictures in", PLOTS)
