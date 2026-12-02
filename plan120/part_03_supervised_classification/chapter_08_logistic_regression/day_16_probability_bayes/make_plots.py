"""Make the Day 16 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_16_probability_bayes/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
RED = "#c43c39"
DARK = "#333333"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def posterior_vs_prior():
    mail = pd.read_csv(HERE / "datasets" / "spambase.csv")
    train = mail.iloc[np.random.default_rng(42).permutation(len(mail))[:3220]]
    has, spam = train["word_freq_free"] > 0, train["class"] == 1
    if_spam, if_not = has[spam].mean(), has[~spam].mean()
    prior = np.linspace(0.0, 1.0, 400)
    present = if_spam * prior / (if_spam * prior + if_not * (1 - prior))
    absent = (1 - if_spam) * prior / ((1 - if_spam) * prior + (1 - if_not) * (1 - prior))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(prior, present, color=BLUE, linewidth=2.4, label='the email contains "free"')
    ax.plot(prior, absent, color=RED, linewidth=2.2, linestyle="--", label='the email does not contain "free"')
    ax.plot(prior, prior, color="#999999", linewidth=1.2, linestyle=":", label="no clue: posterior = prior")
    ax.axhline(0.5, color=DARK, linewidth=0.9)
    ax.text(0.99, 0.515, "decision limit 0.5", ha="right", va="bottom", fontsize=9, color=DARK)
    for value, text, offset in [(0.10, "10% spam mailbox\nposterior {:.3f}", (0.04, -0.15)),
                                (spam.mean(), "training mailbox\nposterior {:.3f}", (0.06, -0.02))]:
        point = if_spam * value / (if_spam * value + if_not * (1 - value))
        ax.scatter([value], [point], s=70, color=BLUE, edgecolors="black", zorder=3)
        ax.annotate(text.format(point), (value, point), xytext=(value + offset[0], point + offset[1]),
                    fontsize=9, arrowprops={"arrowstyle": "-", "color": "#777777"})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Prior P(spam)")
    ax.set_ylabel("Posterior P(spam | clue)")
    ax.set_title("The same clue gives a different answer with a different prior", loc="left")
    ax.legend(frameon=False, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "posterior_vs_prior.png", dpi=115)
    plt.close(fig)


def six_distributions():
    rng = np.random.default_rng(42)
    size = 100_000
    discrete = [
        ("Bernoulli(p = 0.3)", rng.binomial(1, 0.3, size), np.arange(0, 2),
         stats.bernoulli(0.3).pmf),
        ("Binomial(n = 10, p = 0.3)", rng.binomial(10, 0.3, size), np.arange(0, 11),
         stats.binom(10, 0.3).pmf),
        ("Poisson(λ = 3)", rng.poisson(3, size), np.arange(0, 12), stats.poisson(3).pmf),
    ]
    continuous = [
        ("Uniform(a = 0, b = 2)", rng.uniform(0, 2, size), (-0.4, 2.6), stats.uniform(0, 2).pdf),
        ("Exponential(λ = 1)", rng.exponential(1.0, size), (0, 6), stats.expon(scale=1).pdf),
        ("Normal(μ = 0, σ = 1)", rng.normal(0, 1, size), (-4, 4), stats.norm(0, 1).pdf),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7))
    for ax, (title, sample, values, pmf) in zip(axes[0], discrete):
        shares = np.array([(sample == v).mean() for v in values])
        ax.bar(values, shares, width=0.65, color="#cfcfcf", label="100,000 samples")
        ax.plot(values, pmf(values), "o", color=BLUE, markersize=7, label="formula")
        ax.set_title(title, loc="left")
        ax.set_xlabel("value k")
        ax.set_xticks(values if len(values) <= 6 else values[::2])
        tidy(ax)
    for ax, (title, sample, (low, high), pdf) in zip(axes[1], continuous):
        ax.hist(sample, bins=60, range=(low, high), density=True, color="#cfcfcf", label="100,000 samples")
        grid = np.linspace(low, high, 600)
        ax.plot(grid, pdf(grid), color=BLUE, linewidth=2.2, label="formula")
        ax.set_title(title, loc="left")
        ax.set_xlabel("value x")
        tidy(ax)
    axes[0, 0].set_ylabel("probability P(X = k)")
    axes[1, 0].set_ylabel("density (area = probability)")
    axes[0, 0].set_ylim(0, 0.85)
    axes[1, 0].set_ylim(0, 0.72)
    axes[0, 0].legend(frameon=False, loc="upper right")
    axes[1, 0].legend(frameon=False, loc="upper right")
    fig.suptitle("Six distributions: the formula and simulated samples")
    fig.tight_layout()
    fig.savefig(PLOTS / "six_distributions.png", dpi=105)
    plt.close(fig)


def lln_error():
    rng = np.random.default_rng(42)
    coin = rng.integers(0, 2, 1_000_000)
    sizes = np.unique(np.logspace(1, 6, 60).astype(int))
    one_run = np.array([abs(coin[:n].mean() - 0.5) for n in sizes])
    many = np.array([np.abs(rng.binomial(n, 0.5, 2000) / n - 0.5).mean() for n in sizes])
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(sizes, np.where(one_run == 0, np.nan, one_run), color=RED, marker="x", linestyle="-",
            linewidth=0.8, markersize=5, label="one run of coin flips")
    ax.plot(sizes, many, "o", color=BLUE, markersize=5, label="mean error of 2,000 runs")
    ax.plot(sizes, np.sqrt(2 / np.pi) * 0.5 / np.sqrt(sizes), color=DARK, linestyle="--",
            linewidth=1.3, label="theory: about 0.399 / √n")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of flips n (log scale)")
    ax.set_ylabel("error |share of heads − 0.5| (log scale)")
    ax.set_title("Law of Large Numbers: the typical error shrinks as n grows", loc="left")
    ax.legend(frameon=False, loc="lower left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "lln_error.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    posterior_vs_prior()
    six_distributions()
    lln_error()
    print("Saved 3 pictures in", PLOTS)
