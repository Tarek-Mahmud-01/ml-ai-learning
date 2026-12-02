"""Make the Day 24 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_11_generative_classifiers/day_24_naive_bayes_lda_qda/make_plots.py

Only training and validation rows are used (and made-up simulation data). The test rows stay closed.
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#d9640f"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def boundaries():
    data = load_breast_cancer()
    y = (data.target == 0).astype(int)  # 1 = malignant
    order = np.random.default_rng(42).permutation(len(y))
    train = order[:398]
    names = list(data.feature_names)
    cols = [names.index("worst area"), names.index("worst concave points")]
    Z = StandardScaler().fit_transform(data.data[train][:, cols])
    low, high = Z.min(axis=0) - 0.4, Z.max(axis=0) + 0.4
    gx, gy = np.meshgrid(np.linspace(low[0], high[0], 300), np.linspace(low[1], high[1], 300))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    shades = ListedColormap(["#dbe9fa", "#fbe0cd"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True)
    models = [("Gaussian Naive Bayes", GaussianNB()), ("LDA: one shared shape", LinearDiscriminantAnalysis()),
              ("QDA: one shape per class", QuadraticDiscriminantAnalysis())]
    for ax, (title, model) in zip(axes, models):
        model.fit(Z, y[train])
        area = model.predict(grid).reshape(gx.shape)
        ax.pcolormesh(gx, gy, area, cmap=shades, vmin=0, vmax=1, shading="auto")
        ax.contour(gx, gy, area, levels=[0.5], colors="#222222", linewidths=1.2)
        for label, name, color, marker in [(0, "benign", BLUE, "o"), (1, "malignant", ORANGE, "^")]:
            pick = y[train] == label
            ax.scatter(Z[pick, 0], Z[pick, 1], s=17, color=color, marker=marker,
                       edgecolors="white", linewidths=0.4, label=name)
        wrong = int(np.sum(model.predict(Z) != y[train]))
        ax.set_title(f"{title}: {wrong} training errors", loc="left", fontsize=10)
        ax.set_xlabel("worst area (scaled)")
    axes[0].set_ylabel("worst concave points (scaled)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, markerscale=1.6)
    fig.suptitle("Breast cancer, two features, 398 training rows. Shaded colour = the model's answer", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "boundaries.png", dpi=115)
    plt.close(fig)


def lda_vs_qda():
    warnings.filterwarnings("ignore")
    d, shift = 4, np.array([1.2, 1.2, 0.0, 0.0])

    def draw(rng, n, same):
        other = np.eye(d) if same else np.diag([3.0, 0.3, 3.0, 0.3])
        first = rng.multivariate_normal(np.zeros(d), np.eye(d), n)
        second = rng.multivariate_normal(shift, other, n)
        return np.vstack([first, second]), np.r_[np.zeros(n), np.ones(n)]

    sizes = [8, 20, 100, 1000]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, same, title in [(axes[0], True, "Both classes have the same shape"),
                            (axes[1], False, "The classes have different shapes")]:
        Xbig, ybig = draw(np.random.default_rng(999), 20000, same)
        for model, name, color, style, marker in [(LinearDiscriminantAnalysis, "LDA", BLUE, "-", "o"),
                                                  (QuadraticDiscriminantAnalysis, "QDA", ORANGE, "--", "^")]:
            errors = []
            for n in sizes:
                run = []
                for r in range(100):
                    X, y = draw(np.random.default_rng(1000 + r), n, same)
                    run.append(np.mean(model().fit(X, y).predict(Xbig) != ybig))
                errors.append(100 * np.mean(run))
            ax.plot(sizes, errors, color=color, linestyle=style, marker=marker, linewidth=2, markersize=7, label=name)
        ax.set_xscale("log")
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.set_xlabel("Training rows per class (log scale)")
        ax.set_title(title, loc="left")
        ax.legend(frameon=False)
        tidy(ax)
    axes[0].set_ylabel("Error on 40,000 new rows (%)")
    fig.suptitle("Simulation, average of 100 training sets", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "lda_vs_qda.png", dpi=115)
    plt.close(fig)


def spam_words():
    df = pd.read_csv(HERE / "datasets" / "sms_spam.csv").drop_duplicates().reset_index(drop=True)
    text, y = df["text"].to_numpy(), (df["label"] == "spam").astype(int).to_numpy()
    n = len(y)
    order = np.random.default_rng(42).permutation(n)
    train = order[: int(0.70 * n)]
    vec = TfidfVectorizer().fit(text[train])
    model = MultinomialNB(alpha=0.03).fit(vec.transform(text[train]), y[train])
    words = np.array(vec.get_feature_names_out())
    ratio = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    seen = np.asarray((vec.transform(text[train]) > 0).sum(axis=0)).ravel() >= 10   # in at least 10 training messages
    pick = np.flatnonzero(seen)
    pick = pick[np.argsort(ratio[pick])]
    chosen = np.r_[pick[:10], pick[-10:]]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    colors = [ORANGE if ratio[i] > 0 else BLUE for i in chosen]
    ax.barh(range(len(chosen)), ratio[chosen], color=colors)
    ax.set_yticks(range(len(chosen)), words[chosen])
    ax.axvline(0, color="#444444", linewidth=1)
    ax.set_xlabel("log( weight in spam ÷ weight in ham ):  right = spam word, left = ham word")
    ax.set_title("Words with the strongest evidence (in 10 or more training messages)", loc="left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "spam_words.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    boundaries()
    lda_vs_qda()
    spam_words()
    print("Saved 3 pictures in", PLOTS)
