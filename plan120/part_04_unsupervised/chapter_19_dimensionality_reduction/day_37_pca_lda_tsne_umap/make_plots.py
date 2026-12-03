"""Make the Day 37 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_04_unsupervised/chapter_19_dimensionality_reduction/day_37_pca_lda_tsne_umap/make_plots.py

It takes about half a minute (t-SNE and UMAP). The t-SNE and UMAP pictures can look a little
different on another computer or library version.
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import umap
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

from reduce_tools import digits_split, pca_fit, pca_inverse, pca_transform

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#d9822b"
GRID = {"color": "#dddddd", "linewidth": 0.6}
MARKERS = ["o", "s", "^", "v", "D", "P", "X", "<", ">", "*"]
COLOURS = plt.get_cmap("tab10").colors


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def scree(values):
    share = values / values.sum()
    cumulative = np.cumsum(share)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    left.bar(np.arange(1, 31), share[:30], color=BLUE)
    left.set_title("Variance of each axis (scree plot)", loc="left")
    left.set_xlabel("Axis number (PC1, PC2, ...)")
    left.set_ylabel("Share of the total variance")
    right.plot(np.arange(1, 65), cumulative, color=BLUE, marker="o", markersize=3)
    for target, style in [(0.90, ":"), (0.95, "--")]:
        k = int(np.searchsorted(cumulative, target)) + 1
        right.axhline(target, color="#555555", linestyle=style, linewidth=1)
        right.plot([k], [cumulative[k - 1]], marker="s", color="#222222")
        right.annotate(f"{target:.0%} of the variance: k = {k}", (k, cumulative[k - 1]), xytext=(30, 0.2 + 0.3 * (target - 0.9) / 0.05),
                       arrowprops={"arrowstyle": "->", "color": "#555555"})
    right.set_title("Variance kept by the first k axes", loc="left")
    right.set_xlabel("Number of axes k")
    right.set_ylabel("Share of the total variance")
    right.set_ylim(0, 1.03)
    for ax in (left, right):
        tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "scree.png", dpi=115)
    plt.close(fig)


def reconstruct(X_val, y_val, mean, vectors):
    ks = [2, 5, 15, 40]
    rows = [3, 17, 40, 61, 88, 120]
    fig, axes = plt.subplots(len(rows), 1 + len(ks), figsize=(7.5, 8.6))
    for r, row in enumerate(rows):
        pictures = [("original", X_val[row])]
        for k in ks:
            back = pca_inverse(pca_transform(X_val[row:row + 1], mean, vectors, k), mean, vectors)[0]
            pictures.append((f"k = {k}", back))
        for c, (title, pixels) in enumerate(pictures):
            ax = axes[r, c]
            ax.imshow(pixels.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"digit {y_val[row]}")
    fig.suptitle("Validation digits rebuilt from the first k axes (PCA fitted on the training rows)")
    fig.tight_layout()
    fig.savefig(PLOTS / "reconstruct.png", dpi=115)
    plt.close(fig)


def islands(ax, E, y, title, xlabel, ylabel):
    for digit in range(10):
        part = E[y == digit]
        ax.scatter(part[:, 0], part[:, 1], s=16, color=COLOURS[digit], marker=MARKERS[digit], alpha=0.8,
                   edgecolors="none", label=str(digit))
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    tidy(ax)


def two_pictures(X, y, left_set, right_set, name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (E, title, xlabel, ylabel) in zip(axes, [left_set, right_set]):
        islands(ax, E, y, title, xlabel, ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="digit", loc="center right", frameon=False, markerscale=1.6)
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    fig.savefig(PLOTS / name, dpi=115)
    plt.close(fig)


def k_curve(X, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    ks = list(range(1, 10))
    pca = [cross_val_score(make_pipeline(PCA(k), KNeighborsClassifier(5)), X, y, cv=cv).mean() for k in ks]
    lda = [cross_val_score(make_pipeline(LinearDiscriminantAnalysis(n_components=k), KNeighborsClassifier(5)), X, y, cv=cv).mean() for k in ks]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(ks, pca, color=BLUE, marker="o", linestyle="-", label="PCA + KNN")
    ax.plot(ks, lda, color=ORANGE, marker="s", linestyle="--", label="LDA + KNN")
    ax.set_title("Accuracy on the first k axes (5-fold CV, training rows)", loc="left")
    ax.set_xlabel("Number of axes k")
    ax.set_ylabel("CV accuracy")
    ax.set_xticks(ks)
    ax.legend(frameon=False)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "k_curve.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    X, y, X_val, y_val = digits_split()
    mean, vectors, values = pca_fit(X)
    scree(values)
    reconstruct(X_val, y_val, mean, vectors)
    pca2 = PCA(2).fit_transform(X)
    lda2 = LinearDiscriminantAnalysis(n_components=2).fit(X, y).transform(X)
    two_pictures(X, y, (pca2, "PCA: first two axes (no labels used)", "PC1", "PC2"),
                 (lda2, "LDA: first two axes (labels used)", "LD1", "LD2"), "pca_vs_lda.png")
    tsne2 = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X)
    umap2 = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1, compatibility_layout=True).fit_transform(X)
    two_pictures(X, y, (tsne2, "t-SNE (perplexity 30)", "t-SNE axis 1", "t-SNE axis 2"),
                 (umap2, "UMAP (15 neighbours)", "UMAP axis 1", "UMAP axis 2"), "tsne_umap.png")
    k_curve(X, y)
    print("Saved 5 pictures in", PLOTS)
