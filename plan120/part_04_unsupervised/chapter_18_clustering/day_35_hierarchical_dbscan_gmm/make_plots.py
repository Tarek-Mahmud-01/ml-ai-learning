"""Make the Day 35 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_04_unsupervised/chapter_18_clustering/day_35_hierarchical_dbscan_gmm/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.patches import Ellipse
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.datasets import make_circles
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from shape_tools import PENGUIN_COLS, k_distances, knee_eps, penguins_split, plateau_eps, shapes

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
COLOURS = [BLUE, "#e08a1e", "#3a9d5d", "#8a4fbf", "#c43c39", "#7a7a7a"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def draw(ax, X, labels, size=16):
    """Scatter with one colour and one marker for each cluster. Noise (-1) is a black cross."""
    for c in np.unique(labels):
        part = X[labels == c]
        if c == -1:
            ax.scatter(part[:, 0], part[:, 1], s=size + 10, color="#111111", marker="x", linewidths=1.2)
        else:
            ax.scatter(part[:, 0], part[:, 1], s=size, color=COLOURS[c % 5], marker=MARKERS[c % 5], alpha=0.75,
                       edgecolors="white", linewidths=0.4)
    tidy(ax)


def shapes_picture():
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, (name, (X, truth)) in zip(axes, shapes().items()):
        draw(ax, X, truth)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xlabel("x1")
    axes[0].set_ylabel("x2")
    fig.suptitle("The four simulated data sets, coloured by the true groups (hidden while fitting)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "shapes.png", dpi=115)
    plt.close(fig)


def dendrograms():
    toy = np.array([[1.0], [2.0], [4.0], [9.0], [13.0]])
    train, _ = penguins_split()
    rows = train.sample(36, random_state=1).reset_index(drop=True)
    X = StandardScaler().fit(train[PENGUIN_COLS].values).transform(rows[PENGUIN_COLS].values)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 2.4]})
    dendrogram(linkage(toy, "complete"), labels=["1", "2", "4", "9", "13"], ax=axes[0], color_threshold=0, above_threshold_color=BLUE)
    axes[0].set_title("Five points on a line, complete linkage", loc="left", fontsize=10)
    axes[0].set_xlabel("Point")
    axes[0].set_ylabel("Height = distance at the merge")
    z = linkage(X, "ward")
    cut = (z[-3, 2] + z[-2, 2]) / 2
    dendrogram(z, labels=[s[0] for s in rows.species], ax=axes[1], color_threshold=cut, above_threshold_color="#777777")
    axes[1].axhline(cut, color="#111111", linestyle="--", linewidth=1)
    axes[1].text(0.2, cut * 1.03, "cut here: 3 clusters", fontsize=9)
    axes[1].set_title("36 training penguins, Ward linkage (letter = hidden species A, C, G)", loc="left", fontsize=10)
    axes[1].set_xlabel("Penguin")
    axes[1].set_ylabel("Height (Ward distance)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOTS / "dendrograms.png", dpi=115)
    plt.close(fig)


def k_distance_picture():
    X, truth = make_circles(300, noise=0.05, factor=0.4, random_state=0)
    d = k_distances(X, 5)
    grid = np.round(np.arange(0.05, 0.46, 0.01), 2)
    counts = [len(set(DBSCAN(eps=e, min_samples=5).fit_predict(X)) - {-1}) for e in grid]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    axes[0].plot(np.arange(len(d)), d, color=BLUE)
    axes[0].axhline(knee_eps(X, 5), color="#e08a1e", linestyle="--")
    axes[0].text(5, knee_eps(X, 5) + 0.004, "knee rule: eps = %.2f" % knee_eps(X, 5), fontsize=9, color="#a35f00")
    axes[0].set_title("Sorted 5-distances of the two rings", loc="left", fontsize=10)
    axes[0].set_xlabel("Rows, sorted")
    axes[0].set_ylabel("Distance to the 4th nearest other row")
    axes[1].plot(grid, counts, color=BLUE, marker="o", markersize=3)
    axes[1].axvspan(0.17, 0.36, color="#e08a1e", alpha=0.18)
    axes[1].text(0.18, max(counts) * 0.55, "plateau: 2 clusters\nfor eps 0.17 to 0.36", fontsize=9)
    axes[1].axvline(knee_eps(X, 5), color="#e08a1e", linestyle="--")
    axes[1].axvline(plateau_eps(X, 5), color="#111111", linestyle="-.")
    axes[1].text(plateau_eps(X, 5) + 0.005, 2.6, "chosen: %.3f" % plateau_eps(X, 5), fontsize=9)
    axes[1].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[1].set_title("Number of clusters for each eps", loc="left", fontsize=10)
    axes[1].set_xlabel("eps")
    axes[1].set_ylabel("Clusters found (noise not counted)")
    for ax in axes:
        tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "k_distance.png", dpi=115)
    plt.close(fig)


def compare_grid():
    names = ["K-Means", "Ward", "single linkage", "DBSCAN (plateau eps)", "GMM (full)"]
    fig, axes = plt.subplots(4, 5, figsize=(13, 10), sharex="row", sharey="row")
    for row, (shape, (X, truth)) in enumerate(shapes().items()):
        k, eps = len(set(truth)), plateau_eps(X, 5)
        found = [KMeans(k, n_init=10, random_state=0).fit_predict(X),
                 AgglomerativeClustering(k, linkage="ward").fit_predict(X),
                 AgglomerativeClustering(k, linkage="single").fit_predict(X),
                 DBSCAN(eps=eps, min_samples=5).fit_predict(X),
                 GaussianMixture(k, covariance_type="full", n_init=5, random_state=0).fit(X).predict(X)]
        for col, labels in enumerate(found):
            ax = axes[row, col]
            draw(ax, X, labels, size=10)
            if row == 0:
                ax.set_title(names[col], fontsize=10)
            if col == 0:
                ax.set_ylabel(shape)
    fig.suptitle("Five methods on four shapes (colour = cluster found, black cross = noise)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "compare_grid.png", dpi=100)
    plt.close(fig)


def ellipse(ax, mean, cov, colour):
    values, vectors = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
    ax.add_patch(Ellipse(mean, 4 * np.sqrt(values[1]), 4 * np.sqrt(values[0]), angle=angle, fill=False, edgecolor=colour, linewidth=2))


def gmm_ellipses():
    X, truth = shapes()["tilted blobs"]
    km = KMeans(3, n_init=10, random_state=0).fit(X)
    gm = GaussianMixture(3, covariance_type="full", n_init=5, random_state=0).fit(X)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    draw(axes[0], X, km.labels_, size=22)
    axes[0].scatter(*km.cluster_centers_.T, s=150, marker="X", color="#111111", edgecolors="white", zorder=5)
    axes[0].set_title("K-Means: round cells", loc="left", fontsize=10)
    labels = gm.predict(X)
    draw(axes[1], X, labels, size=22)
    for c in range(3):
        ellipse(axes[1], gm.means_[c], gm.covariances_[c], COLOURS[c])
    axes[1].set_title("Gaussian mixture: one tilted ellipse for each component", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xlabel("x1")
    axes[0].set_ylabel("x2")
    fig.tight_layout()
    fig.savefig(PLOTS / "gmm_ellipses.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    shapes_picture()
    dendrograms()
    k_distance_picture()
    compare_grid()
    gmm_ellipses()
    print("Saved 5 pictures in", PLOTS)
