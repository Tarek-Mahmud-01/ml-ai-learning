"""Make the Day 34 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_04_unsupervised/chapter_18_clustering/day_34_kmeans/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from cluster_tools import PENGUIN_COLS, WHOLESALE_COLS, lloyd, penguins_split, wholesale_split

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
COLOURS = [BLUE, "#e08a1e", "#3a9d5d", "#8a4fbf", "#c43c39"]
MARKERS = ["o", "s", "^", "D", "v"]
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def draw(ax, X, labels, centres=None, size=26):
    for c in np.unique(labels):
        part = X[labels == c]
        ax.scatter(part[:, 0], part[:, 1], s=size, color=COLOURS[c % 5], marker=MARKERS[c % 5], alpha=0.75,
                   edgecolors="white", linewidths=0.5)
    if centres is not None:
        ax.scatter(centres[:, 0], centres[:, 1], s=150, marker="X", color="#111111", edgecolors="white", linewidths=1.2, zorder=5)
    tidy(ax)


def lloyd_steps():
    X = np.array([[1, 1], [2, 1], [1, 3], [6, 5], [7, 7], [8, 6]], dtype=float)
    centres = X[[0, 1]].copy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for step, ax in enumerate(axes, start=1):
        d2 = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        j = d2[np.arange(len(X)), labels].sum()
        draw(ax, X, labels, centres, size=90)
        ax.set_title(f"Pass {step}: step 1 uses the black X as centres\nJ = {j:.3f}", loc="left", fontsize=10)
        ax.set_xlabel("x1")
        centres = np.array([X[labels == c].mean(axis=0) for c in range(2)])
    axes[0].set_ylabel("x2")
    fig.tight_layout()
    fig.savefig(PLOTS / "lloyd_steps.png", dpi=115)
    plt.close(fig)


def bad_start():
    X, y = make_blobs(400, centers=[[0, 0], [6, 0], [0, 6], [6, 6]], cluster_std=0.8, random_state=0)
    first = {c: np.flatnonzero(y == c) for c in range(4)}
    starts = [("One start row in each blob", X[[first[0][0], first[1][0], first[2][0], first[3][0]]]),
              ("Three start rows in blob 1, one in blob 0", X[[first[0][0], first[1][0], first[1][1], first[1][2]]])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, (name, start) in zip(axes, starts):
        labels, centres, history = lloyd(X, start)
        draw(ax, X, labels, centres)
        ax.set_title(f"{name}\nfinal J = {history[-1]:.0f}", loc="left", fontsize=10)
        ax.set_xlabel("x1")
    axes[0].set_ylabel("x2")
    fig.tight_layout()
    fig.savefig(PLOTS / "bad_start.png", dpi=115)
    plt.close(fig)


def scaling_penguins():
    train, _ = penguins_split()
    X = train[PENGUIN_COLS].values
    species = train.species.map({"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}).values
    raw = KMeans(3, n_init=10, random_state=0).fit(X).labels_
    scaled = KMeans(3, n_init=10, random_state=0).fit(StandardScaler().fit_transform(X)).labels_
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    titles = ["Hidden species (not used for fitting)", "K-Means on raw columns", "K-Means on scaled columns"]
    for ax, labels, title in zip(axes, [species, raw, scaled], titles):
        draw(ax, X[:, [0, 3]], labels)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("Bill length (mm)")
    axes[0].set_ylabel("Body mass (g)")
    fig.tight_layout()
    fig.savefig(PLOTS / "scaling_penguins.png", dpi=115)
    plt.close(fig)


def customers_log_scaled():
    train, val = wholesale_split()
    scaler = StandardScaler().fit(np.log1p(train[WHOLESALE_COLS].values))
    return train, val, scaler.transform(np.log1p(train[WHOLESALE_COLS].values)), scaler.transform(np.log1p(val[WHOLESALE_COLS].values))


def choose_k():
    train, val, X, V = customers_log_scaled()
    ks = list(range(2, 9))
    inertia, sil_train, sil_val = [], [], []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        inertia.append(km.inertia_)
        sil_train.append(silhouette_score(X, km.labels_))
        sil_val.append(silhouette_score(V, km.predict(V)))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    axes[0].plot(ks, inertia, marker="o", color=BLUE)
    axes[0].set_title("Inertia (J) falls as k grows", loc="left", fontsize=10)
    axes[0].set_ylabel("Inertia on the training rows")
    axes[1].plot(ks, sil_train, marker="o", color=BLUE, label="training rows")
    axes[1].plot(ks, sil_val, marker="s", color="#e08a1e", linestyle="--", label="validation rows")
    axes[1].set_title("Silhouette is highest at k = 2", loc="left", fontsize=10)
    axes[1].set_ylabel("Mean silhouette")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel("Number of clusters k")
        tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "choose_k.png", dpi=115)
    plt.close(fig)


def segments():
    train, val, X, V = customers_log_scaled()
    km = KMeans(2, n_init=10, random_state=0).fit(X)
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    for seg in range(2):
        for channel, marker, name in [(1, "o", "Horeca"), (2, "^", "Retail")]:
            pick = (km.labels_ == seg) & (train.Channel.values == channel)
            ax.scatter(train.Grocery[pick], train.Fresh[pick], s=30, color=COLOURS[seg], marker=marker, alpha=0.75,
                       edgecolors="white", linewidths=0.5, label=f"segment {seg}, {name}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Grocery spending (log scale)")
    ax.set_ylabel("Fresh spending (log scale)")
    ax.set_title("Two customer segments (colour); the hidden Channel is the marker", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "segments.png", dpi=115)
    plt.close(fig)


def kmeans_fails():
    rng = np.random.default_rng(1)
    tall = rng.normal(0, 1, (300, 2)) @ np.diag([2.5, 0.3])
    sets = [("Two moons", make_moons(300, noise=0.07, random_state=0)[0]),
            ("Two flat clouds", np.vstack([tall, tall + [0, 2.2]])),
            ("Two round blobs", make_blobs(300, centers=[[0, 0], [5, 0]], cluster_std=1.0, random_state=0)[0])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (name, X) in zip(axes, sets):
        km = KMeans(2, n_init=10, random_state=0).fit(X)
        draw(ax, X, km.labels_, km.cluster_centers_)
        mid = km.cluster_centers_.mean(axis=0)
        direction = km.cluster_centers_[1] - km.cluster_centers_[0]
        normal = np.array([-direction[1], direction[0]])
        normal = normal / np.linalg.norm(normal)
        span = 4 * (X.max() - X.min())
        line = np.array([mid - normal * span, mid + normal * span])
        ax.plot(line[:, 0], line[:, 1], color="#111111", linestyle="--", linewidth=1.2)
        ax.set_xlim(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5)
        ax.set_ylim(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xlabel("x1")
    axes[0].set_ylabel("x2")
    fig.suptitle("K-Means with k = 2: colour = cluster, black X = centre, dashed line = where the two centres tie",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "kmeans_fails.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    lloyd_steps()
    bad_start()
    scaling_penguins()
    choose_k()
    segments()
    kmeans_fails()
    print("Saved 6 pictures in", PLOTS)
