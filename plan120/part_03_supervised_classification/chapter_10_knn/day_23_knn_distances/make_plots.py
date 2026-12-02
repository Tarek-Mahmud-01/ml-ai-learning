"""Make the Day 23 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_10_knn/day_23_knn_distances/make_plots.py

Only training and validation rows are used. The test rows stay closed.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.spatial.distance import cdist
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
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


def split_data():
    data = load_breast_cancer()
    y = (data.target == 0).astype(int)  # 1 = malignant
    order = np.random.default_rng(42).permutation(len(y))
    return data, y, order[:398], order[398:483]


def k_curve():
    data, y, train, val = split_data()
    scaler = StandardScaler().fit(data.data[train])
    Xtr, Xva = scaler.transform(data.data[train]), scaler.transform(data.data[val])
    ks = np.arange(1, 398)
    train_error, val_error = [], []
    for k in ks:
        model = KNeighborsClassifier(k).fit(Xtr, y[train])
        train_error.append(100 * np.mean(model.predict(Xtr) != y[train]))
        val_error.append(100 * np.mean(model.predict(Xva) != y[val]))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(ks, train_error, color=BLUE, linewidth=2, label="training error")
    ax.plot(ks, val_error, color=ORANGE, linewidth=2, linestyle="--", label="validation error")
    ax.axvline(13, color="#666666", linewidth=1, linestyle=":")
    ax.text(14, 24, "k = 13", color="#333333")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 13, 31, 101, 301], ["1", "3", "13", "31", "101", "301"])
    ax.set_xlabel("k, the number of neighbours (log scale)")
    ax.set_ylabel("Rows predicted wrongly (%)")
    ax.set_title("Breast cancer, scaled columns: error against k", loc="left")
    ax.legend(frameon=False, loc="upper left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "k_curve.png", dpi=115)
    plt.close(fig)


def knn_boundaries():
    data, y, train, _ = split_data()
    names = list(data.feature_names)
    cols = [names.index("mean radius"), names.index("mean texture")]
    Z = StandardScaler().fit_transform(data.data[train][:, cols])
    low, high = Z.min(axis=0) - 0.4, Z.max(axis=0) + 0.4
    gx, gy = np.meshgrid(np.linspace(low[0], high[0], 300), np.linspace(low[1], high[1], 300))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharex=True, sharey=True)
    shades = ListedColormap(["#dbe9fa", "#fbe0cd"])
    for ax, k in zip(axes, [1, 13, 201]):
        model = KNeighborsClassifier(k).fit(Z, y[train])
        area = model.predict(grid).reshape(gx.shape)
        ax.pcolormesh(gx, gy, area, cmap=shades, vmin=0, vmax=1, shading="auto")
        ax.contour(gx, gy, area, levels=[0.5], colors="#222222", linewidths=1)
        for label, name, color, marker in [(0, "benign", BLUE, "o"), (1, "malignant", ORANGE, "^")]:
            pick = y[train] == label
            ax.scatter(Z[pick, 0], Z[pick, 1], s=17, color=color, marker=marker,
                       edgecolors="white", linewidths=0.4, label=name)
        wrong = int(np.sum(model.predict(Z) != y[train]))
        ax.set_title(f"k = {k}: {wrong} training errors", loc="left")
        ax.set_xlabel("mean radius (scaled)")
    axes[0].set_ylabel("mean texture (scaled)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, markerscale=1.6)
    fig.suptitle("Two features, 398 training rows. Shaded colour = the model's answer", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "knn_boundaries.png", dpi=115)
    plt.close(fig)


def dimension():
    rng = np.random.default_rng(0)
    dims = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    ratios = []
    for d in dims:
        D = cdist(rng.random((100, d)), rng.random((1000, d)))
        ratios.append(np.mean(D.min(axis=1) / D.max(axis=1)))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(dims, ratios, color=BLUE, linewidth=2, marker="o", markersize=6)
    for d, r in zip(dims, ratios):
        if d in (10, 100, 1000):
            ax.annotate(f"{r:.2f}", (d, r), textcoords="offset points", xytext=(-6, 9), ha="right")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.set_xlabel("Number of columns d (log scale)")
    ax.set_ylabel("Nearest distance / farthest distance")
    ax.set_title("Random points (simulation): 'near' and 'far' become alike", loc="left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "dimension.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    k_curve()
    knn_boundaries()
    dimension()
    print("Saved 3 pictures in", PLOTS)
