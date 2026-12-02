"""Make the Day 25 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_12_svm/day_25_svm_svr/make_plots.py

Only made-up simulation data and training rows are used. The test rows stay closed.
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#d9640f"
GRID = {"color": "#dddddd", "linewidth": 0.6}
SHADES = ListedColormap(["#dbe9fa", "#fbe0cd"])


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def moons():
    X, y = make_moons(n_samples=600, noise=0.25, random_state=0)
    order = np.random.default_rng(42).permutation(len(y))
    train, val = order[:420], order[420:510]
    scaler = StandardScaler().fit(X[train])
    return scaler.transform(X[train]), y[train], scaler.transform(X[val]), y[val]


def draw_areas(ax, model, A, ya):
    low, high = A.min(axis=0) - 0.4, A.max(axis=0) + 0.4
    gx, gy = np.meshgrid(np.linspace(low[0], high[0], 250), np.linspace(low[1], high[1], 250))
    area = model.predict(np.column_stack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.pcolormesh(gx, gy, area, cmap=SHADES, vmin=0, vmax=1, shading="auto")
    ax.contour(gx, gy, area, levels=[0.5], colors="#222222", linewidths=1.1)
    for label, color, marker in [(0, BLUE, "o"), (1, ORANGE, "^")]:
        ax.scatter(A[ya == label, 0], A[ya == label, 1], s=14, color=color, marker=marker, edgecolors="white", linewidths=0.4,
                   label=f"class {label}")


def margin():
    X = np.array([[1, 1], [1, 3], [0, 2], [3, 2], [4, 3], [5, 1]], float)
    y = np.array([-1, -1, -1, 1, 1, 1])
    svm = SVC(kernel="linear", C=1e6).fit(X, y)
    w, b = svm.coef_[0], svm.intercept_[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ys = np.linspace(0.8, 3.4, 10)
    for level, style, name in [(0, "-", "boundary  w·x + b = 0"), (1, "--", "margin  w·x + b = ±1"), (-1, "--", None)]:
        ax.plot((level - b - w[1] * ys) / w[0], ys, color="#222222", linestyle=style, linewidth=1.4, label=name)
    ax.scatter(X[y == -1, 0], X[y == -1, 1], s=70, color=BLUE, marker="o", edgecolors="white", label="class −1")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=70, color=ORANGE, marker="^", edgecolors="white", label="class +1")
    ax.scatter(svm.support_vectors_[:, 0], svm.support_vectors_[:, 1], s=260, facecolors="none", edgecolors="#222222",
               linewidths=1.5, label="support vectors")
    ax.annotate("", xy=(3, 0.55), xytext=(1, 0.55), arrowprops={"arrowstyle": "<->", "color": "#222222"})
    ax.text(2, 0.38, "margin = 2 ÷ ‖w‖ = 2", ha="center")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_xlim(-0.5, 5.7)
    ax.set_ylim(0.2, 3.5)
    ax.set_title("A linear SVM: the widest street between the classes", loc="left")
    ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.17))
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "margin.png", dpi=115)
    plt.close(fig)


def kernels():
    A, ya, B, yb = moons()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True)
    for ax, (name, model) in zip(axes, [("linear", SVC(kernel="linear")), ("polynomial, degree 3", SVC(kernel="poly", degree=3)),
                                       ("RBF", SVC(kernel="rbf"))]):
        model.fit(A, ya)
        draw_areas(ax, model, A, ya)
        ax.set_title(f"{name}: {np.sum(model.predict(A) != ya)} training errors, {np.sum(model.predict(B) != yb)} validation", loc="left", fontsize=10)
        ax.set_xlabel("x1 (scaled)")
    axes[0].set_ylabel("x2 (scaled)")
    fig.suptitle("Two moons (simulation), 420 training points. Shaded colour = the model's answer", x=0.01, ha="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, markerscale=1.6)
    fig.tight_layout()
    fig.savefig(PLOTS / "kernels.png", dpi=115)
    plt.close(fig)


def c_gamma():
    A, ya, B, yb = moons()
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 10.5), sharex=True, sharey=True)
    for i, C in enumerate([0.1, 10, 1000]):
        for j, gamma in enumerate([0.03, 0.3, 30]):
            ax, model = axes[i, j], SVC(C=C, gamma=gamma).fit(A, ya)
            draw_areas(ax, model, A, ya)
            ax.set_title(f"C = {C:g}, γ = {gamma:g}\n{np.sum(model.predict(A) != ya)} train / {np.sum(model.predict(B) != yb)} validation errors, "
                         f"{model.n_support_.sum()} support vectors", loc="left", fontsize=9)
    fig.supxlabel("x1 (scaled)")
    fig.supylabel("x2 (scaled)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.legend(handles, labels, loc="lower right", ncol=2, frameon=False, markerscale=1.6)
    fig.savefig(PLOTS / "c_gamma.png", dpi=105)
    plt.close(fig)


def svr():
    rng = np.random.default_rng(0)
    xs = np.sort(rng.uniform(0, 6, 120))
    ys = np.sin(xs) + rng.normal(0, 0.15, 120)
    train = np.sort(np.random.default_rng(42).permutation(120)[:84])      # the Day 1 split: 84 training rows
    grid = np.linspace(0, 6, 300)[:, None]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, eps in zip(axes, [0.1, 0.6]):
        model = SVR(C=10, gamma=1, epsilon=eps).fit(xs[train, None], ys[train])
        line = model.predict(grid)
        ax.fill_between(grid[:, 0], line - eps, line + eps, color="#dbe9fa", label="the tube (width 2ε)")
        ax.plot(grid[:, 0], line, color="#222222", linewidth=1.6, label="SVR prediction")
        ax.scatter(xs[train], ys[train], s=18, color=BLUE, label="training points")
        ax.scatter(xs[train][model.support_], ys[train][model.support_], s=90, facecolors="none", edgecolors=ORANGE,
                   linewidths=1.3, label="support vectors")
        ax.set_title(f"ε = {eps}: {len(model.support_)} support vectors out of {len(train)}", loc="left")
        ax.set_xlabel("x")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        tidy(ax)
    axes[0].set_ylabel("y")
    fig.suptitle("Support vector regression on a noisy sine curve (simulation)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "svr.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    margin()
    kernels()
    c_gamma()
    svr()
    print("Saved 4 pictures in", PLOTS)
