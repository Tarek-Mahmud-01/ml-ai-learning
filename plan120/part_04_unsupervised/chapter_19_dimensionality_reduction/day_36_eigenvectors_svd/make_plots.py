"""Make the Day 36 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_04_unsupervised/chapter_19_dimensionality_reduction/day_36_eigenvectors_svd/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from svd_tools import flower_grey, penguin_train, rank_k, standardise

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#e08a1e"
GRID = {"color": "#dddddd", "linewidth": 0.6}
CIRCLE = np.array([np.cos(np.linspace(0, 2 * np.pi, 200)), np.sin(np.linspace(0, 2 * np.pi, 200))])


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def arrow(ax, start, end, colour, label=None, width=2.2):
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": colour, "linewidth": width})
    if label:
        ax.text(end[0], end[1], " " + label, color=colour, fontsize=9, va="bottom")


def eigen_geometry():
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ax = axes[0]
    ax.plot(*CIRCLE, color="#999999", linestyle="--", linewidth=1.2, label="unit circle")
    ax.plot(*(A @ CIRCLE), color=BLUE, linewidth=2, label="the same circle after A")
    for value, v, colour in [(3, np.array([1, 1]) / np.sqrt(2), BLUE), (1, np.array([1, -1]) / np.sqrt(2), ORANGE)]:
        arrow(ax, (0, 0), tuple(value * v), colour, f"eigenvalue {value}")
        ax.plot(*np.column_stack([v, v]), color=colour, marker="o", markersize=5, linestyle="none")
    probe = np.array([1.0, 0.0])
    arrow(ax, (0, 0), tuple(probe), "#555555", "x")
    arrow(ax, (0, 0), tuple(A @ probe), "#c43c39", "A x: turned")
    ax.set_title("A = [[2, 1], [1, 2]] stretches the plane", loc="left", fontsize=10)
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-3.6, 3.6)
    ax.set_aspect("equal")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_xlabel("first number")
    ax.set_ylabel("second number")
    tidy(ax)
    Z = standardise(penguin_train()[["flipper_length_mm", "body_mass_g"]].values)
    C = Z.T @ Z / (len(Z) - 1)
    values, vectors = np.linalg.eigh(C)
    ax = axes[1]
    ax.scatter(Z[:, 0], Z[:, 1], s=18, color=BLUE, alpha=0.55, edgecolors="white", linewidths=0.4)
    for i, colour in [(1, "#111111"), (0, ORANGE)]:
        v = vectors[:, i] * np.sign(vectors[0, i])
        arrow(ax, (0, 0), tuple(2 * np.sqrt(values[i]) * v), colour, f"eigenvalue {values[i]:.2f}")
    ax.set_title("239 training penguins and the eigenvectors of C", loc="left", fontsize=10)
    ax.set_xlabel("Flipper length (standardised)")
    ax.set_ylabel("Body mass (standardised)")
    ax.set_xlim(-3, 3.6)
    ax.set_ylim(-3, 3.6)
    ax.set_aspect("equal")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "eigen_geometry.png", dpi=115)
    plt.close(fig)


def svd_steps():
    A = np.array([[3.0, 0.0], [4.0, 5.0]])
    U, s, Vt = np.linalg.svd(A)
    flip = np.sign(Vt[:, 0])                                            # the same signs as the lesson: the first number of each row of V^T is positive
    U, Vt = U * flip, Vt * flip[:, None]
    stages = [("the unit circle", np.eye(2)), ("after V^T: a turn", Vt), ("after S: a stretch", np.diag(s) @ Vt), ("after U: a turn = A", A)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
    marks = np.array([Vt[0], Vt[1]]).T                                  # the two right singular vectors
    for ax, (title, M) in zip(axes, stages):
        ax.plot(*(M @ CIRCLE), color=BLUE, linewidth=2)
        for column, colour in zip(range(2), ["#111111", ORANGE]):
            point = M @ marks[:, column]
            ax.plot(*point, marker="o", color=colour, markersize=8, linestyle="none")
            arrow(ax, (0, 0), tuple(point), colour, width=1.4)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlim(-7.5, 7.5)
        ax.set_ylim(-7.5, 7.5)
        ax.set_aspect("equal")
        tidy(ax)
    fig.suptitle("SVD of A = [[3, 0], [4, 5]]: rotate, stretch by 6.71 and 2.24, rotate. The dots follow the two right singular vectors (black: the first, orange: the second).",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "svd_steps.png", dpi=115)
    plt.close(fig)


def flower_ranks():
    A = flower_grey()
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    ks = [1, 5, 20, 30]
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2))
    axes[0].imshow(A, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("original (grey)", fontsize=10)
    for ax, k in zip(axes[1:], ks):
        Ak = np.clip(rank_k(U, s, Vt, k), 0, 255)
        error = np.linalg.norm(A - rank_k(U, s, Vt, k)) / np.linalg.norm(A)
        stored = k * (sum(A.shape) + 1) / A.size
        ax.imshow(Ak, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"k = {k}: error {error:.0%}, stores {stored:.1%}", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.text(0.01, 0.01, "Photo: flower.jpg from scikit-learn (Flickr: danielbuechele / vultilion), CC BY 2.0. Grey and rank-k versions made by us.", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(PLOTS / "flower_ranks.png", dpi=110)
    plt.close(fig)


def error_vs_k():
    A = flower_grey()
    s = np.linalg.svd(A, compute_uv=False)
    energy = np.cumsum(s ** 2) / (s ** 2).sum()
    ks = np.arange(1, len(s) + 1)
    error = np.sqrt(np.clip(1 - energy, 0, None))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    axes[0].plot(ks, error, color=BLUE)
    axes[0].set_xscale("log")
    for k in [1, 5, 20, 30]:
        axes[0].plot(k, error[k - 1], marker="o", color=BLUE)
        axes[0].annotate(f"k = {k}", (k, error[k - 1]), textcoords="offset points", xytext=(6, 4), fontsize=9)
    axes[0].set_title("Relative error of the rank-k picture", loc="left", fontsize=10)
    axes[0].set_ylabel("||A - A_k|| / ||A||")
    axes[1].plot(ks, energy, color=BLUE)
    axes[1].set_xscale("log")
    for share, k in [(0.95, 5), (0.99, 30)]:
        axes[1].axhline(share, color="#999999", linestyle="--", linewidth=1)
        axes[1].plot(k, energy[k - 1], marker="o", color=BLUE)
        axes[1].annotate(f"{share:.0%} at k = {k}", (k, energy[k - 1]), textcoords="offset points", xytext=(8, -14), fontsize=9)
    axes[1].set_title("Energy kept by the first k terms", loc="left", fontsize=10)
    axes[1].set_ylabel("share of the sum of squares")
    for ax in axes:
        ax.set_xlabel("k (number of terms, log scale)")
        tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "error_vs_k.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    eigen_geometry()
    svd_steps()
    flower_ranks()
    error_vs_k()
    print("Saved 4 pictures in", PLOTS)
