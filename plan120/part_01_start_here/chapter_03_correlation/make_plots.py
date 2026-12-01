"""Make the Chapter 3 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_01_start_here/chapter_03_correlation/make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.datasets import load_diabetes

HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def anscombe():
    data = pd.read_csv(HERE / "datasets" / "anscombe.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True, sharey=True)
    for ax, (name, g) in zip(axes.ravel(), data.groupby("set")):
        ax.scatter(g.x, g.y, s=55, color=BLUE, edgecolors="white", linewidths=1)
        ax.set_title(f"Set {name}:  r = {g.x.corr(g.y):.3f}", loc="left")
        tidy(ax)
    fig.suptitle("Anscombe's quartet: almost the same r, very different data")
    fig.supxlabel("x")
    fig.supylabel("y")
    fig.tight_layout()
    fig.savefig(PLOTS / "anscombe.png", dpi=115)
    plt.close(fig)


def penguins_groups():
    cols = ["bill_length_mm", "bill_depth_mm"]
    p = pd.read_csv(HERE / "datasets" / "penguins.csv").dropna(subset=cols)
    species = sorted(p.species.unique())
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8), sharex=True, sharey=True)
    panels = [("All together", p)] + [(name, p[p.species == name]) for name in species]
    for ax, (name, g) in zip(axes, panels):
        ax.scatter(g[cols[0]], g[cols[1]], s=18, color=BLUE, alpha=0.7)
        slope, start = np.polyfit(g[cols[0]], g[cols[1]], 1)
        ends = np.array([g[cols[0]].min(), g[cols[0]].max()])
        ax.plot(ends, slope * ends + start, color="#222222", linewidth=2)
        ax.set_title(f"{name}\nr = {g[cols[0]].corr(g[cols[1]]):.3f}", loc="left")
        ax.set_xlabel("Bill length (mm)")
        tidy(ax)
    axes[0].set_ylabel("Bill depth (mm)")
    fig.tight_layout()
    fig.savefig(PLOTS / "penguins_groups.png", dpi=115)
    plt.close(fig)


def diabetes_heatmap():
    data = load_diabetes(as_frame=True).frame
    order = np.random.default_rng(42).permutation(len(data))
    table = data.iloc[order[:309]].corr()
    colours = LinearSegmentedColormap.from_list("red_blue", ["#c43c39", "#f0efec", BLUE])
    fig, ax = plt.subplots(figsize=(8.5, 7))
    image = ax.imshow(table, cmap=colours, vmin=-1, vmax=1)
    names = list(table.columns)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            value = table.iat[i, j]
            ink = "white" if abs(value) > 0.65 else "#222222"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=ink, fontsize=8)
    fig.colorbar(image, ax=ax, label="Pearson r")
    ax.set_title("Diabetes data, 309 training rows", loc="left")
    fig.tight_layout()
    fig.savefig(PLOTS / "diabetes_heatmap.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    anscombe()
    penguins_groups()
    diabetes_heatmap()
    print("Saved 3 pictures in", PLOTS)
