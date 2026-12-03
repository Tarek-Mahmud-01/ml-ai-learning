"""Make the Day 33 picture.

Run from the project folder (it takes about two minutes):
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_17_stacking_voting_blending/day_33_stacking_voting_blending/make_plots.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from ens_tools import benchmark_models, score_model, spam_split

PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#c9621a"
CHOSEN = "extra trees"


def benchmark():
    X, y, _, _, _ = spam_split()
    rows = []
    for name, day, model in benchmark_models():
        if name.startswith("always"):
            continue
        accuracy = score_model(model, X, y)["test_accuracy"]
        rows.append((accuracy.mean(), accuracy.std(), name, day))
    rows.sort()
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, (mean, std, name, day) in enumerate(rows):
        chosen = name == CHOSEN
        ax.errorbar(mean, i, xerr=std, fmt="D" if chosen else "o", color=ORANGE if chosen else BLUE,
                    markersize=8 if chosen else 6, capsize=3, linewidth=1.3)
    ax.set_yticks(range(len(rows)), [f"{name}  (Day {day})" for _, _, name, day in rows])
    ax.set_xlim(0.80, 0.97)
    ax.set_xlabel("5-fold CV accuracy (the bar is one standard deviation between folds)")
    ax.set_title("Spam: all classifiers (orange: the chosen one)", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(PLOTS / "benchmark.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    benchmark()
    print("Saved 1 picture in", PLOTS)
