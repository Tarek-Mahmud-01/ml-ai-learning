"""Make the Day 39 pictures.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_04_unsupervised/chapter_20_anomaly_detection/day_39_anomaly_detection/make_plots.py

It takes about 30 seconds.
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from anomaly_tools import RULE_LIMIT, RobustZ, http_split, http_train_labels, inject

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
PLOTS = HERE / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE = "#2a78d6"
ORANGE = "#d9822b"
GRID = {"color": "#dddddd", "linewidth": 0.6}


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(**GRID)
    ax.set_axisbelow(True)


def data_view(X, kind):
    attack = kind != "normal"
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(X[~attack, 1], X[~attack, 2], s=6, color=BLUE, alpha=0.25, label=f"normal ({int((~attack).sum()):,} rows)", marker="o", edgecolors="none")
    ax.scatter(X[attack, 1], X[attack, 2], s=22, color=ORANGE, label=f"hidden attacks ({int(attack.sum()):,} rows)", marker="x")
    ax.axvline(RULE_LIMIT, color="#555555", linestyle="--", linewidth=1)
    ax.annotate("rule limit: src_bytes = 9.0", (RULE_LIMIT, 14.3), textcoords="offset points", xytext=(-8, 0), ha="right", color="#555555")
    ax.set_xlabel("src_bytes (log of bytes + 0.1): the request")
    ax.set_ylabel("dst_bytes (log of bytes + 0.1): the answer")
    ax.set_title("Training connections (the labels are only drawn here, never used to fit)", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="lower left")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "data_view.png", dpi=115)
    plt.close(fig)


def injected_and_contamination(X, Xv, yv):
    clean = X[X[:, 1] <= RULE_LIMIT]
    normal_val = Xv[(Xv[:, 1] <= RULE_LIMIT) & (yv == 0)]
    injected, kind = inject(normal_val)
    rows = np.vstack([normal_val, injected])
    is_injected = np.r_[np.zeros(len(normal_val), bool), np.ones(len(injected), bool)]
    scaler = StandardScaler().fit(clean)
    sample = np.random.default_rng(0).choice(len(clean), 5000, replace=False)
    iso = IsolationForest(n_estimators=300, random_state=0).fit(clean)
    scores = {
        "z-score": np.abs((rows - clean.mean(axis=0)) / clean.std(axis=0)).max(axis=1),
        "robust z": -RobustZ().fit(clean).score_samples(rows),
        "Isolation\nForest": -iso.score_samples(rows),
        "LOF": -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(clean).score_samples(rows),
        "One-Class\nSVM": -OneClassSVM(nu=0.03, gamma="scale").fit(scaler.transform(clean[sample])).score_samples(scaler.transform(rows)),
        "K-Means\ndistance": KMeans(8, n_init=10, random_state=0).fit(scaler.transform(clean)).transform(scaler.transform(rows)).min(axis=1),
    }
    found = {0: [], 1: []}
    for score in scores.values():
        top = np.argsort(-score)[:120]
        hit = top[is_injected[top]] - len(normal_val)
        for k in (0, 1):
            found[k].append(int(np.sum(kind[hit] == k)))
    positions = np.arange(len(scores))
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.bar(positions - 0.2, found[0], 0.4, color=BLUE, label="spike (a big request)")
    ax.bar(positions + 0.2, found[1], 0.4, color=ORANGE, hatch="//", edgecolor="white", label="corner (a rare pair of values)")
    ax.set_xticks(positions, list(scores))
    ax.set_ylim(0, 74)
    ax.set_ylabel("injected anomalies found in the top 120 (of 60)")
    ax.set_title("Each detector finds a different kind of anomaly", loc="left")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "injected.png", dpi=115)
    plt.close(fig)

    train_score, normal_score, inj_score = -iso.score_samples(clean), -iso.score_samples(normal_val), -iso.score_samples(injected)
    budgets = [0.001, 0.003, 0.01, 0.03, 0.1]
    alarms, spikes, corners = [], [], []
    for c in budgets:
        threshold = np.quantile(train_score, 1 - c)
        alarms.append(int(np.sum(normal_score >= threshold)))
        spikes.append(int(np.sum((inj_score >= threshold) & (kind == 0))))
        corners.append(int(np.sum((inj_score >= threshold) & (kind == 1))))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(budgets, alarms, color=BLUE, marker="o")
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlabel("contamination (the share flagged)")
    left.set_ylabel("false alarms among 8,473 normal rows")
    left.set_title("The price: false alarms", loc="left")
    right.plot(budgets, spikes, color=BLUE, marker="o", linestyle="-", label="spikes found (of 60)")
    right.plot(budgets, corners, color=ORANGE, marker="s", linestyle="--", label="corners found (of 60)")
    right.set_xscale("log")
    right.set_xlabel("contamination (the share flagged)")
    right.set_ylabel("injected anomalies found")
    right.set_title("The gain: anomalies found", loc="left")
    right.legend(frameon=False, loc="center right")
    for ax in (left, right):
        tidy(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "contamination.png", dpi=115)
    plt.close(fig)


if __name__ == "__main__":
    X, Xv, yv, kind_v = http_split()
    data_view(X, http_train_labels())
    injected_and_contamination(X, Xv, yv)
    print("Saved 3 pictures in", PLOTS)
