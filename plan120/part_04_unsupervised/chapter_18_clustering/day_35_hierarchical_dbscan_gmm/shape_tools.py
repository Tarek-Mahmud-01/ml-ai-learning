"""Helpers for Day 35: the four simulated shapes, the penguin split, and the choice of epsilon for DBSCAN."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).parent
PENGUIN_COLS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]


def shapes():
    """Four simulated data sets (fixed seeds) and their true groups: {name: (X, truth)}.

    The truth is hidden while we fit. We use it afterwards, to measure (adjusted Rand index).
    """
    blobs = make_blobs(300, centers=[[0, 0], [5, 0], [2.5, 4.5]], cluster_std=[1.0, 0.6, 1.3], random_state=0)
    X, y = make_blobs(300, centers=[[0, 0], [4, 0], [2, 3.5]], cluster_std=1.0, random_state=1)
    tilted = (X @ np.array([[0.9, -0.7], [-0.3, 1.1]]), y)
    return {"blobs": blobs, "tilted blobs": tilted,
            "moons": make_moons(300, noise=0.07, random_state=0),
            "circles": make_circles(300, noise=0.05, factor=0.4, random_state=0)}


def k_distances(X, min_pts):
    """For every row, the distance to its (min_pts - 1)-th nearest OTHER row, sorted from small to large.

    A row is a core point of DBSCAN exactly when this distance is not larger than epsilon.
    """
    distances = NearestNeighbors(n_neighbors=min_pts).fit(X).kneighbors(X)[0][:, min_pts - 1]
    return np.sort(distances)


def knee_eps(X, min_pts):
    """Epsilon at the knee of the sorted k-distance curve: the point farthest below the straight line
    from the first to the last value. No labels are used."""
    d = k_distances(X, min_pts)
    along = np.arange(len(d)) / (len(d) - 1)
    height = (d - d[0]) / (d[-1] - d[0])
    return float(d[int(np.argmax(along - height))])


def penguins_split():
    """Palmer penguins without missing numbers: (train, validation) tables, 239 and 51 rows (Day 1 split)."""
    data = pd.read_csv(HERE / "datasets" / "penguins.csv").dropna(subset=PENGUIN_COLS).reset_index(drop=True)
    order = np.random.default_rng(42).permutation(len(data))
    a = int(0.70 * len(data))
    b = a + int(0.15 * len(data))                  # the test rows, order[b:], are not used today
    return data.iloc[order[:a]].reset_index(drop=True), data.iloc[order[a:b]].reset_index(drop=True)


def plateau_eps(X, min_pts, n_grid=60, min_run=5):
    """Epsilon in the middle of the longest plateau of the cluster count (noise is not counted).

    We run DBSCAN for n_grid values of epsilon. A plateau is a run of at least min_run neighbouring values with the
    same number of clusters, and at least 2 clusters. If there is none, we use the knee of the k-distance curve.
    No labels are used.
    """
    from sklearn.cluster import DBSCAN

    d = k_distances(X, min_pts)
    grid = np.linspace(d[0], 2.5 * np.median(d) + d[-1], n_grid)
    counts = [len(set(DBSCAN(eps=e, min_samples=min_pts).fit_predict(X)) - {-1}) for e in grid]
    best, start = None, 0
    for i in range(1, n_grid + 1):
        if i == n_grid or counts[i] != counts[start]:
            if counts[start] >= 2 and i - start >= min_run and (best is None or i - start > best[1] - best[0] + 1):
                best = (start, i - 1)
            start = i
    if best is None:
        return knee_eps(X, min_pts)
    return float(grid[(best[0] + best[1]) // 2])
