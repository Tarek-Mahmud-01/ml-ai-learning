"""Helpers for Day 34: the data splits and K-Means from scratch.

The lesson shows this code step by step in sections 3 and 4. Later blocks import it, so that they stay short.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
WHOLESALE_COLS = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
PENGUIN_COLS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]


def day1_split(n):
    """The Day 1 split: seed 42, 70% train, 15% validation, the rest test. Returns three index arrays."""
    order = np.random.default_rng(42).permutation(n)
    a = int(0.70 * n)
    b = a + int(0.15 * n)
    return order[:a], order[a:b], order[b:]


def _split(data):
    train, val, _ = day1_split(len(data))          # the test indices are never used today
    return data.iloc[train].reset_index(drop=True), data.iloc[val].reset_index(drop=True)


def wholesale_split():
    """Wholesale customers: (train, validation) tables. 308 and 66 rows. Channel and Region are labels: hidden."""
    return _split(pd.read_csv(HERE / "datasets" / "wholesale_customers.csv"))


def penguins_split():
    """Palmer penguins without missing numbers: (train, validation) tables. 239 and 51 rows. species is hidden."""
    data = pd.read_csv(HERE / "datasets" / "penguins.csv").dropna(subset=PENGUIN_COLS)
    return _split(data.reset_index(drop=True))


def assign(X, centres):
    """Step 1 of Lloyd: the nearest centre of every row. Returns the labels and the squared distances."""
    d2 = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    return d2.argmin(axis=1), d2


def lloyd(X, centres, max_iter=100):
    """Lloyd's algorithm from the given start centres. Returns labels, centres and the J of every pass."""
    centres = np.array(centres, dtype=float)
    history = []
    for _ in range(max_iter):
        labels, d2 = assign(X, centres)
        history.append(d2[np.arange(len(X)), labels].sum())
        new = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centres[j]
                        for j in range(len(centres))])
        if np.allclose(new, centres):
            break
        centres = new
    return labels, centres, history


def random_start(X, k, rng):
    """k different rows, chosen with the same chance."""
    return X[rng.choice(len(X), size=k, replace=False)]


def plus_plus_start(X, k, rng):
    """k-means++: the next centre is a row chosen with a chance proportional to its squared distance."""
    centres = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = ((X[:, None, :] - np.array(centres)[None, :, :]) ** 2).sum(axis=2).min(axis=1)
        centres.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(centres)


def kmeans(X, k, seed=0, start="k-means++", n_init=1):
    """Run Lloyd n_init times, and keep the run with the smallest J. Returns labels, centres, J."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        first = plus_plus_start(X, k, rng) if start == "k-means++" else random_start(X, k, rng)
        labels, centres, history = lloyd(X, first)
        j = ((X - centres[labels]) ** 2).sum()
        if best is None or j < best[2]:
            best = (labels, centres, j)
    return best


def silhouette(X, labels):
    """The silhouette of every row: s = (b - a) / max(a, b). A row alone in its cluster gets 0."""
    dist = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    ids = np.unique(labels)
    scores = np.zeros(len(X))
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() == 1:
            continue
        a = dist[i, own].sum() / (own.sum() - 1)
        b = min(dist[i, labels == other].mean() for other in ids if other != labels[i])
        scores[i] = (b - a) / max(a, b)
    return scores
