"""Shared code of Day 27: the tiny weather table, the data splits and the split functions.

The lesson, the pictures and the practice tests use these ONE set of rows and functions.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes

# A classic teaching table (J. R. Quinlan, 1986), written out here as 14 made-up days.
PLAY_ROWS = [
    ("sunny", "hot", "high", "weak", "no"), ("sunny", "hot", "high", "strong", "no"),
    ("overcast", "hot", "high", "weak", "yes"), ("rain", "mild", "high", "weak", "yes"),
    ("rain", "cool", "normal", "weak", "yes"), ("rain", "cool", "normal", "strong", "no"),
    ("overcast", "cool", "normal", "strong", "yes"), ("sunny", "mild", "high", "weak", "no"),
    ("sunny", "cool", "normal", "weak", "yes"), ("rain", "mild", "normal", "weak", "yes"),
    ("sunny", "mild", "normal", "strong", "yes"), ("overcast", "mild", "high", "strong", "yes"),
    ("overcast", "hot", "normal", "weak", "yes"), ("rain", "mild", "high", "strong", "no"),
]


def play_tennis():
    """The 14-day table: outlook, temperature, humidity, wind, play (yes or no)."""
    return pd.DataFrame(PLAY_ROWS, columns=["outlook", "temperature", "humidity", "wind", "play"])


def split_rows(n, seed=42):
    """The Day 1 split: (train, validation, test) row numbers, 70 / 15 / 15."""
    order = np.random.default_rng(seed).permutation(n)
    a = int(0.70 * n)
    b = a + int(0.15 * n)
    return order[:a], order[a:b], order[b:]


def cancer_split():
    """Return X_train, y_train, X_val, y_val. y = 1 means malignant (the positive class).

    In scikit-learn the number 0 means malignant, so the labels are turned around here.
    The test rows are not returned.
    """
    data = load_breast_cancer(as_frame=True)
    y = (data.target == 0).astype(int).to_numpy()
    train, val, _ = split_rows(len(y))
    return data.data.iloc[train], y[train], data.data.iloc[val], y[val]


def diabetes_train():
    """Return X_train, y_train of the diabetes data (the Day 1 split). Validation and test are not returned."""
    table = load_diabetes(as_frame=True).frame
    train, _, _ = split_rows(len(table))
    rows = table.iloc[train]
    return rows.drop(columns="target"), rows["target"].to_numpy()


# ---- the split functions (lesson sections 2, 3, 5, 7 and 8) ----

def gini(labels):
    """Gini impurity: 1 - sum of p squared."""
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(1 - np.sum(p ** 2))


def entropy(labels):
    """Entropy in bits: - sum of p * log2(p)."""
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)) + 0.0)         # + 0.0 only turns -0.0 into 0.0


def variance(values):
    """Mean of the squared differences from the mean (divide by n, as a regression tree does)."""
    values = np.asarray(values, dtype=float)
    return float(np.mean((values - values.mean()) ** 2))


IMPURITY = {"gini": gini, "entropy": entropy, "variance": variance}


def information_gain(parent, groups, kind="entropy"):
    """Impurity of the parent minus the weighted impurity of the groups."""
    n = sum(len(g) for g in groups)
    weighted = sum(len(g) / n * IMPURITY[kind](g) for g in groups)
    return IMPURITY[kind](parent) - weighted


def gain_ratio(parent, groups, kind="entropy"):
    """Information gain divided by the 'split information' of the group sizes."""
    n = sum(len(g) for g in groups)
    share = np.array([len(g) / n for g in groups])
    return information_gain(parent, groups, kind) / float(-np.sum(share * np.log2(share)))


def best_threshold(x, y, kind="gini"):
    """Try every midpoint between neighbouring different values of x. Return (threshold, gain).

    The question is 'x <= threshold?'. The first threshold with the highest gain wins.
    kind is 'gini' or 'entropy' for classes, 'variance' for numbers.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y)
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    best_gain, best_cut = 0.0, None
    for i in range(1, len(x)):
        if x[i] == x[i - 1]:
            continue                                   # no cut between equal values
        gain = information_gain(y, [y[:i], y[i:]], kind)
        if gain > best_gain + 1e-12:
            best_gain, best_cut = gain, (x[i - 1] + x[i]) / 2
    return best_cut, best_gain
