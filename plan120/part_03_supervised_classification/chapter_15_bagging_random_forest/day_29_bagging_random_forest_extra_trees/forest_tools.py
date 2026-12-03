"""Shared code of Day 29: the spam data, the split, and a bagged forest written from scratch.

The tree is the tree of Day 28 with ONE new option: max_features (how many random columns may be
tried at each question). The lesson, the pictures and the practice tests use these same rows.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

HERE = Path(__file__).parent


def split_rows(n, seed=42):
    """The Day 1 split: (train, validation, test) row numbers, 70 / 15 / 15."""
    order = np.random.default_rng(seed).permutation(n)
    a = int(0.70 * n)
    b = a + int(0.15 * n)
    return order[:a], order[a:b], order[b:]


def spam_split():
    """Return X_train, y_train, X_val, y_val (NumPy arrays) and the column names. 1 = spam.

    The 391 exact duplicate rows are removed BEFORE the split. The test rows are not returned.
    """
    table = pd.read_csv(HERE / "datasets" / "spambase.csv").drop_duplicates().reset_index(drop=True)
    X, y = table.drop(columns="spam"), table["spam"].to_numpy()
    train, val, _ = split_rows(len(y))
    A = X.to_numpy(float)
    return A[train], y[train], A[val], y[val], list(X.columns)


def cancer_split():
    """Breast cancer (used in dataset_practice.md): X_train, y_train, X_val, y_val, names. y = 1 means malignant.

    In scikit-learn the number 0 means malignant, so the labels are turned around. No test rows.
    """
    data = load_breast_cancer(as_frame=True)
    y = (data.target == 0).astype(int).to_numpy()
    train, val, _ = split_rows(len(y))
    A = data.data.to_numpy(float)
    return A[train], y[train], A[val], y[val], list(data.data.columns)


# ---- a decision tree from scratch (Day 28), with random columns at each question ----

def gini_from_counts(counts):
    n = counts.sum(axis=-1)
    p = counts / np.maximum(n, 1)[..., None]
    return 1 - np.sum(p ** 2, axis=-1)


def best_split(X, y, n_classes, min_leaf=1, columns=None):
    """Best question among the given columns (all columns if None): (column, cut, gain), or None."""
    n = len(y)
    onehot = np.eye(n_classes)[y]
    total = onehot.sum(axis=0)
    parent = gini_from_counts(total)
    n_left = np.arange(1, n)
    best = None
    for j in (range(X.shape[1]) if columns is None else columns):
        order = np.argsort(X[:, j], kind="stable")
        xs = X[order, j]
        left = np.cumsum(onehot[order], axis=0)[:-1]
        weighted = (n_left * gini_from_counts(left) + (n - n_left) * gini_from_counts(total - left)) / n
        allowed = (xs[1:] != xs[:-1]) & (n_left >= min_leaf) & (n - n_left >= min_leaf)
        if allowed.any():
            gains = np.where(allowed, np.round(parent - weighted, 12), -1.0)
            i = int(np.argmax(gains))
            if gains[i] > 1e-12 and (best is None or gains[i] > best[2] + 1e-12):
                best = (j, (xs[i] + xs[i + 1]) / 2, float(gains[i]))
    return best


def grow(X, y, n_classes, max_depth=None, min_leaf=1, max_features=None, rng=None, depth=0):
    """Grow a tree (a nested dict). With max_features = m, each question looks at m random columns only."""
    node = {"counts": np.bincount(y, minlength=n_classes)}
    if node["counts"].max() < len(y) and (max_depth is None or depth < max_depth):
        columns = None if max_features is None else rng.choice(X.shape[1], max_features, replace=False)
        split = best_split(X, y, n_classes, min_leaf, columns)
        if split is not None:
            j, cut, _ = split
            left = X[:, j] <= cut
            node.update(feature=j, cut=cut,
                        left=grow(X[left], y[left], n_classes, max_depth, min_leaf, max_features, rng, depth + 1),
                        right=grow(X[~left], y[~left], n_classes, max_depth, min_leaf, max_features, rng, depth + 1))
    return node


def tree_proba(tree, X):
    """For each row, the share of class 1 in the leaf where the row ends (two classes)."""
    out = np.empty(len(X))
    for r, row in enumerate(X):
        node = tree
        while "feature" in node:
            node = node["left"] if row[node["feature"]] <= node["cut"] else node["right"]
        out[r] = node["counts"][1] / node["counts"].sum()
    return out


# ---- bagging and the random forest (lesson sections 4 to 6) ----

def bootstrap_rows(n, rng):
    """n row numbers drawn WITH replacement from 0 .. n-1."""
    return rng.integers(0, n, n)


def fit_forest(X, y, n_trees=25, max_features=None, max_depth=None, min_leaf=1, seed=0):
    """Bagging (max_features=None) or a random forest (max_features = m). Return a list of (tree, rows used)."""
    rng = np.random.default_rng(seed)
    forest = []
    for _ in range(n_trees):
        rows = bootstrap_rows(len(y), rng)
        forest.append((grow(X[rows], y[rows], 2, max_depth, min_leaf, max_features, rng), rows))
    return forest


def forest_proba(forest, X):
    """The vote share of class 1: the mean of the leaf shares of all trees."""
    return np.mean([tree_proba(tree, X) for tree, _ in forest], axis=0)


def oob_proba(forest, X):
    """For each training row, the mean of the trees that did NOT have the row in their bootstrap sample.
    A row that every tree saw gets nan."""
    n = len(X)
    total, count = np.zeros(n), np.zeros(n)
    for tree, rows in forest:
        out = np.ones(n, bool)
        out[rows] = False
        total[out] += tree_proba(tree, X[out])
        count[out] += 1
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)
