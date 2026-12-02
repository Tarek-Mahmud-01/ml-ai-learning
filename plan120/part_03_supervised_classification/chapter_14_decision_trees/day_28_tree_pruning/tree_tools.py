"""Shared code of Day 28: the spam data, the split, and a decision tree written from scratch.

The lesson, the pictures and the practice tests use this ONE set of rows and this one tree.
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

    The 391 exact duplicate rows are removed BEFORE the split, so that a row and its twin
    cannot sit on both sides. The test rows are not returned.
    """
    table = pd.read_csv(HERE / "datasets" / "spambase.csv").drop_duplicates().reset_index(drop=True)
    X, y = table.drop(columns="spam"), table["spam"].to_numpy()
    train, val, _ = split_rows(len(y))
    A = X.to_numpy(float)
    return A[train], y[train], A[val], y[val], list(X.columns)


def cancer_split():
    """Breast cancer (used in dataset_practice.md): X_train, y_train, X_val, y_val. y = 1 means malignant.

    In scikit-learn the number 0 means malignant, so the labels are turned around. No test rows.
    """
    data = load_breast_cancer(as_frame=True)
    y = (data.target == 0).astype(int).to_numpy()
    train, val, _ = split_rows(len(y))
    return data.data.iloc[train].to_numpy(float), y[train], data.data.iloc[val].to_numpy(float), y[val]


# ---- a decision tree from scratch (lesson section 2) ----

def gini_from_counts(counts):
    """Gini impurity from class counts. counts has the classes on its last axis."""
    n = counts.sum(axis=-1)
    p = counts / np.maximum(n, 1)[..., None]
    return 1 - np.sum(p ** 2, axis=-1)


def best_split(X, y, n_classes, min_leaf=1):
    """Best question over all columns: (column, cut, gain), or None when nothing helps."""
    n = len(y)
    onehot = np.eye(n_classes)[y]
    total = onehot.sum(axis=0)
    parent = gini_from_counts(total)
    n_left = np.arange(1, n)
    best = None
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs = X[order, j]
        left = np.cumsum(onehot[order], axis=0)[:-1]            # class counts left of each cut position
        weighted = (n_left * gini_from_counts(left) + (n - n_left) * gini_from_counts(total - left)) / n
        allowed = (xs[1:] != xs[:-1]) & (n_left >= min_leaf) & (n - n_left >= min_leaf)
        if allowed.any():
            gains = np.where(allowed, np.round(parent - weighted, 12), -1.0)    # rounding keeps ties as ties
            i = int(np.argmax(gains))                           # the first best cut of this column
            if gains[i] > 1e-12 and (best is None or gains[i] > best[2] + 1e-12):
                best = (j, (xs[i] + xs[i + 1]) / 2, float(gains[i]))
    return best


def grow(X, y, n_classes, max_depth=None, min_leaf=1, depth=0):
    """Grow a tree: a nested dict. A leaf only has 'counts'; a question also has feature, cut, left, right."""
    node = {"counts": np.bincount(y, minlength=n_classes)}
    pure = node["counts"].max() == len(y)
    if not pure and (max_depth is None or depth < max_depth):
        split = best_split(X, y, n_classes, min_leaf)
        if split is not None:
            j, cut, _ = split
            left = X[:, j] <= cut
            node.update(feature=j, cut=cut,
                        left=grow(X[left], y[left], n_classes, max_depth, min_leaf, depth + 1),
                        right=grow(X[~left], y[~left], n_classes, max_depth, min_leaf, depth + 1))
    return node


def predict(tree, X):
    """The class of each row: walk down the questions, then take the biggest class of the leaf."""
    answers = []
    for row in X:
        node = tree
        while "feature" in node:
            node = node["left"] if row[node["feature"]] <= node["cut"] else node["right"]
        answers.append(int(np.argmax(node["counts"])))
    return np.array(answers)


def count_leaves(tree):
    return 1 if "feature" not in tree else count_leaves(tree["left"]) + count_leaves(tree["right"])


def depth_of(tree):
    return 0 if "feature" not in tree else 1 + max(depth_of(tree["left"]), depth_of(tree["right"]))
