"""Shared code of Day 31: the data, and gradient boosting written from scratch.

The lesson, the pictures and the practice tests use these rows and this code.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).parent


def split_rows(n, seed=42):
    """The Day 1 split: (train, validation, test) row numbers, 70 / 15 / 15."""
    order = np.random.default_rng(seed).permutation(n)
    a = int(0.70 * n)
    b = a + int(0.15 * n)
    return order[:a], order[a:b], order[b:]


def diabetes_split():
    """Return X_train, y_train, X_val, y_val (NumPy arrays) and the column names. No test rows."""
    table = load_diabetes(as_frame=True).frame
    X, y = table.drop(columns="target"), table["target"].to_numpy()
    train, val, _ = split_rows(len(y))
    A = X.to_numpy(float)
    return A[train], y[train], A[val], y[val], list(X.columns)


def spam_split():
    """Return X_train, y_train, X_val, y_val and the column names. 1 = spam. No test rows.

    The 391 exact duplicate e-mails are removed BEFORE the split (Day 26).
    """
    table = pd.read_csv(HERE / "datasets" / "spambase.csv").drop_duplicates().reset_index(drop=True)
    X, y = table.drop(columns="spam"), table["spam"].to_numpy()
    train, val, _ = split_rows(len(y))
    A = X.to_numpy(float)
    return A[train], y[train], A[val], y[val], list(X.columns)


def rmse(y, prediction):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(prediction)) ** 2)))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class MyGradientBoosting:
    """Gradient boosting for the squared error: every tree fits the residuals of the sum so far."""

    def __init__(self, n_trees=100, learning_rate=0.1, max_depth=3, seed=0):
        self.n_trees, self.learning_rate, self.max_depth, self.seed = n_trees, learning_rate, max_depth, seed

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)            # ONE random stream for all trees (it breaks ties)
        self.start = y.mean()                             # F0: the best single number for squared error
        F = np.full(len(y), self.start)
        self.trees = []
        for _ in range(self.n_trees):
            residual = y - F                              # the negative gradient (lesson section 3)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=rng).fit(X, residual)
            F = F + self.learning_rate * tree.predict(X)
            self.trees.append(tree)
        return self

    def staged_predict(self, X):
        """Yield the prediction after 1 tree, after 2 trees, and so on."""
        F = np.full(len(X), self.start)
        for tree in self.trees:
            F = F + self.learning_rate * tree.predict(X)
            yield F.copy()

    def predict(self, X):
        F = np.full(len(X), self.start)
        for tree in self.trees:
            F = F + self.learning_rate * tree.predict(X)
        return F


def boost_classifier(X, y, n_trees=100, learning_rate=0.1, max_depth=3, newton=True, seed=0):
    """Gradient boosting for two classes with the log loss. Return a function: rows -> probability of class 1.

    F is a log-odds score. Every round fits a tree to the residual y - p. With newton=True each leaf
    value is then replaced by (sum of residuals in the leaf) / (sum of p * (1 - p) in the leaf).
    """
    rng = np.random.RandomState(seed)
    base = y.mean()
    start = np.log(base / (1 - base))                     # the log-odds of the class share
    F = np.full(len(y), start)
    trees = []
    for _ in range(n_trees):
        p = sigmoid(F)
        residual = y - p                                  # the negative gradient of the log loss
        tree = DecisionTreeRegressor(max_depth=max_depth, random_state=rng).fit(X, residual)
        if newton:
            leaf = tree.apply(X)
            for node in np.unique(leaf):
                rows = leaf == node
                tree.tree_.value[node, 0, 0] = residual[rows].sum() / (p[rows] * (1 - p[rows])).sum()
        F = F + learning_rate * tree.predict(X)
        trees.append(tree)

    def probability(rows):
        score = np.full(len(rows), start)
        for tree in trees:
            score = score + learning_rate * tree.predict(rows)
        return sigmoid(score)

    return probability
