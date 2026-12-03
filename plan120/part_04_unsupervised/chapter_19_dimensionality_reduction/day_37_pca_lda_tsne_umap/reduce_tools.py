"""Shared code of Day 37: the digits split, PCA from scratch (np.linalg.eigh) and LDA from scratch.

The lesson shows these functions in sections 3 and 7. Read this file once.
The digits are loaded from scikit-learn when the code runs. Only the training and the
validation rows are returned: the test rows are never used on this day.
"""

import numpy as np
from scipy.linalg import eigh as generalized_eigh
from sklearn.datasets import load_digits


def digits_split():
    """The 1,797 digits with the Day 1 split. Return X_train, y_train, X_val, y_val."""
    X, y = load_digits(return_X_y=True)
    n = len(y)
    order = np.random.default_rng(42).permutation(n)
    n_train, n_val = int(0.70 * n), int(0.15 * n)
    train, val = order[:n_train], order[n_train:n_train + n_val]
    return X[train], y[train], X[val], y[val]


def pca_fit(X):
    """Return (mean, vectors, values): the column means, the axes as columns, the variance on each axis."""
    mean = X.mean(axis=0)
    centred = X - mean
    covariance = centred.T @ centred / (len(X) - 1)
    values, vectors = np.linalg.eigh(covariance)     # eigh: for a symmetric matrix, values from small to big
    order = np.argsort(values)[::-1]                 # we want the biggest variance first
    values, vectors = values[order], vectors[:, order]
    for j in range(vectors.shape[1]):                # sign rule: the biggest entry of each axis is positive
        if vectors[np.argmax(np.abs(vectors[:, j])), j] < 0:
            vectors[:, j] = -vectors[:, j]
    return mean, vectors, values


def pca_transform(X, mean, vectors, k):
    """Scores on the first k axes: centre, then multiply by the axes."""
    return (X - mean) @ vectors[:, :k]


def pca_inverse(Z, mean, vectors):
    """Go back from k scores to the original columns (an approximation when k is small)."""
    return Z @ vectors[:, :Z.shape[1]].T + mean


def scatter_matrices(X, y):
    """Within-class scatter Sw and between-class scatter Sb (lesson section 7)."""
    overall = X.mean(axis=0)
    d = X.shape[1]
    within, between = np.zeros((d, d)), np.zeros((d, d))
    for c in np.unique(y):
        rows = X[y == c]
        centre = rows.mean(axis=0)
        within += (rows - centre).T @ (rows - centre)
        gap = (centre - overall).reshape(-1, 1)
        between += len(rows) * gap @ gap.T
    return within, between


def lda_fit(X, y, k):
    """The k best axes (as columns) and their values: solve Sb v = value * Sw v, biggest value first."""
    within, between = scatter_matrices(X, y)
    values, vectors = generalized_eigh(between, within)
    order = np.argsort(values)[::-1][:k]
    return vectors[:, order], values[order]
