"""Shared code of Day 30: the data, the Day 1 split, and AdaBoost with decision stumps from scratch.

The lesson, the pictures and the practice tests use these same rows.
Labels for boosting are -1 and +1 (the positive class is +1).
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
    """X_train, y_train, X_val, y_val and the column names. y is 0 / 1 here (1 = spam).

    The 391 exact duplicate rows are removed BEFORE the split. The test rows are not returned.
    """
    table = pd.read_csv(HERE / "datasets" / "spambase.csv").drop_duplicates().reset_index(drop=True)
    X, y = table.drop(columns="spam"), table["spam"].to_numpy()
    train, val, _ = split_rows(len(y))
    A = X.to_numpy(float)
    return A[train], y[train], A[val], y[val], list(X.columns)


def cancer_split():
    """Breast cancer: X_train, y_train, X_val, y_val, names. y = 1 means malignant (scikit-learn has it the other way).

    No test rows.
    """
    data = load_breast_cancer(as_frame=True)
    y = (data.target == 0).astype(int).to_numpy()
    train, val, _ = split_rows(len(y))
    A = data.data.to_numpy(float)
    return A[train], y[train], A[val], y[val], list(data.data.columns)


def to_signed(y):
    """0 / 1 labels to -1 / +1 labels."""
    return 2 * np.asarray(y) - 1


# ---- AdaBoost with decision stumps (lesson section 4) ----

def sort_columns(X):
    """For every column, the row numbers that sort it. Done once: the columns do not change between rounds."""
    return np.argsort(X, axis=0, kind="stable")


def fit_stump(X, y, w, order):
    """The stump with the smallest WEIGHTED error. y holds -1 / +1 and w holds weights that add up to 1.

    A stump is (column, cut, polarity): it says `polarity` when x > cut and `-polarity` otherwise.
    Return (column, cut, polarity, error). All columns and all cuts are tried at once with cumulative sums.
    """
    n, p = X.shape
    xs = np.take_along_axis(X, order, axis=0)                       # every column sorted
    ys, ws = y[order], w[order]                                      # labels and weights in the same order
    cum_pos = np.cumsum(ws * (ys == 1), axis=0)[:-1]                 # weight of the +1 rows at or below each cut
    cum_neg = np.cumsum(ws * (ys == -1), axis=0)[:-1]
    total_pos, total_neg = (w * (y == 1)).sum(), (w * (y == -1)).sum()
    err_plus = cum_pos + (total_neg - cum_neg)                       # polarity +1: left says -1, right says +1
    err_minus = cum_neg + (total_pos - cum_pos)                      # polarity -1: the opposite
    valid = xs[1:] != xs[:-1]                                        # a cut must fall between two different values
    best = None
    for polarity, err in ((1, err_plus), (-1, err_minus)):
        err = np.where(valid, err, np.inf)
        i = np.unravel_index(np.argmin(err), err.shape)              # the first smallest error (top rows first)
        if best is None or err[i] < best[3] - 1e-12:
            best = (int(i[1]), float((xs[i[0], i[1]] + xs[i[0] + 1, i[1]]) / 2), polarity, float(err[i]))
    return best


def stump_predict(X, column, cut, polarity):
    return np.where(X[:, column] > cut, polarity, -polarity)


def adaboost_fit(X, y, rounds, learning_rate=1.0, record_weights=False):
    """AdaBoost. y is -1 / +1. Return the list of (column, cut, polarity, alpha), and the weights of every round if asked."""
    n = len(y)
    w = np.full(n, 1 / n)
    order = sort_columns(X)
    model, history = [], []
    for _ in range(rounds):
        column, cut, polarity, error = fit_stump(X, y, w, order)
        error = min(max(error, 1e-10), 1 - 1e-10)
        alpha = learning_rate * 0.5 * np.log((1 - error) / error)
        pred = stump_predict(X, column, cut, polarity)
        if record_weights:
            history.append(w.copy())
        w = w * np.exp(-alpha * y * pred)
        w /= w.sum()
        model.append((column, cut, polarity, alpha))
    return (model, history, w) if record_weights else model


def adaboost_score(model, X):
    """The weighted vote: the sum of alpha * h(x). Its sign is the class."""
    return sum(alpha * stump_predict(X, column, cut, polarity) for column, cut, polarity, alpha in model)


def adaboost_predict(model, X):
    return np.where(adaboost_score(model, X) >= 0, 1, -1)
