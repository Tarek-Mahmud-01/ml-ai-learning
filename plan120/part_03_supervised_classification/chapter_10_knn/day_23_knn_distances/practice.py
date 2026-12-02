"""Day 23 practice: distances and K-Nearest Neighbours from scratch.

How to work:
  1. Write ONE function at a time (start with minkowski_distance).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_10_knn/day_23_knn_distances -k test_minkowski

Do not call KNeighborsClassifier, KNeighborsRegressor, StandardScaler or scipy.spatial.distance here.
That is the practice. NumPy (np.sum, np.abs, np.argsort, np.unique, np.mean ...) is allowed.
"""

import numpy as np


def minkowski_distance(a, b, p=2):
    """Minkowski distance: (sum of |a_i - b_i| ** p) ** (1 / p).

    p = 1 is Manhattan, p = 2 is Euclidean. a and b are two rows (lists of numbers).
    Hint: a = np.asarray(a, dtype=float), then np.sum and np.abs.
    """
    raise NotImplementedError("TODO: write minkowski_distance")


def cosine_similarity(a, b):
    """Cosine similarity: a . b divided by (length of a * length of b).

    Hint: a @ b is the dot product. np.linalg.norm(a) is the length of a.
    """
    raise NotImplementedError("TODO: write cosine_similarity")


def nearest_rows(X_train, query, k, p=2):
    """Positions (row numbers in X_train) of the k rows nearest to `query`, closest first.

    Use Minkowski distance with the given p. If two rows are equally far, the one with
    the smaller position comes first.
    Hint: one distance per training row: np.sum(np.abs(X_train - query) ** p, axis=1) ** (1 / p).
    Then np.argsort(..., kind="stable")[:k].
    """
    raise NotImplementedError("TODO: write nearest_rows")


def knn_classify(X_train, y_train, X_new, k, p=2, weighted=False):
    """Predict a class for every row of X_new, from the k nearest training rows.

    Plain vote: every neighbour counts 1.
    weighted=True: a neighbour at distance d counts 1 / d.
      If some neighbours have distance 0 (exact copies), ONLY those neighbours vote, each counting 1.
    On a tie, return the class that comes first in np.unique(y_train) (the smallest label).
    Return a NumPy array with one answer per row of X_new.
    Hint: loop over the rows of X_new. Use your nearest_rows idea, but you also need the distances.
    """
    raise NotImplementedError("TODO: write knn_classify")


def knn_regress(X_train, y_train, X_new, k):
    """Predict a number for every row of X_new: the mean y of the k nearest training rows (Euclidean).

    Return a NumPy array with one number per row of X_new.
    Hint: it is the same search as knn_classify. Only the last step changes.
    """
    raise NotImplementedError("TODO: write knn_regress")


def standardize(X_train, X_other):
    """Scale every column with the mean and std of X_TRAIN only. Return (scaled X_train, scaled X_other).

    z = (x - mean) / std, using the population std (np.std with ddof=0).
    If a column has std 0 in X_train, use 1 instead of 0, so the scaled column is all zeros.
    Hint: X_train.mean(axis=0) and X_train.std(axis=0). Never use X_other to compute them: that is leakage.
    """
    raise NotImplementedError("TODO: write standardize")


def choose_k(X_train, y_train, X_val, y_val, ks):
    """Return the k from `ks` with the fewest validation errors.

    If two values of k have the same number of errors, return the larger k (the smoother model).
    Use your own knn_classify with plain votes and Euclidean distance.
    Hint: one pass over ks; count np.sum(predictions != y_val).
    """
    raise NotImplementedError("TODO: write choose_k")


def box_side(share, d):
    """Side length of a small box (inside a box with side 1, in d dimensions) that holds `share` of evenly spread points.

    Lesson section 10: the share is side ** d, so the side is share ** (1 / d).
    """
    raise NotImplementedError("TODO: write box_side")
