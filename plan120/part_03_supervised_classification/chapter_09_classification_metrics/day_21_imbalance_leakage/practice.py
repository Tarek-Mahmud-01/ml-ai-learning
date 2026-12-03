"""Day 21 practice: weights, SMOTE, Tomek links, a tuned cut, folds without leakage, and a leak scan.

How to work:
  1. Write ONE function at a time (start with class_weights: it is short).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_21_imbalance_leakage -k test_class_weights

Do not call imbalanced-learn (imblearn) here. That is the practice.
NumPy is allowed. scikit-learn is allowed for StratifiedKFold and roc_auc_score only.
"""

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def class_weights(y):
    """The balanced class weights of lesson section 2: w_c = n / (k * n_c).

    y is a 1-D array of whole-number classes. Return a dict {class: weight}, for example {0: 0.51, 1: 25.0}.
    Hint: np.unique(y, return_counts=True).
    """
    raise NotImplementedError("TODO: write class_weights")


def smote(X_min, n_new, k=5, seed=0):
    """New minority points by SMOTE (lesson section 3).

    X_min: a 2-D array, one row for each minority row. Return an array with n_new rows (and the same columns).
    For each new row: pick a random row i, pick one of its k nearest OTHER rows j (Euclidean distance),
    pick a random lam from 0 to 1, and return X_min[i] + lam * (X_min[j] - X_min[i]).
    Use rng = np.random.default_rng(seed). A row is not its own neighbour.
    Hint: build the matrix of all distances, put np.inf on its diagonal, then np.argsort(d, axis=1)[:, :k].
    """
    raise NotImplementedError("TODO: write smote")


def random_oversample(X, y, seed=0):
    """Copy random minority rows until the two classes have the same number of rows.

    Return (X_new, y_new). The original rows come first, in the original order. The extra rows come after
    them: they are copies of minority rows, drawn with replacement (rng = np.random.default_rng(seed)).
    If the classes are already equal, return the rows unchanged.
    """
    raise NotImplementedError("TODO: write random_oversample")


def tomek_links(X, y):
    """All Tomek links: pairs (i, j) with i < j, where i and j are each other's nearest neighbour
    (Euclidean distance) and have different classes. Return a list of tuples, sorted.

    Hint: the nearest OTHER row of every row, then compare the two directions.
    """
    raise NotImplementedError("TODO: write tomek_links")


def best_f1_cut(y_true, scores):
    """The cut that gives the highest F1, and that F1. Return (cut, f1).

    Try every different score as a cut: a row is called positive when its score is >= the cut.
    If two cuts give the same F1, return the smaller cut.
    F1 = 2 * TP / (2 * TP + FP + FN). A cut that calls nobody positive has F1 = 0.
    """
    raise NotImplementedError("TODO: write best_f1_cut")


def inside_folds(X, y, n_splits=5, seed=0):
    """Folds for a re-sampled cross-validation, WITHOUT leakage (lesson section 4).

    Use StratifiedKFold(n_splits, shuffle=True, random_state=seed). For each fold, return a tuple
    (X_fit, y_fit, X_check, y_check):
      - the fitting rows go through random_oversample (your function above, with the same seed), so the
        classes are equal;
      - the checking rows stay exactly as they are: no copies, no new rows.
    Return a list with one tuple for each fold.
    """
    raise NotImplementedError("TODO: write inside_folds")


def leaky_columns(X, y, names, limit=0.95):
    """The names of the columns that look too good to be true (lesson section 8.3).

    For each column, take its ROC-AUC against y (roc_auc_score(y, X[:, j])) and use
    max(auc, 1 - auc), so that a column that goes the wrong way counts too.
    Return the list of names with a value >= limit, in the column order.
    """
    raise NotImplementedError("TODO: write leaky_columns")
