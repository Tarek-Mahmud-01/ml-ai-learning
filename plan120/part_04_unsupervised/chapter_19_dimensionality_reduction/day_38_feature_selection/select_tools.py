"""Shared code of Day 38: the breast cancer tables, the Day 1 split and a few selection helpers.

The data is loaded from scikit-learn when the code runs (nothing is copied into the book).
Only the training and the validation rows are returned: the test rows are never used on this day.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cancer_tables():
    """Return (real, extended, y, names, train, val).

    real      the 30 real columns (569 rows)
    extended  the same 30 real columns + 40 columns of pure noise + a column that is always 1
              + a column that is 1 in only 3 rows. The 42 extra columns are MADE UP for practice
              (fixed seed), so that we know which columns are useless.
    y         1 = malignant, 0 = benign (in scikit-learn the target is 0 for malignant)
    train, val  the Day 1 split: row numbers of the first 70% and the next 15%
    """
    data = load_breast_cancer()
    y = (data.target == 0).astype(int)
    n = len(y)
    order = np.random.default_rng(42).permutation(n)
    n_train, n_val = int(0.70 * n), int(0.15 * n)
    train, val = order[:n_train], order[n_train:n_train + n_val]
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(n, 40))
    always = np.ones((n, 1))
    rare = np.zeros((n, 1))
    rare[rng.choice(n, 3, replace=False)] = 1
    extended = np.hstack([data.data, noise, always, rare])
    names = np.array(list(data.feature_names) + [f"noise_{i:02d}" for i in range(40)] + ["always_one", "rare_flag"])
    return data.data, extended, y, names, train, val


def cv_splitter():
    """The one 5-fold splitter of the day."""
    return StratifiedKFold(5, shuffle=True, random_state=42)


def scaled_logistic():
    """A fresh, unfitted model: scale, then logistic regression. All scores of the day use it."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def method_makers():
    """Four ways to pick k columns: a dictionary name -> function of k that returns an unfitted selector.

    Used in lesson section 9 and in make_plots.py. Each selector reads the labels, so it must sit
    inside a Pipeline (after the scaler) and be fitted on the training part of each fold only.
    """
    def mi_scores(A, b):
        return mutual_info_classif(A, b, random_state=0)

    def logistic():
        return LogisticRegression(max_iter=5000)

    def l1():
        return LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=5000, random_state=0)

    return {
        "mutual info": lambda k: SelectKBest(mi_scores, k=k),
        "RFE": lambda k: RFE(logistic(), n_features_to_select=k, step=3),
        "L1 logistic": lambda k: SelectFromModel(l1(), max_features=k, threshold=-np.inf),
        "forest importance": lambda k: SelectFromModel(RandomForestClassifier(100, random_state=0, n_jobs=-1), max_features=k, threshold=-np.inf),
    }


def vif_keep(X, limit=10.0):
    """The VIF recipe of lesson section 6: drop the column with the biggest VIF until all are at most `limit`.

    Return the list of column numbers that are kept. It does not read any label.
    """
    keep = list(range(X.shape[1]))
    while True:
        vif = np.diag(np.linalg.inv(np.corrcoef(X[:, keep].T)))
        if vif.max() <= limit:
            return keep
        keep.pop(int(np.argmax(vif)))
