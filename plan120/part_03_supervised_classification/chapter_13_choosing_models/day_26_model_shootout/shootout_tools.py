"""Shared code of the Day 26 shoot-out.

The lesson, the pictures, the training script and the timing script all import
this ONE file. So they use the same rows, the same folds and the same preparation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).parent
DATASETS = ["breast_cancer", "spambase", "digits"]
MODELS = ["logistic", "knn", "nb", "svm"]
PREPS = ["raw", "scaled", "log+scaled"]
# The preparation chosen in lesson section 6, by CV on the training rows.
CHOSEN_PREP = {"breast_cancer": "scaled", "spambase": "log+scaled", "digits": "raw"}
# The small search of lesson section 7 (V5).
GRIDS = {
    "logistic": {"model__C": [0.01, 0.1, 1, 10, 100]},
    "knn": {"model__n_neighbors": [1, 3, 5, 7, 9, 15, 25], "model__weights": ["uniform", "distance"]},
    "nb": {"model__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1]},
    "svm": {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.001, 0.01, 0.1]},
}


def load_dataset(name):
    """Return (X, y): a table of features and an array of class numbers.

    For the two datasets with two classes, y = 1 is the POSITIVE class:
    malignant (breast_cancer) and spam (spambase).
    """
    if name == "breast_cancer":
        data = load_breast_cancer(as_frame=True)
        # in scikit-learn 0 means malignant, so we turn the numbers around
        return data.data, (data.target == 0).astype(int).to_numpy()
    if name == "digits":
        data = load_digits(as_frame=True)
        return data.data, data.target.to_numpy()
    if name == "spambase":
        table = pd.read_csv(HERE / "datasets" / "spambase.csv")
        table = table.drop_duplicates().reset_index(drop=True)     # before any split
        return table.drop(columns="spam"), table["spam"].to_numpy()
    raise ValueError(f"unknown dataset: {name}")


def split_rows(n, seed=42):
    """The Day 1 split: (train, validation, test) row numbers, 70 / 15 / 15."""
    order = np.random.default_rng(seed).permutation(n)
    a = int(0.70 * n)
    b = a + int(0.15 * n)
    return order[:a], order[a:b], order[b:]


def train_and_validation(name):
    """Return X_train, y_train, X_val, y_val. The test rows are not returned."""
    X, y = load_dataset(name)
    train, val, _ = split_rows(len(y))
    A = X.to_numpy(float)
    return A[train], y[train], A[val], y[val]


def new_model(name):
    """A fresh model with scikit-learn's default settings."""
    if name == "logistic":
        return LogisticRegression(max_iter=5000)   # more steps than the default 100
    if name == "knn":
        return KNeighborsClassifier()
    if name == "nb":
        return GaussianNB()
    if name == "svm":
        return SVC()
    raise ValueError(f"unknown model: {name}")


def with_prep(prep, model):
    """Put the preparation and the model into one Pipeline."""
    steps = []
    if prep == "log+scaled":
        steps.append(("log", FunctionTransformer(np.log1p)))   # log(1 + value)
    if prep in ("scaled", "log+scaled"):
        steps.append(("scale", StandardScaler()))
    if prep not in PREPS:
        raise ValueError(f"unknown preparation: {prep}")
    return Pipeline(steps + [("model", model)])


def folds():
    """The same 5 stratified folds for every model (fixed seed)."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def f1_name(y):
    """F1 of the positive class for two classes, macro-F1 for more."""
    return "f1" if len(np.unique(y)) == 2 else "f1_macro"
