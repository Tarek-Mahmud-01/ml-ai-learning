r"""Measure fit time, predict time and saved size of the four libraries.

Run from this day folder:
    ..\..\..\..\venv\Scripts\python.exe time_libraries.py

Times change from run to run and from computer to computer, so the lesson shows one run as an
example. Compare the ORDER and the rough size, not the digits. Every model gets 300 trees, the same
learning rate (0.1) and no early stopping, so that the work is the same.
"""

import io
import pickle
import time
import warnings

import numpy as np
from sklearn.datasets import make_classification

from gbm_tools import LIBRARIES, adult_split, for_catboost, new_model, text_columns

warnings.filterwarnings("ignore")
REPEATS = 3
TREES = 300


def median_seconds(action):
    seconds = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        action()
        seconds.append(time.perf_counter() - start)
    return float(np.median(seconds))


def fixed_model(library):
    """The same model as new_model, but with exactly TREES trees and no early stopping."""
    model = new_model(library)
    if library == "xgboost":
        model.set_params(n_estimators=TREES, early_stopping_rounds=None)
    elif library == "lightgbm":
        model.set_params(n_estimators=TREES)
    elif library == "histgb":
        model.set_params(max_iter=TREES, early_stopping=False)
    else:
        model.set_params(iterations=TREES, early_stopping_rounds=None)
    return model


def measure(name, X, y, X_other):
    print(f"\n{name}: {len(y)} training rows, {X.shape[1]} columns, {TREES} trees")
    print(f"{'library':10s} fit (s)  predict 1000 rows (ms)  saved model (KB)")
    for library in LIBRARIES:
        frame = for_catboost(X) if library == "catboost" else X
        other = for_catboost(X_other) if library == "catboost" else X_other
        cats = text_columns(X) if library == "catboost" else None

        def fit():
            model = fixed_model(library)
            model.fit(frame, y, cat_features=cats) if cats else model.fit(frame, y)
            return model

        fit_time = median_seconds(fit)
        model = fit()
        rows = other.iloc[:1000] if hasattr(other, "iloc") else other[:1000]
        predict_time = median_seconds(lambda: model.predict_proba(rows))
        size = len(pickle.dumps(model)) / 1024
        print(f"{library:10s} {fit_time:7.2f}  {1000 * predict_time:20.1f}  {size:16.0f}")


if __name__ == "__main__":
    X, y, X_val, _ = adult_split()
    measure("Adult income sample", X, y, X_val)
    import pandas as pd
    X_big, y_big = make_classification(n_samples=100_000, n_features=30, n_informative=12, random_state=0)
    big = pd.DataFrame(X_big, columns=[f"f{i}" for i in range(30)])
    measure("made-up numeric table", big, y_big, big)
