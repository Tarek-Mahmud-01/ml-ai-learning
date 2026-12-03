"""Shared code of Day 32: the Adult income data, the split, and the same early stopping for four libraries.

The lesson, the pictures, the timing script and the practice tests use these rows and this code.
"""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).parent
LIBRARIES = ["xgboost", "lightgbm", "histgb", "catboost"]
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def split_rows(n, seed=42):
    """The Day 1 split: (train, validation, test) row numbers, 70 / 15 / 15."""
    order = np.random.default_rng(seed).permutation(n)
    a = int(0.70 * n)
    b = a + int(0.15 * n)
    return order[:a], order[a:b], order[b:]


def load_adult():
    """Return the table of 14 columns (text columns are still text, '?' is NaN) and y (1 = income over 50K).

    The 6 exact duplicate rows are removed BEFORE the split (Day 26).
    """
    table = pd.read_csv(HERE / "datasets" / "adult_sample.csv").drop_duplicates().reset_index(drop=True)
    y = table.pop("over_50k").to_numpy()
    return table, y


def adult_split():
    """Return X_train, y_train, X_val, y_val (DataFrames, NumPy arrays). No test rows.

    The text columns have the type 'category'. Their categories are taken from the TRAINING rows only,
    so a value that only the validation rows have becomes NaN (missing).
    """
    table, y = load_adult()
    train, val, _ = split_rows(len(y))
    X_train, X_val = table.iloc[train].copy(), table.iloc[val].copy()
    for column in text_columns(table):
        kind = pd.CategoricalDtype(sorted(X_train[column].dropna().unique()))
        X_train[column] = X_train[column].astype(kind)
        X_val[column] = X_val[column].astype(kind)
    return X_train, y[train], X_val, y[val]


def text_columns(table):
    return [c for c in table.columns if table[c].dtype == object or str(table[c].dtype) == "category"]


def for_catboost(X):
    """CatBoost wants plain text in its categorical columns, and no NaN there: write 'missing' instead."""
    X = X.copy()
    for column in text_columns(X):
        X[column] = X[column].astype(object).where(X[column].notna(), "missing").astype(str)
    return X


def new_model(library, learning_rate=0.1, **options):
    """A fresh classifier. All four get the same learning rate and the same limit of 1000 trees."""
    if library == "xgboost":
        return xgb.XGBClassifier(n_estimators=1000, learning_rate=learning_rate, enable_categorical=True,
                                 early_stopping_rounds=50, random_state=0, n_jobs=4, **options)
    if library == "lightgbm":
        return lgb.LGBMClassifier(n_estimators=1000, learning_rate=learning_rate, random_state=0, verbose=-1,
                                  n_jobs=4, **options)
    if library == "histgb":
        return HistGradientBoostingClassifier(max_iter=1000, learning_rate=learning_rate, early_stopping=False,
                                              random_state=0, **options)
    if library == "catboost":
        return CatBoostClassifier(iterations=1000, learning_rate=learning_rate, early_stopping_rounds=50,
                                  random_seed=0, verbose=0, thread_count=4, allow_writing_files=False, **options)
    raise ValueError(f"unknown library: {library}")


def fit_stopping(library, model, X, y, X_stop, y_stop):
    """Fit with early stopping on (X_stop, y_stop). Return the number of trees that the model keeps."""
    if library == "xgboost":
        model.fit(X, y, eval_set=[(X_stop, y_stop)], verbose=False)
        return model.best_iteration + 1
    if library == "lightgbm":
        model.fit(X, y, eval_set=[(X_stop, y_stop)], callbacks=[lgb.early_stopping(50, verbose=False)])
        return model.best_iteration_
    if library == "histgb":
        # no eval_set in scikit-learn: it keeps its own 10% of the rows aside when early_stopping=True
        model.set_params(early_stopping=True, n_iter_no_change=50)
        model.fit(X, y)
        return model.n_iter_
    if library == "catboost":
        model.fit(for_catboost(X), y, cat_features=text_columns(X), eval_set=(for_catboost(X_stop), y_stop))
        return model.get_best_iteration() + 1
    raise ValueError(f"unknown library: {library}")


def probability(library, model, X):
    """The probability of class 1 (income over 50K) for every row."""
    if library == "catboost":
        X = for_catboost(X)
    return model.predict_proba(X)[:, 1]


def inner_split(n, seed=1, share=0.8):
    """Row numbers (fit, stop) for early stopping inside a training part: 80% to fit, 20% to watch."""
    order = np.random.default_rng(seed).permutation(n)
    k = int(share * n)
    return order[:k], order[k:]


def validation_score(library, X, y, X_val, y_val, **options):
    """Fit on 80% of the training rows, watch the other 20% for early stopping, and score the validation rows.

    Return (AUC, log loss, number of trees kept).
    """
    fit, stop = inner_split(len(y))
    model = new_model(library, **options)
    trees = fit_stopping(library, model, X.iloc[fit], y[fit], X.iloc[stop], y[stop])
    p = probability(library, model, X_val)
    return roc_auc_score(y_val, p), log_loss(y_val, p), trees


def fitted_models(X, y, libraries):
    """A dictionary: library name -> model fitted with the same early stopping as validation_score."""
    fit, stop = inner_split(len(y))
    models = {}
    for library in libraries:
        models[library] = new_model(library)
        fit_stopping(library, models[library], X.iloc[fit], y[fit], X.iloc[stop], y[stop])
    return models
