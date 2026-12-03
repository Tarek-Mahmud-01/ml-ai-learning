"""Shared code of Day 33: the spam data, the split, the folds and the list of models of the benchmark.

The lesson, the pictures, the benchmark script and the API use these rows and these models.
"""

import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent
warnings.filterwarnings("ignore")


def split_rows(n, seed=42):
    """The Day 1 split: (train, validation, test) row numbers, 70 / 15 / 15."""
    order = np.random.default_rng(seed).permutation(n)
    a = int(0.70 * n)
    b = a + int(0.15 * n)
    return order[:a], order[a:b], order[b:]


def spam_split():
    """Return X_train, y_train, X_val, y_val (NumPy arrays) and the column names. 1 = spam. No test rows.

    The 391 exact duplicate e-mails are removed BEFORE the split (Day 26).
    """
    table = pd.read_csv(HERE / "datasets" / "spambase.csv").drop_duplicates().reset_index(drop=True)
    X, y = table.drop(columns="spam"), table["spam"].to_numpy()
    train, val, _ = split_rows(len(y))
    A = X.to_numpy(float)
    return A[train], y[train], A[val], y[val], list(X.columns)


def folds():
    """The same 5 stratified folds as Day 26."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def scaled(model):
    """log(1 + x), then standard scaling, then the model: the preparation that won on spambase on Day 26."""
    return Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler()), ("model", model)])


class CutAtHalf(LinearRegression):
    """Linear regression on the 0/1 labels (Days 4 to 8). It has no probabilities: predict says 1 if the line says 0.5 or more."""

    def predict(self, X):
        return (super().predict(X) >= 0.5).astype(int)

    def decision_function(self, X):
        return super().predict(X)


def base_models():
    """Three different members for voting and stacking: a kernel model, a bagging model and a boosting model.

    Fresh copies at every call. We chose them by family (lesson section 2 says how clean this choice is).
    """
    return [("svm", scaled(SVC(C=10, gamma=0.01, probability=True, random_state=0))),
            ("extra trees", ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=4)),
            ("lightgbm", lgb.LGBMClassifier(random_state=0, verbose=-1, n_jobs=4))]


def benchmark_models():
    """The models of Days 4 to 33 that can classify a table: a list of (name, day, estimator)."""
    return [
        ("always 'not spam'", "26", DummyClassifier(strategy="most_frequent")),
        ("linear regression, cut at 0.5", "4-8", scaled(CutAtHalf())),
        ("logistic regression, L2", "17-19", scaled(LogisticRegression(max_iter=5000))),
        ("logistic regression, L1", "14, 17", scaled(LogisticRegression(penalty="l1", solver="liblinear", max_iter=5000, random_state=0))),
        ("LDA", "24", scaled(LinearDiscriminantAnalysis())),
        ("QDA (reg_param 0.9)", "24", scaled(QuadraticDiscriminantAnalysis(reg_param=0.9))),
        ("Gaussian naive Bayes", "24", scaled(GaussianNB())),
        ("KNN, k = 5", "23", scaled(KNeighborsClassifier())),
        ("SVM, linear", "25", scaled(SVC(kernel="linear", probability=True, random_state=0))),
        ("SVM, RBF (C 10, gamma 0.01)", "25", scaled(SVC(C=10, gamma=0.01, probability=True, random_state=0))),
        ("decision tree, depth 6", "27-28", DecisionTreeClassifier(max_depth=6, random_state=0)),
        ("random forest", "29", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=4)),
        ("extra trees", "29", ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=4)),
        ("AdaBoost", "30", AdaBoostClassifier(n_estimators=200, random_state=0)),
        ("gradient boosting (scikit-learn)", "31", GradientBoostingClassifier(random_state=0)),
        ("HistGradientBoosting", "32", HistGradientBoostingClassifier(random_state=0)),
        ("XGBoost", "32", xgb.XGBClassifier(random_state=0, n_jobs=4)),
        ("LightGBM", "32", lgb.LGBMClassifier(random_state=0, verbose=-1, n_jobs=4)),
        ("CatBoost", "32", CatBoostClassifier(random_seed=0, verbose=0, thread_count=4, allow_writing_files=False)),
        ("hard voting: SVM + extra trees + LightGBM", "33", VotingClassifier(base_models(), voting="hard")),
        ("soft voting: SVM + extra trees + LightGBM", "33", VotingClassifier(base_models(), voting="soft")),
        ("stacking: the same three + logistic", "33", StackingClassifier(base_models(), final_estimator=LogisticRegression(),
                                                                         cv=folds(), stack_method="predict_proba")),
    ]


def score_model(model, X, y):
    """5-fold CV of one model. Return a dictionary of fold scores and times.

    Accuracy and F1 (spam is the positive class) for every model; the ROC AUC and the log loss only
    for models that give probabilities.
    """
    metrics = ["accuracy", "f1"]
    if hasattr(model, "predict_proba"):
        metrics += ["roc_auc", "neg_log_loss"]
    return cross_validate(model, X, y, cv=folds(), scoring=metrics)


# The order of "simple" (lesson section 7): by the complexity of the model, not by its score. In a real project, write it BEFORE you look at the results.
SIMPLE_FIRST = ["linear regression, cut at 0.5", "logistic regression, L2", "logistic regression, L1", "LDA", "QDA (reg_param 0.9)",
                "Gaussian naive Bayes", "SVM, linear", "KNN, k = 5", "decision tree, depth 6", "SVM, RBF (C 10, gamma 0.01)",
                "random forest", "extra trees", "AdaBoost", "gradient boosting (scikit-learn)", "HistGradientBoosting", "LightGBM",
                "XGBoost", "CatBoost", "hard voting: SVM + extra trees + LightGBM", "soft voting: SVM + extra trees + LightGBM",
                "stacking: the same three + logistic"]
