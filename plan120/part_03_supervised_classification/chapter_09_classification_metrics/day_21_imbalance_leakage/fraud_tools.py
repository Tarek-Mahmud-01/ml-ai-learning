"""Shared code of Day 21: the made-up payments table, the churn table, and the Day 1 split.

The lesson, the pictures and the practice tests all use these rows, so the numbers agree.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def split_rows(n, seed=42):
    """The Day 1 split: (train, validation, test) row numbers, 70 / 15 / 15."""
    order = np.random.default_rng(seed).permutation(n)
    a = int(0.70 * n)
    b = a + int(0.15 * n)
    return order[:a], order[a:b], order[b:]


def _split(table, target):
    X = table.drop(columns=target)
    y = table[target].to_numpy()
    train, val, _ = split_rows(len(y))
    return X.to_numpy(float)[train], y[train], X.to_numpy(float)[val], y[val], list(X.columns)


def payments_split():
    """Made-up payments (1 = fraud). Return X_train, y_train, X_val, y_val and the column names.

    The test rows are not returned.
    """
    return _split(pd.read_csv(HERE / "datasets" / "payments_sim.csv"), "fraud")


def churn_split():
    """Real churn table (1 = the customer left). Return X_train, y_train, X_val, y_val and the column names.

    The test rows are not returned.
    """
    return _split(pd.read_csv(HERE / "datasets" / "churn.csv"), "churn")


def on_a_segment(p, X_min, k):
    """True if the 2-D point p lies on a line between some point of X_min and one of its k nearest neighbours.

    It is the test of lesson section 3: every new SMOTE point must pass it.
    """
    for a in range(len(X_min)):
        d = np.linalg.norm(X_min - X_min[a], axis=1)
        for b in np.argsort(d)[1:k + 1]:
            u, v = X_min[b] - X_min[a], p - X_min[a]
            if abs(u[0] * v[1] - u[1] * v[0]) < 1e-9 and -1e-9 <= v @ u <= u @ u + 1e-9:
                return True
    return False


def ladder(split, miss_cost, nobody_name, max_iter=2000):
    """Print the improve ladder V0 to V4 of lesson section 6 for one table.

    split: payments_split or churn_split. miss_cost: the made-up cost of a missed positive (a false alarm costs 1).
    """
    from imblearn.combine import SMOTETomek
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                                 precision_score, recall_score)
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler

    X, y, X_val, y_val, names = split()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    logistic = lambda **options: LogisticRegression(max_iter=max_iter, **options)
    plain = make_pipeline(StandardScaler(), logistic())
    weighted = make_pipeline(StandardScaler(), logistic(class_weight="balanced"))
    smote = make_pipeline(StandardScaler(), SMOTE(random_state=0), logistic())
    smote_tomek = make_pipeline(StandardScaler(), SMOTETomek(random_state=0), logistic())

    def best_cut(truth, score):
        p, r, cuts = precision_recall_curve(truth, score)
        return cuts[np.nanargmax(2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1]))]

    rows = [(nobody_name, None, 0.5), ("V1 logistic regression", plain, 0.5), ("V2 + class weights", weighted, 0.5),
            ("V3 + SMOTE inside CV", smote, 0.5), ("V3b + SMOTE-Tomek inside CV", smote_tomek, 0.5),
            ("V4 V1 + tuned cut", plain, None)]
    print(f"                              cut |  CV: F1 PR-AUC | validation: recall precision    F1 PR-AUC | cost {miss_cost}:1")
    for name, model, cut in rows:
        if model is None:
            s_cv, s_val = np.zeros(len(y)), np.zeros(len(y_val))
        else:
            s_cv = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
            s_val = model.fit(X, y).predict_proba(X_val)[:, 1]
        t = best_cut(y, s_cv) if cut is None else cut
        p_cv, p_val = (s_cv >= t).astype(int), (s_val >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, p_val).ravel()
        print(f"{name:28s} {t:5.3f} | {f1_score(y, p_cv):6.3f} {average_precision_score(y, s_cv):6.3f} | "
              f"{recall_score(y_val, p_val):17.3f} {precision_score(y_val, p_val, zero_division=0):9.3f} "
              f"{f1_score(y_val, p_val):5.3f} {average_precision_score(y_val, s_val):6.3f} | {miss_cost * fn + fp:9d}")


def spam_rare_split(share=0.05, seed=0):
    """Spambase with most spam e-mails removed, so that only about `share` of the rows are spam (1 = spam).

    This is for practice: the real share is 39%. The exact duplicate rows are removed first, then the
    spam rows are thinned at random (fixed seed), then the Day 1 split is made. No test rows are returned.
    """
    table = pd.read_csv(HERE / "datasets" / "spambase.csv").drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    n_ham = int((table["spam"] == 0).sum())
    n_keep = int(round(n_ham * share / (1 - share)))
    spam_rows = table.index[table["spam"] == 1].to_numpy()
    keep = np.sort(np.r_[table.index[table["spam"] == 0].to_numpy(), rng.choice(spam_rows, n_keep, replace=False)])
    return _split(table.loc[keep].reset_index(drop=True), "spam")
