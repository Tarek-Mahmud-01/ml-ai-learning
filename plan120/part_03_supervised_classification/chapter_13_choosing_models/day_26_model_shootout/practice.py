"""Day 26 practice: the tools of a fair shoot-out, and a small prediction API.

How to work:
  1. Write ONE function at a time (start with cv_summary).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_13_choosing_models/day_26_model_shootout -k test_cv_summary

Do not call StratifiedKFold, f1_score or cross_val_score inside your functions.
That is the practice. np.random.default_rng, np.mean, np.std and np.sqrt are allowed.
For create_app, FastAPI and HTTPException are allowed (lesson section 12).
"""

import numpy as np
from fastapi import FastAPI, HTTPException


def stratified_folds(y, k, seed=42):
    """Return an integer array with the fold number (0 to k - 1) of every row.

    For each class, in sorted order: shuffle the row numbers of that class with
    rng.permutation, then deal them like cards: fold = 0, 1, ..., k-1, 0, 1, ...
    Use ONE generator, rng = np.random.default_rng(seed), for all classes.
    Hint: lesson section 3 has this code. fold[rows] = np.arange(len(rows)) % k
    """
    raise NotImplementedError("TODO: write stratified_folds")


def cv_summary(scores):
    """Return (mean, std) of the fold scores. The std divides by K, not by K - 1.

    Hint: np.mean(scores) and np.std(scores). Return two plain numbers.
    """
    raise NotImplementedError("TODO: write cv_summary")


def macro_f1(y_true, y_pred):
    """Macro-F1: the F1 of every class in turn, then the plain average.

    For one class, treat it as the positive class:
        F1 = 2*TP / (2*TP + FP + FN)
    Take the classes from np.unique(y_true). If a class has 2*TP + FP + FN = 0, its F1 is 0.
    """
    raise NotImplementedError("TODO: write macro_f1")


def one_se_choice(names, fold_scores):
    """Pick a model with the one-standard-error rule (lesson section 8).

    names:       model names, ordered from the SIMPLEST to the most complex.
    fold_scores: one list of fold scores per model, in the same order.
    Steps: find the model with the best mean. Its standard error is
    std(scores, ddof=1) / sqrt(K). The line is best mean - that standard error.
    Return the FIRST name in `names` whose mean is on or above the line.
    """
    raise NotImplementedError("TODO: write one_se_choice")


def row_problem(row, columns):
    """Return a short text that says what is wrong with ONE row (a dict), or None.

    A row is good only if all of these are true:
      - every name in `columns` is a key of the row
      - every value is a real number: an int or a float, NOT True/False, NOT None, NOT text
      - every value is finite (not NaN, not infinity)
      - every value is >= 0, and a column whose name starts with "word_freq_" or
        "char_freq_" is also <= 100 (they are percentages)
    Hint: isinstance(value, bool) must be checked first, because True counts as 1.
    """
    raise NotImplementedError("TODO: write row_problem")


def create_app(model, columns):
    """Return a FastAPI app with POST /predict for a fitted two-class model.

    Request:  {"rows": [ {column: value, ...}, ... ]}
    Answer:   {"spam_probability": [p, ...]}  with p = model.predict_proba(...)[:, 1],
              rounded to 4 decimals, one number per row.
    Answer 422 (raise HTTPException(422, "...")) when `rows` is empty, or when
    row_problem finds a problem in ANY row. Check every row BEFORE the model sees anything.
    Hint: build the table with np.array([[row[c] for c in columns] for row in rows], dtype=float).
    """
    raise NotImplementedError("TODO: write create_app")
