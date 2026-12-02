"""Day 17 practice: odds, log-odds and the sigmoid from scratch.

How to work:
  1. Write ONE function at a time (start with odds).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_17_odds_sigmoid -k test_odds

Use NumPy only. Do not use scipy or scikit-learn here. The tests use them to check your answers.
In particular, do not call scipy.special.expit or logit: writing them is the practice.
All functions must work with a single number and with a NumPy array.
"""

import numpy as np


def odds(p):
    """Return the odds of a probability p: p / (1 - p).

    Hint: lesson section 3. odds(0.75) is 3.0.
    """
    raise NotImplementedError("TODO: write odds")


def log_odds(p):
    """Return the natural log of the odds (the logit).

    Hint: use your odds function and np.log. log_odds(0.5) is 0.
    """
    raise NotImplementedError("TODO: write log_odds")


def sigmoid(z):
    """Return 1 / (1 + e^(-z)) without an overflow warning, even for z = 1000 or z = -1000.

    Hint: np.exp(1000.0) is too large for the computer. Use np.exp(-np.abs(z)), which is never above 1.
    For z >= 0 the answer is 1 / (1 + e^(-z)). For z < 0 it is e^z / (1 + e^z) (lesson section 5).
    np.where chooses between two arrays.
    """
    raise NotImplementedError("TODO: write sigmoid")


def predict_proba(X, w, b):
    """Return the probability of the positive class for every row of X.

    X has one row for each example and one column for each feature. w has one weight for each feature.
    First the score z = X @ w + b, then the sigmoid. Return a 1-D array.
    Hint: use your own sigmoid.
    """
    raise NotImplementedError("TODO: write predict_proba")


def predict_label(X, w, b, limit=0.5):
    """Return 1 where the probability is at least `limit`, and 0 elsewhere. Return integers.

    Hint: use your predict_proba, then compare, then .astype(int). A probability of exactly 0.5 gives 1.
    """
    raise NotImplementedError("TODO: write predict_label")


def odds_ratio(w):
    """Return e^w: the number that the odds are multiplied by when a feature rises by one unit.

    w can be one number or an array of weights. Hint: np.exp.
    """
    raise NotImplementedError("TODO: write odds_ratio")


def boundary_x2(x1, w, b):
    """Return the value of the second feature on the decision boundary, for a given first feature x1.

    The boundary is where the score is zero: w[0] * x1 + w[1] * x2 + b = 0. Solve it for x2.
    x1 can be one number or an array. w has two weights. Hint: lesson section 7.
    """
    raise NotImplementedError("TODO: write boundary_x2")


def baseline_accuracy(y_fit, y_check):
    """Accuracy of always answering the most common class of y_fit, measured on y_check.

    If both classes are equally common in y_fit, answer 1. Labels are 0 and 1.
    Hint: the share of ones in y_fit decides the answer; then compare with y_check.
    """
    raise NotImplementedError("TODO: write baseline_accuracy")
