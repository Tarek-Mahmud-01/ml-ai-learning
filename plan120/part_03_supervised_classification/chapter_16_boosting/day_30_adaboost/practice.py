"""Day 30 practice: the pieces of AdaBoost with decision stumps.

How to work:
  1. Write ONE function at a time (start with stump_vote: it is one line).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_16_boosting/day_30_adaboost -k test_stump_vote

Do not call AdaBoostClassifier or DecisionTreeClassifier here. That is the practice. NumPy is allowed.
In this file the classes are -1 and +1, and a stump is (cut, polarity): it says `polarity` when x > cut
and `-polarity` otherwise.
"""

import numpy as np


def stump_vote(error):
    """The vote alpha of a stump with the weighted error `error` (lesson section 3): 0.5 * ln((1 - error) / error).

    Keep the error inside 1e-10 .. 1 - 1e-10 first, so that an error of exactly 0 or 1 does not give infinity.
    """
    raise NotImplementedError("TODO: write stump_vote")


def weighted_error(w, y, pred):
    """The weighted error: the total weight of the rows where pred != y, divided by the total weight."""
    raise NotImplementedError("TODO: write weighted_error")


def update_weights(w, y, pred, alpha):
    """The new weights after one round: w * exp(-alpha * y * pred), then divided by their sum (lesson section 2).

    Return a new array. Do not change w.
    """
    raise NotImplementedError("TODO: write update_weights")


def best_stump(x, y, w):
    """The best stump for ONE column x with the weights w. Return (cut, polarity, error).

    Try every cut halfway between two neighbouring DIFFERENT values of x (sorted), and both polarities
    (+1 and -1). The error is the weighted error (use weighted_error). The smallest error wins.
    On a tie, the smaller cut wins, and for the same cut, polarity +1 wins. Errors that differ by less than
    1e-9 count as a tie (two long sums of decimal numbers are often not exactly equal).
    """
    raise NotImplementedError("TODO: write best_stump")


def adaboost_fit(X, y, rounds):
    """AdaBoost with stumps. X is a 2-D array, y holds -1 and +1. Start with weights 1/n.

    In each round: use best_stump on EVERY column and take the column with the smallest error (the first column
    wins a tie, with the same 1e-9 rule); compute its vote with stump_vote; update the weights with update_weights.
    Return a list with one tuple (column, cut, polarity, alpha) for each round.
    """
    raise NotImplementedError("TODO: write adaboost_fit")


def adaboost_predict(model, X):
    """The class of each row: the sign of the sum of alpha * (the stump answer). A sum of 0 or more gives +1."""
    raise NotImplementedError("TODO: write adaboost_predict")


def training_error_bound(errors):
    """The upper bound of the training error after the rounds with these weighted errors (lesson section 3):
    the product of Z = 2 * sqrt(error * (1 - error)) over the rounds."""
    raise NotImplementedError("TODO: write training_error_bound")
