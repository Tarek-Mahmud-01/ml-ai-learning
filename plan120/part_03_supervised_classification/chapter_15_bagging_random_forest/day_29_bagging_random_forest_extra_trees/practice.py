"""Day 29 practice: the numbers and the pieces of bagging, OOB, permutation importance and Extra Trees.

How to work:
  1. Write ONE function at a time (start with variance_of_average: it is one line).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_15_bagging_random_forest/day_29_bagging_random_forest_extra_trees -k test_variance

Do not call RandomForestClassifier, BaggingClassifier, ExtraTreesClassifier or permutation_importance here.
That is the practice. NumPy is allowed.
"""

import numpy as np


def variance_of_average(sigma2, rho, n_trees):
    """Variance of the average of n_trees predictions (lesson section 2).

    Each prediction has variance sigma2, and any two have correlation rho:
    rho * sigma2 + (1 - rho) * sigma2 / n_trees.
    """
    raise NotImplementedError("TODO: write variance_of_average")


def expected_unique_share(n):
    """The expected share of DIFFERENT rows in a bootstrap sample of n rows drawn from n rows.

    One row is missed by all n draws with probability (1 - 1/n) ** n. Return 1 minus that.
    For n = 5 it is 0.6723; when n is very large it goes to 0.632.
    """
    raise NotImplementedError("TODO: write expected_unique_share")


def bootstrap_rows(n, seed=0):
    """A bootstrap sample: n row numbers drawn WITH replacement from 0, 1, ..., n - 1.

    Use rng = np.random.default_rng(seed). Return a NumPy array of n whole numbers.
    The same seed must give the same rows.
    """
    raise NotImplementedError("TODO: write bootstrap_rows")


def forest_vote(tree_predictions):
    """The class chosen by a forest, for each row.

    tree_predictions: a 2-D array with one row for each tree and one column for each data row.
    Every value is 0 or 1. Return a 1-D array with the class of each data row: 1 if MORE than half
    of the trees say 1, otherwise 0 (a tie goes to class 0).
    """
    raise NotImplementedError("TODO: write forest_vote")


def oob_accuracy(tree_predictions, rows_used, y):
    """The out-of-bag accuracy of a forest (lesson section 6).

    tree_predictions: a 2-D array (one row for each tree, one column for each training row) with the 0/1
    prediction of every tree for every training row.
    rows_used: a list with one array for each tree: the row numbers that were in the bootstrap sample of that tree.
    y: the true classes of the training rows.
    For each training row, only the trees that did NOT use the row may vote (use your forest_vote rule:
    class 1 only if more than half of those trees say 1).
    A row that every tree used is ignored. Return the share of the other rows that are right.
    """
    raise NotImplementedError("TODO: write oob_accuracy")


def permutation_drop(predict, X, y, column, n_repeats=5, seed=0):
    """Permutation importance of one column (lesson section 8).

    predict: a function that takes a 2-D array and returns the predicted classes.
    First measure the accuracy on X. Then, n_repeats times, shuffle ONLY the given column (use
    rng = np.random.default_rng(seed) and rng.permutation on that column of a COPY of X), and measure the
    accuracy again. Return the accuracy on X minus the mean accuracy of the shuffled versions.
    X must not be changed.
    """
    raise NotImplementedError("TODO: write permutation_drop")


def extra_split(X, y, rng):
    """The question of an Extra Tree for a 2-class node (lesson section 9). Return (column, cut, gain) or None.

    For each column j = 0, 1, 2, ... in order: let lo and hi be the smallest and the biggest value of the column.
    If lo == hi, skip the column (draw nothing). Otherwise draw ONE cut with rng.uniform(lo, hi).
    Rows with a value <= cut go left. If a side is empty, skip the column.
    The Gini gain of the cut is gini(parent) - (n_left * gini(left) + n_right * gini(right)) / n,
    with gini = 1 - sum of the squared class shares. Return the column and cut with the biggest gain
    (the first one wins a tie). If no column was usable, return None.
    """
    raise NotImplementedError("TODO: write extra_split")
