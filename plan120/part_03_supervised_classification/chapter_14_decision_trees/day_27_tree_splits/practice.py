"""Day 27 practice: how a tree chooses a split.

How to work:
  1. Write ONE function at a time (start with gini).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_14_decision_trees/day_27_tree_splits -k test_gini

Do not call DecisionTreeClassifier, DecisionTreeRegressor or tree_tools here.
That is the practice. np.unique, np.log2, np.sum, np.mean and np.argsort are allowed.
"""

import numpy as np


def gini(labels):
    """Gini impurity of a group: 1 - sum of (share of each class) squared.

    labels: a list or array of class labels (numbers or text).
    Hint: _, counts = np.unique(labels, return_counts=True); p = counts / counts.sum()
    """
    raise NotImplementedError("TODO: write gini")


def entropy(labels):
    """Entropy of a group in bits: - sum of p * log2(p).

    A pure group has entropy 0. Hint: the same p as in gini, and np.log2.
    """
    raise NotImplementedError("TODO: write entropy")


def information_gain(parent, groups, kind="entropy"):
    """Impurity of the parent minus the weighted average impurity of the groups.

    parent: the labels of all rows. groups: a list of label lists (the children).
    kind: "entropy" or "gini". The weight of a group is len(group) / (rows in all groups).
    Use your gini and entropy functions.
    """
    raise NotImplementedError("TODO: write information_gain")


def gain_ratio(parent, groups):
    """Information gain (with entropy) divided by the split information.

    split information = - sum of share * log2(share), where share = len(group) / (rows in all groups).
    """
    raise NotImplementedError("TODO: write gain_ratio")


def best_threshold(x, y, kind="gini"):
    """Best question "x <= cut?" for ONE numeric column. Return (cut, gain).

    Sort x (carry y along). The candidate cuts are the midpoints between neighbouring
    DIFFERENT values. Use information_gain with kind "gini" or "entropy" on [y_left, y_right].
    The first cut with the highest gain wins. If no cut gives a gain above 0 (for example,
    all x are equal), return (None, 0.0).
    """
    raise NotImplementedError("TODO: write best_threshold")


def variance_reduction(parent, groups):
    """Regression trees: variance of the parent minus the weighted variance of the groups.

    Variance here divides by n (np.var with its default), as a regression tree does.
    parent: all target values. groups: a list of target lists.
    """
    raise NotImplementedError("TODO: write variance_reduction")


def best_split(X, y, kind="gini"):
    """Best question over ALL columns of a 2-D array X. Return (column index, cut, gain).

    Use best_threshold on each column. The first column with the highest gain wins.
    """
    raise NotImplementedError("TODO: write best_split")
