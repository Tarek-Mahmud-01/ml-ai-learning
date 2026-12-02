"""Day 22 practice: costs, thresholds and calibration from scratch.

How to work:
  1. Write ONE function at a time (start with expected_cost).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_22_thresholds_calibration -k test_expected_cost

Use only NumPy. Do not call sklearn here. That is the practice.
In all functions, y_true holds 0 and 1, and class 1 is the POSITIVE class.
"""

import numpy as np


def expected_cost(y_true, y_pred, cost_fp, cost_fn):
    """Total cost of the mistakes: cost_fp * (number of FP) + cost_fn * (number of FN).

    A correct answer (TP or TN) costs 0. Return a plain float.
    Hint: np.sum((y_true == 0) & (y_pred == 1)) counts the false positives.
    """
    raise NotImplementedError("TODO: write expected_cost")


def cost_threshold(cost_fp, cost_fn):
    """The threshold that minimizes the expected cost for CALIBRATED probabilities.

    Say "positive" when p * cost_fn >= (1 - p) * cost_fp. Solve this for p
    and return the threshold p* as a float.
    """
    raise NotImplementedError("TODO: write cost_threshold")


def best_threshold(y_true, scores, cost_fp, cost_fn):
    """Try many thresholds and return (threshold, cost) with the LOWEST cost.

    The candidates are every distinct score value, and np.inf (which means
    "nobody is positive"). A row is called positive when score >= threshold.
    If several thresholds have the same lowest cost, return the HIGHEST one.
    Return (float, float).
    Hint: np.unique(np.r_[scores, np.inf]) gives the candidates, sorted.
    """
    raise NotImplementedError("TODO: write best_threshold")


def brier_score(y_true, p):
    """The Brier score: the mean of (p - y) squared. Return a float. Lower is better."""
    raise NotImplementedError("TODO: write brier_score")


def calibration_table(y_true, p, n_bins=10):
    """Return (mean_predicted, fraction_positive, counts) for the bins that are not empty.

    Cut [0, 1] into n_bins bins of EQUAL width. A probability exactly on an edge
    belongs to the upper bin, and p = 1.0 belongs to the last bin.
    For each bin: the mean of p, the share of y_true equal to 1, and the number of rows.
    Return three NumPy arrays, from the lowest bin to the highest.
    Hint: np.digitize(p, edges[1:-1]) gives the bin number of each row,
    with edges = np.linspace(0, 1, n_bins + 1).
    """
    raise NotImplementedError("TODO: write calibration_table")


def expected_calibration_error(y_true, p, n_bins=10):
    """The sum over the bins of (rows in bin / all rows) * |mean predicted - share positive|.

    Use the same bins as calibration_table. Return a float. 0 means perfectly calibrated bins.
    """
    raise NotImplementedError("TODO: write expected_calibration_error")
