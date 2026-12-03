"""Day 32 practice: the pieces that XGBoost, LightGBM and CatBoost add.

How to work:
  1. Write ONE function at a time (start with leaf_weight: it is one line).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_16_boosting/day_32_xgboost_lightgbm_catboost -k test_leaf_weight

Do not call xgboost, lightgbm or catboost inside your functions. That is the practice.
NumPy is allowed everywhere.
"""

import numpy as np


def gradients_hessians(y, F, loss="squared"):
    """The first and second derivative of the loss for each row. Return (g, h), two arrays.

      "squared":  g = F - y            h = 1   (one for every row)
      "logistic": g = p - y            h = p * (1 - p), with p = 1 / (1 + exp(-F))
    y and F are arrays with one number for each row. For "logistic", F is a log-odds score, y is 0 or 1.
    Raise ValueError for any other loss name.
    """
    raise NotImplementedError("TODO: write gradients_hessians")


def leaf_weight(g, h, reg_lambda=1.0):
    """The best value of one leaf: -G / (H + lambda).

    g and h hold the first and second derivatives of the rows in the leaf. G and H are their sums.
    """
    raise NotImplementedError("TODO: write leaf_weight")


def split_gain(g_left, h_left, g_right, h_right, reg_lambda=1.0, gamma=0.0):
    """The gain of one question (lesson section 2), with the one-half and the gamma:

        1/2 * [ G_L^2/(H_L + lambda) + G_R^2/(H_R + lambda) - (G_L + G_R)^2/(H_L + H_R + lambda) ] - gamma

    The four inputs are arrays with the g and h of the rows that go left and right.
    Note: XGBoost prints the bracket WITHOUT the one-half, so its number is twice as big.
    """
    raise NotImplementedError("TODO: write split_gain")


def best_cut(x, g, h, reg_lambda=1.0, gamma=0.0):
    """The best question 'x <= cut' for ONE column x. Return (cut, gain), or None if no gain is above 0.

    Try the midpoint between each two neighbouring DIFFERENT values of x. Use split_gain for the score.
    The first best cut wins a tie. Hint: np.unique(x) gives the sorted different values.
    """
    raise NotImplementedError("TODO: write best_cut")


def quantile_bins(x, n_bins):
    """The bin of each value, as a whole number 0, 1, 2, ... (lesson section 5).

    The cut points are the quantiles of x at 1/n_bins, 2/n_bins, ..., (n_bins - 1)/n_bins
    (np.quantile), with repeated cut points removed (np.unique).
    The bin of a value is the number of cut points that are SMALLER than the value.
    Hint: np.searchsorted(cuts, x, side="left").
    """
    raise NotImplementedError("TODO: write quantile_bins")


def ordered_target_statistic(values, targets, prior=0.5, weight=1.0):
    """CatBoost's idea (lesson section 6). Return a list with one number for each row, in the given order.

    For row i, look only at the EARLIER rows that have the same value as row i:
        (sum of their targets + weight * prior) / (their number + weight)
    The first row of each value gets exactly the prior.
    """
    raise NotImplementedError("TODO: write ordered_target_statistic")
