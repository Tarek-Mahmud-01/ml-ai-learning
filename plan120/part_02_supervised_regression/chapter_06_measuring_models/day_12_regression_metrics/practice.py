"""Day 12 practice: regression metrics from scratch.

How to work:
  1. Write ONE function at a time (start with mae).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_06_measuring_models/day_12_regression_metrics -k test_mae

y_true and y_pred are lists or arrays of the same length.
Do not use sklearn.metrics or statsmodels here. That is the practice. NumPy is allowed.
Every function returns ONE number.
"""

import numpy as np


def mae(y_true, y_pred):
    """Mean absolute error.

    Hint: error = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float).
    """
    raise NotImplementedError("TODO: write mae")


def rmse(y_true, y_pred):
    """Root mean squared error: the square root of the mean of the squared errors.

    Hint: np.sqrt and np.mean.
    """
    raise NotImplementedError("TODO: write rmse")


def r_squared(y_true, y_pred):
    """1 - RSS / SST. SST uses the mean of y_true.

    Hint: RSS = sum of squared errors. SST = sum of squared distances from the mean of y_true.
    """
    raise NotImplementedError("TODO: write r_squared")


def adjusted_r_squared(y_true, y_pred, n_features):
    """1 - (1 - R2) * (n - 1) / (n - p - 1), where p is n_features.

    Raise ValueError if n - p - 1 is 0 or less.
    Hint: use your r_squared function.
    """
    raise NotImplementedError("TODO: write adjusted_r_squared")


def residual_standard_error(y_true, y_pred, n_features):
    """sqrt(RSS / (n - p - 1)), where p is n_features.

    Hint: the same degrees of freedom as in adjusted R2.
    """
    raise NotImplementedError("TODO: write residual_standard_error")


def mape(y_true, y_pred):
    """Mean absolute percentage error, in PERCENT (10.0 means 10 %).

    Raise ValueError if any true value is 0, because the percent is not defined.
    Hint: np.any(y_true == 0).
    """
    raise NotImplementedError("TODO: write mape")


def wape(y_true, y_pred):
    """100 * (sum of |errors|) / (sum of |true values|), in percent.

    Hint: np.abs and np.sum.
    """
    raise NotImplementedError("TODO: write wape")


def asymmetric_cost(y_true, y_pred, under_cost, over_cost):
    """The average cost per row.

    If the prediction is too LOW, each missing unit costs under_cost.
    If the prediction is too HIGH, each extra unit costs over_cost.
    Hint: np.where(error > 0, under_cost * error, over_cost * (-error)).
    """
    raise NotImplementedError("TODO: write asymmetric_cost")
