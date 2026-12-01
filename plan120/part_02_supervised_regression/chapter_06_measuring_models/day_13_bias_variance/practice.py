"""Day 13 practice: validation curves, learning curves, bias and variance.

How to work:
  1. Write ONE function at a time (start with fit_polynomial).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_06_measuring_models/day_13_bias_variance -k test_fit_polynomial

Do not call np.polyfit, np.polynomial, validation_curve or learning_curve here.
That is the practice. np.vander and np.linalg.lstsq are allowed.

In these functions, "RMSE" means: square the errors, take the mean, take the square root.
"""

import numpy as np


def fit_polynomial(x, y, degree):
    """Return the least-squares weights [w0, w1, ..., w_degree] (lowest power first).

    x and y are 1-D arrays. x is already on a small scale (about -1 to 1).
    Hint: build the columns with np.vander(x, degree + 1, increasing=True),
    then use np.linalg.lstsq(columns, y, rcond=None)[0].
    """
    raise NotImplementedError("TODO: write fit_polynomial")


def predict_polynomial(weights, x):
    """Return w0 + w1*x + w2*x**2 + ... for every value in x.

    Hint: the degree is len(weights) - 1. Build the same columns, then use @.
    """
    raise NotImplementedError("TODO: write predict_polynomial")


def validation_curve_rmse(x_train, y_train, x_val, y_val, degrees):
    """For each degree: fit on training rows, then measure RMSE on both sets.

    Return two lists of numbers: (train_rmse, val_rmse), in the order of `degrees`.
    Hint: use your two functions above inside a for loop.
    """
    raise NotImplementedError("TODO: write validation_curve_rmse")


def learning_curve_rmse(model, X_train, y_train, X_val, y_val, sizes):
    """For each size n: fit `model` on the FIRST n training rows.

    Measure RMSE on those same n rows, and on all validation rows.
    Return two lists: (train_rmse, val_rmse), in the order of `sizes`.
    `model` is any scikit-learn model: use model.fit(...) and model.predict(...).
    Hint: X_train[:n] gives the first n rows.
    """
    raise NotImplementedError("TODO: write learning_curve_rmse")


def bias_variance(predictions, true_values):
    """Return (bias_squared, variance), each averaged over the points.

    predictions: 2-D array. One ROW for each training set, one COLUMN for each point.
    true_values: 1-D array with the true f(x) for each point.
    Steps: the mean prediction of each column (axis=0); bias squared =
    (mean prediction - truth) ** 2; variance = the spread of each column around
    its mean (divide by the number of rows, which is np.var's default).
    """
    raise NotImplementedError("TODO: write bias_variance")


def diagnose(train_error, val_error, target_error, allowed_gap):
    """Return one of: "high bias", "high variance", "both", "good fit".

    High bias     : the training error is greater than target_error.
    High variance : the gap (val_error - train_error) is greater than allowed_gap.
    "both" when both are true. "good fit" when neither is true.
    """
    raise NotImplementedError("TODO: write diagnose")
