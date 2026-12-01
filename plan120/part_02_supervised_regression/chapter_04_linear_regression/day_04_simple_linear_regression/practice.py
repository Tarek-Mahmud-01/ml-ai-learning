"""Day 4 practice: simple linear regression from scratch.

How to work:
  1. Write ONE function at a time (start with fit_line).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_04_linear_regression/day_04_simple_linear_regression -k test_fit_line

Do not use sklearn, np.polyfit or stats.linregress here. That is the practice.
"""

import numpy as np
import pandas as pd


def fit_line(x, y):
    """Return (w, b) of the least-squares line y = w*x + b, using the closed form formula.

    If all x values are the same, raise ValueError.
    Hint: x = np.asarray(x, dtype=float); dx = x - x.mean(); then use np.sum.
    """
    raise NotImplementedError("TODO: write fit_line")


def predict(x, w, b):
    """Return the predictions w*x + b as a NumPy array. x may be a plain list.

    Hint: turn x into an array first, with np.asarray.
    """
    raise NotImplementedError("TODO: write predict")


def residuals(y_true, y_pred):
    """Return actual minus predicted, one value for each row, as a NumPy array.

    Hint: the order of the subtraction matters.
    """
    raise NotImplementedError("TODO: write residuals")


def sum_squared_errors(x, y, w, b):
    """Return the SSE of the line y = w*x + b: the sum of the squared residuals.

    Hint: use your predict and residuals functions.
    """
    raise NotImplementedError("TODO: write sum_squared_errors")


def smallest_sse_from_r(x, y):
    """Return the SSE of the BEST line without fitting any line: Syy * (1 - r*r).

    Syy is the sum of (y - mean of y) squared (lesson section 5).
    Hint: np.corrcoef(x, y)[0, 1] is allowed here.
    """
    raise NotImplementedError("TODO: write smallest_sse_from_r")


def best_feature(table, target):
    """Return the name of the column with the largest |r| with the target column.

    table is a pandas DataFrame that holds TRAINING rows only. target is a column name.
    Hint: table.corr()[target].drop(target), then .abs() and .idxmax().
    """
    raise NotImplementedError("TODO: write best_feature")
