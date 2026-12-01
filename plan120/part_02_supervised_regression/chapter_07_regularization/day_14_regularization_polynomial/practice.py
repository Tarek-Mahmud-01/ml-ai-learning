"""Day 14 practice: new features, Ridge, Lasso and ElasticNet from scratch.

How to work:
  1. Write ONE function at a time (start with degree2_features).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_07_regularization/day_14_regularization_polynomial -k test_degree2

Do not use PolynomialFeatures, Ridge, Lasso or ElasticNet here.
That is the practice.
"""

import numpy as np
import pandas as pd


def degree2_features(X):
    """X is a 2-D array (rows x p columns). Return a 2-D array with:

    first the p original columns, then every product x_i * x_j with i <= j,
    in this order: (0,0), (0,1), ..., (0,p-1), (1,1), (1,2), ..., (p-1,p-1).
    Example: one row [2, 3] gives [2, 3, 4, 6, 9].
    Hint: two for loops (j starts at i), a list of columns, np.column_stack.
    """
    raise NotImplementedError("TODO: write degree2_features")


def date_parts(timestamps):
    """timestamps is a list or Series of text such as "2019-03-23 20:21:09".

    Return a DataFrame with these columns, in this order:
    "month" (1-12), "weekday" (0 = Monday), "hour" (0-23), "is_weekend" (1 or 0).
    Hint: s = pd.to_datetime(pd.Series(timestamps)); then s.dt.month,
    s.dt.dayofweek, s.dt.hour.
    """
    raise NotImplementedError("TODO: write date_parts")


def penalized_cost(X, y, w, b, lam, rho):
    """The ElasticNet cost of lesson section 4.

    J = (1 / 2n) * sum of squared errors, where prediction = X @ w + b.
    cost = J + lam * (rho * sum|w| + (1 - rho) * sum(w**2) / 2)
    The intercept b is NOT penalized.
    """
    raise NotImplementedError("TODO: write penalized_cost")


def ridge_fit(X, y, lam):
    """Ridge with the closed form. Return (w, b).

    Steps: centre the columns of X and centre y; solve (Xc.T @ Xc + lam * I) w = Xc.T @ yc;
    b = mean(y) - (column means) @ w.
    Hint: np.linalg.solve and np.eye. It must match sklearn's Ridge(alpha=lam).
    """
    raise NotImplementedError("TODO: write ridge_fit")


def soft_threshold(z, t):
    """Pull z toward 0 by t, and stop at 0: sign(z) * max(|z| - t, 0).

    z may be one number or an array.
    Hint: np.sign, np.abs, np.maximum.
    """
    raise NotImplementedError("TODO: write soft_threshold")


def elastic_net_fit(X, y, lam, rho, passes=3000):
    """Coordinate descent (lesson section 7). Return (w, b).

    You may assume every column of X has mean 0 and mean of squares 1.
    Start with w = zeros and b = mean(y). In every pass, for each column j:
      r = the errors left when column j is taken out of the model
      z = (1/n) * (column j) @ r
      w[j] = soft_threshold(z, lam * rho) / (1 + lam * (1 - rho))
    It must match sklearn's ElasticNet(alpha=lam, l1_ratio=rho).
    """
    raise NotImplementedError("TODO: write elastic_net_fit")
