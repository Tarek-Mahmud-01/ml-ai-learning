"""Day 8 practice: regression inference from scratch.

How to work:
  1. Write ONE function at a time (start with standard_errors).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_04_linear_regression/day_08_assumptions_p_values -k test_standard_errors

NumPy is allowed, including np.linalg. From SciPy you may use only
stats.t, stats.f and stats.chi2 (for areas under the curves).
Do not use statsmodels, variance_inflation_factor or chi2_contingency here.
"""

import numpy as np
from scipy import stats


def standard_errors(X1, y, w):
    """Standard error of each weight. X1 already has the column of 1s.

    s2 = RSS / (n - k), where k is the number of columns of X1 (here k = p + 1).
    SE = sqrt(s2 * diagonal of inverse(X1.T X1)). Return an array.
    Hint: np.diag, np.linalg.inv, np.sqrt.
    """
    raise NotImplementedError("TODO: write standard_errors")


def t_and_p(weights, errors, df):
    """Return two arrays: the t statistics and the two-sided p-values.

    Hint: stats.t.sf(x, df) is the area to the RIGHT of x. Use np.abs.
    """
    raise NotImplementedError("TODO: write t_and_p")


def confidence_interval(weight, error, df, level=0.95):
    """Return (low, high) for one weight.

    Hint: for level 0.95 you need the point with 97.5% below it:
    stats.t.ppf(1 - (1 - level) / 2, df).
    """
    raise NotImplementedError("TODO: write confidence_interval")


def f_test(y, y_pred, p):
    """Whole-model F-test of a model with p features and an intercept.

    Return (F, p_value). n is the number of rows.
    Hint: RSS, SST, then lesson section 5. stats.f.sf(F, p, n - p - 1).
    """
    raise NotImplementedError("TODO: write f_test")


def vif(X):
    """VIF of every column of X (X has NO column of 1s). Return an array.

    For column j: predict it from the OTHER columns plus an intercept,
    compute that R squared, then 1 / (1 - R squared).
    Hint: np.delete(X, j, axis=1) and np.linalg.lstsq.
    """
    raise NotImplementedError("TODO: write vif")


def durbin_watson(residuals):
    """Sum of squared differences of neighbours / sum of squared residuals.

    Hint: np.diff gives e[t] - e[t-1].
    """
    raise NotImplementedError("TODO: write durbin_watson")


def chi_square(observed):
    """Chi-square statistic and expected counts for a 2-D table of counts.

    expected[i][j] = row total i * column total j / total.
    statistic = sum of (observed - expected)^2 / expected. No correction.
    Return (statistic, expected).
    Hint: np.outer, table.sum(axis=1), table.sum(axis=0).
    """
    raise NotImplementedError("TODO: write chi_square")
