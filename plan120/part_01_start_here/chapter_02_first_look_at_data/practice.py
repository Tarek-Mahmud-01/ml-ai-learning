"""Day 2 practice: basic statistics from scratch.

How to work:
  1. Write ONE function at a time (start with mean).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_01_start_here/chapter_02_first_look_at_data -k test_mean

Use NumPy basics: np.asarray, np.sum, np.sort, np.sqrt, np.abs, np.percentile, len.
Do not call np.mean, np.median, np.var or np.std here. That is the practice.
"""

import numpy as np


def mean(x):
    """Add all values, then divide by how many.

    Hint: np.sum(x) and len(x).
    """
    raise NotImplementedError("TODO: write mean")


def median(x):
    """The middle value after sorting.

    Even count: the average of the two middle values.
    Hint: s = np.sort(x); n = len(s); middle = n // 2; n % 2 tells odd or even.
    """
    raise NotImplementedError("TODO: write median")


def variance(x, ddof=1):
    """Sum of (x - mean) squared, divided by (n - ddof).

    Hint: use your mean function.
    """
    raise NotImplementedError("TODO: write variance")


def std(x, ddof=1):
    """Square root of the variance.

    Hint: the same idea as rmse on Day 1.
    """
    raise NotImplementedError("TODO: write std")


def iqr(x):
    """Q3 minus Q1.

    Hint: np.percentile(x, 25) gives Q1.
    """
    raise NotImplementedError("TODO: write iqr")


def z_scores(x):
    """(x - mean) / sample std, for every value. Return an array."""
    raise NotImplementedError("TODO: write z_scores")


def iqr_outliers(x, k=1.5):
    """Return a True/False array: True when a value is outside the IQR limits.

    Hint: (x < low) | (x > high)
    """
    raise NotImplementedError("TODO: write iqr_outliers")


def missing_percent(values):
    """Percentage of missing values (NaN) in a list or array of numbers.

    Hint: np.isnan(array) gives True for a missing value.
    """
    raise NotImplementedError("TODO: write missing_percent")
