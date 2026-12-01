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
    return np.sum(x) / len(x)


def median(x):
    """The middle value after sorting.

    Even count: the average of the two middle values.
    Hint: s = np.sort(x); n = len(s); middle = n // 2; n % 2 tells odd or even.
    """
    s = np.sort(x)
    n = len(s)
    middle = n // 2
    if n % 2 == 1:
        return s[middle]
    return (s[middle - 1] + s[middle]) / 2


def variance(x, ddof=1):
    """Sum of (x - mean) squared, divided by (n - ddof).

    Hint: use your mean function.
    """
    values = np.asarray(x)
    differences = values - mean(values)
    return np.sum(differences ** 2) / (len(values) - ddof)


def std(x, ddof=1):
    """Square root of the variance.

    Hint: the same idea as rmse on Day 1.
    """
    return np.sqrt(variance(x, ddof))


def iqr(x):
    """Q3 minus Q1.

    Hint: np.percentile(x, 25) gives Q1.
    """
    q1 = np.percentile(x, 25)
    q3 = np.percentile(x, 75)
    return q3 - q1


def z_scores(x):
    """(x - mean) / sample std, for every value. Return an array."""
    values = np.asarray(x)
    return (values - mean(values)) / std(values)


def iqr_outliers(x, k=1.5):
    """Return a True/False array: True when a value is outside the IQR limits.

    Hint: (x < low) | (x > high)
    """
    values = np.asarray(x)
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    width = q3 - q1
    low = q1 - k * width
    high = q3 + k * width
    return (values < low) | (values > high)


def missing_percent(values):
    """Percentage of missing values (NaN) in a list or array of numbers.

    Hint: np.isnan(array) gives True for a missing value.
    """
    array = np.asarray(values, dtype=float)
    missing = np.isnan(array)
    return np.sum(missing) / len(array) * 100
