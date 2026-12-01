"""Day 9 practice: missing values and outliers from scratch.

How to work:
  1. Write ONE function at a time (start with learn_fill_value).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_05_preparing_data/day_09_missing_values_outliers -k test_learn_fill_value

Use NumPy only. Do not use scikit-learn or SciPy here. That is the practice.
All "learn" steps use training values. All "apply" steps use those learned numbers.
A missing value is np.nan.
"""

import numpy as np


def learn_fill_value(train_values, strategy):
    """Return the one number a simple imputer learns from training values.

    strategy is "mean", "median" or "mode". Ignore missing values.
    For "mode": the most frequent value; if several tie, the smallest one.
    Raise ValueError for any other strategy name.
    Hint: x = x[~np.isnan(x)]; np.unique(x, return_counts=True).
    """
    raise NotImplementedError("TODO: write learn_fill_value")


def fill_and_flag(values, fill):
    """Return (filled, flag): two new float arrays.

    filled has `fill` where values is missing. flag is 1.0 there and 0.0 elsewhere.
    Do not change the caller's array.
    Hint: np.isnan and np.where.
    """
    raise NotImplementedError("TODO: write fill_and_flag")


def knn_fill_row(complete_rows, row, k):
    """Fill the missing items of ONE row from its k nearest complete rows.

    complete_rows is a 2-D array with no missing values. row is 1-D.
    Distance uses only the columns where `row` is present (Euclidean).
    Each missing item becomes the mean of that column over the k nearest rows.
    Return a new array. Hint: present = ~np.isnan(row); np.argsort.
    """
    raise NotImplementedError("TODO: write knn_fill_row")


def iqr_fences(train_values, k=1.5):
    """Return (low, high) = (Q1 - k*IQR, Q3 + k*IQR), ignoring missing values.

    Hint: np.nanpercentile(x, [25, 75]).
    """
    raise NotImplementedError("TODO: write iqr_fences")


def modified_z_scores(values):
    """Return 0.6745 * (x - median) / MAD for every value (no missing values).

    MAD = median of |x - median|. Raise ValueError if MAD is 0.
    Hint: np.median twice.
    """
    raise NotImplementedError("TODO: write modified_z_scores")


def learn_caps(train_values, low_percent=1, high_percent=99):
    """Return (low, high): the two percentiles of the training values.

    Ignore missing values. Hint: np.nanpercentile.
    """
    raise NotImplementedError("TODO: write learn_caps")


def apply_caps(values, caps):
    """Winsorize with limits learned before. caps is (low, high).

    Return a new array; missing values must stay missing.
    Hint: np.clip keeps np.nan as np.nan.
    """
    raise NotImplementedError("TODO: write apply_caps")
