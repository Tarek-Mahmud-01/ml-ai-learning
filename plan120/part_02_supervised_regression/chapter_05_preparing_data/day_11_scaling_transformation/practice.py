"""Day 11 practice: scaling and binning from scratch.

How to work:
  1. Write ONE function at a time (start with min_max_scale).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_05_preparing_data/day_11_scaling_transformation -k test_min_max

Every scaler takes two lists: `train` (learn the numbers here) and `new` (change these).
Do not use sklearn here. That is the practice. NumPy is allowed.
"""

import numpy as np


def min_max_scale(train, new):
    """(x - min) / (max - min), with min and max from train. Return a NumPy array.

    If max equals min, divide by 1 instead.
    Hint: train = np.asarray(train, dtype=float).
    """
    raise NotImplementedError("TODO: write min_max_scale")


def standard_scale(train, new):
    """(x - mean) / std, with mean and std from train. Return a NumPy array.

    Use the std that divides by n (the same as sklearn). If it is 0, divide by 1.
    Hint: NumPy's .std() already divides by n.
    """
    raise NotImplementedError("TODO: write standard_scale")


def robust_scale(train, new):
    """(x - median) / IQR, with median and IQR from train. Return a NumPy array.

    If the IQR is 0, divide by 1.
    Hint: np.percentile(train, [25, 50, 75]) gives Q1, the median and Q3.
    """
    raise NotImplementedError("TODO: write robust_scale")


def max_abs_scale(train, new):
    """x / (largest absolute value in train). Return a NumPy array.

    If that value is 0, divide by 1.
    Hint: np.abs(train).max().
    """
    raise NotImplementedError("TODO: write max_abs_scale")


def equal_width_edges(train, n_bins):
    """Return n_bins + 1 edges from min to max, with equal distance between them.

    Hint: np.linspace(start, stop, number_of_points).
    """
    raise NotImplementedError("TODO: write equal_width_edges")


def equal_frequency_edges(train, n_bins):
    """Return n_bins + 1 edges so that each bin holds about the same number of values.

    Hint: np.quantile(train, np.linspace(0, 1, n_bins + 1)).
    """
    raise NotImplementedError("TODO: write equal_frequency_edges")


def assign_bins(values, edges):
    """Give each value its bin number: 0, 1, ..., len(edges) - 2.

    A bin contains its LEFT edge: with edges [0, 10, 20], the value 10 is in bin 1.
    Values below the first edge go to bin 0. Values at or above the last edge go
    to the last bin. Return a NumPy array of ints.
    Hint: np.searchsorted(edges[1:-1], values, side="right").
    """
    raise NotImplementedError("TODO: write assign_bins")
