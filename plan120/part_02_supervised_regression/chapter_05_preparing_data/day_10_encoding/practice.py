"""Day 10 practice: encoders from scratch.

How to work:
  1. Write ONE function at a time (start with ordinal_encode).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_05_preparing_data/day_10_encoding -k test_ordinal

Do not use sklearn or category_encoders here. That is the practice.
NumPy and pandas are allowed.
"""

import numpy as np
import pandas as pd


def ordinal_encode(values, order):
    """Give each value its position in `order` (the first one is 0).

    A value that is not in `order` gets -1. Return a list of ints.
    Hint: build a dictionary with enumerate(order), then use table.get(value, -1).
    """
    raise NotImplementedError("TODO: write ordinal_encode")


def one_hot(train_values, new_values, drop_first=False):
    """Make a 0/1 table for new_values.

    The columns are the sorted different values of train_values.
    An unknown value gives a row of zeros.
    If drop_first is True, remove the first column.
    Return a NumPy array with one row for each new value.
    Hint: columns = sorted(set(train_values)). Compare each value with each column.
    """
    raise NotImplementedError("TODO: write one_hot")


def frequency_encode(train_values, new_values):
    """Replace each new value by its share of the TRAINING rows.

    An unknown value gets 0. Return a NumPy array of floats.
    Hint: pd.Series(train_values).value_counts() / len(train_values), then .map and .fillna.
    """
    raise NotImplementedError("TODO: write frequency_encode")


def binary_encode(codes, n_columns):
    """Write each integer code in base 2.

    codes are integers from 0 upward (0 means unknown).
    Return a NumPy array of 0 and 1, with n_columns columns.
    The LAST column is the 1s place. Example: code 6 with 3 columns is [1, 1, 0].
    Hint: format(6, "03b") gives the text "110".
    """
    raise NotImplementedError("TODO: write binary_encode")


def smoothed_target_encode(train_keys, train_y, new_keys, m):
    """Smoothed target encoding: (sum_c + m * mean) / (n_c + m).

    The sums, counts and the overall mean come from the training rows only.
    An unknown key gets the overall training mean. Return a NumPy array.
    Hint: pd.Series(train_y).groupby(np.asarray(train_keys)).agg(["sum", "count"]).
    """
    raise NotImplementedError("TODO: write smoothed_target_encode")


def out_of_fold_encode(keys, y, m, folds):
    """Encode every training row with a table learned WITHOUT that row.

    folds is a list of (other_rows, held_rows) pairs of position arrays.
    For each pair, learn from other_rows and encode held_rows.
    Return a NumPy array with one value for each row.
    Hint: start with np.zeros(len(y)). Use your smoothed_target_encode inside the loop.
    """
    raise NotImplementedError("TODO: write out_of_fold_encode")
