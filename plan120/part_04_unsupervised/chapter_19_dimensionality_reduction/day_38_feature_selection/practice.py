"""Day 38 practice: the pieces of feature selection, from scratch.

How to work:
  1. Write ONE function at a time (start with variance_filter: it is short).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_04_unsupervised/chapter_19_dimensionality_reduction/day_38_feature_selection -k test_variance_filter

Do not call VarianceThreshold, mutual_info_score, chi2 or any selector of scikit-learn here.
That is the practice. NumPy is enough (np.var, np.unique, np.log, np.linalg.inv, np.corrcoef, itertools).
"""

import numpy as np


def variance_filter(X, limit):
    """Which columns to KEEP: True where the variance of the column is bigger than `limit`.

    X is a 2-D array. Use the variance with n in the denominator (np.var's default).
    Return a boolean array with one value for each column.
    """
    raise NotImplementedError("TODO: write variance_filter")


def mutual_information(x, y):
    """Mutual information I(X; Y) in nats, for two columns of labels (lesson section 4).

    I = sum over every pair (a, b) of  p(a, b) * ln( p(a, b) / (p(a) * p(b)) ).
    A pair that never happens counts as 0. Return a float.
    Hint: p(a, b) = np.mean((x == a) & (y == b)).
    """
    raise NotImplementedError("TODO: write mutual_information")


def chi2_scores(X, y):
    """The chi-square score of each column of X (non-negative numbers) for the classes y (lesson section 5).

    For each class c: observed = the total of the column over the rows of class c,
    expected = (share of rows in class c) * (the total of the column over all rows).
    chi2 = the sum over the classes of (observed - expected)^2 / expected. Return one number for each column.
    """
    raise NotImplementedError("TODO: write chi2_scores")


def vif(X):
    """The variance inflation factor of each column of X (lesson section 6).

    Shortcut: the VIFs are the diagonal of the inverse of the correlation matrix.
    Hint: np.corrcoef(X.T) is the correlation matrix of the columns.
    """
    raise NotImplementedError("TODO: write vif")


def forward_selection(score, n_columns, k):
    """Greedy forward selection (lesson section 7).

    score(columns) takes a list of column numbers and returns a number: bigger is better.
    Start with no column. k times: try each column that is not chosen yet, add the one that gives
    the biggest score for the new list. On a tie, the smaller column number wins.
    Return the list of the k chosen columns, in the order they were added.
    """
    raise NotImplementedError("TODO: write forward_selection")


def jaccard_stability(sets):
    """The mean Jaccard index over all pairs of sets (lesson section 9): |A and B| / |A or B|.

    sets is a list of Python sets (the columns chosen in each fold). Return a float
    (1.0 = every set is the same, 0.0 = no two sets share a column).
    Hint: itertools.combinations(sets, 2).
    """
    raise NotImplementedError("TODO: write jaccard_stability")


def smallest_within(sizes, scores, tolerance):
    """The smallest size whose score is at most `tolerance` below the best score (lesson section 11).

    sizes and scores are lists of the same length (sizes in any order). Return one size.
    Example: sizes 1, 2, 5, 10, scores 0.90, 0.95, 0.99, 0.995 and tolerance 0.01 give 5.
    """
    raise NotImplementedError("TODO: write smallest_within")
