"""Day 3 practice: correlation from scratch.

How to work:
  1. Write ONE function at a time (start with covariance).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_01_start_here/chapter_03_correlation -k test_covariance

Do not call np.cov, np.corrcoef, .corr() or stats.pearsonr / spearmanr here.
That is the practice. stats.rankdata is allowed in spearman_r.
"""

import numpy as np
from scipy import stats


def covariance(x, y):
    """Sample covariance: sum of (x - mean x) * (y - mean y), divided by n - 1.

    Hint: x = np.asarray(x); np.mean and np.sum are allowed.
    """
    raise NotImplementedError("TODO: write covariance")


def pearson_r(x, y):
    """Covariance divided by (std of x * std of y).

    Hint: use your covariance function. np.std(x, ddof=1) gives the sample std.
    """
    raise NotImplementedError("TODO: write pearson_r")


def pearson_r_sums(x, y):
    """The second formula, using only sums (lesson section 4).

    Hint: np.sum(x * y), np.sum(x ** 2), np.sum(x) ** 2, np.sqrt.
    """
    raise NotImplementedError("TODO: write pearson_r_sums")


def spearman_r(x, y):
    """Pearson r on the ranks.

    Hint: stats.rankdata(x) gives the ranks (ties share the average).
    """
    raise NotImplementedError("TODO: write spearman_r")


def strongest_first(names, r_values):
    """Return the names, ordered from the strongest r to the weakest.

    Strength is the distance from 0, so -0.8 comes before 0.5.
    Return a list of names.
    Hint: the same idea as biggest_errors on Day 1 (np.abs, np.argsort, [::-1]).
    """
    raise NotImplementedError("TODO: write strongest_first")
