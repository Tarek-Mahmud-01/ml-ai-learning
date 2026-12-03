"""Day 36 practice: eigenvalues, the covariance matrix, power iteration and low-rank approximation.

How to work:
  1. Write ONE function at a time (start with covariance_matrix, or eigenvalues_2x2).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_04_unsupervised/chapter_19_dimensionality_reduction/day_36_eigenvectors_svd -k test_covariance

Do not call np.cov or np.linalg.eig / eigh / eigvals here. That is the practice.
np.linalg.svd, np.linalg.norm, np.sqrt, np.cumsum and np.searchsorted are allowed.
"""

import numpy as np


def eigenvalues_2x2(A):
    """The two eigenvalues of a 2 x 2 matrix, from lambda^2 - trace * lambda + determinant = 0.

    Return (bigger, smaller) as two numbers. You may assume that the eigenvalues are real.
    """
    raise NotImplementedError("TODO: write eigenvalues_2x2")


def covariance_matrix(X):
    """The covariance matrix of a table X (one row for each sample, one column for each variable).

    Subtract the mean of every column, then compute Xc^T Xc / (n - 1). Return a p x p array.
    """
    raise NotImplementedError("TODO: write covariance_matrix")


def power_iteration(A, steps=100):
    """The biggest eigenvalue of a symmetric matrix A, and its eigenvector, by power iteration.

    Start with the vector of ones. Repeat `steps` times: v = A v, then divide v by its length.
    Return (eigenvalue, v) where eigenvalue = v^T A v and v has length 1.
    """
    raise NotImplementedError("TODO: write power_iteration")


def rank_k_approx(A, k):
    """The best rank-k approximation of A: the first k layers of its SVD, U[:, :k] * s[:k] @ Vt[:k].

    Hint: np.linalg.svd(A, full_matrices=False).
    """
    raise NotImplementedError("TODO: write rank_k_approx")


def energy_kept(singular_values, k):
    """The share of the energy kept by the first k singular values: sum of the first k squares / sum of all squares."""
    raise NotImplementedError("TODO: write energy_kept")


def choose_k(singular_values, target):
    """The smallest k whose energy_kept is at least `target` (a number from 0 to 1).

    The singular values are sorted from large to small. Hint: np.cumsum, np.searchsorted, or a loop.
    Beware of rounding when the share is exactly the target: use a small tolerance such as 1e-12.
    """
    raise NotImplementedError("TODO: write choose_k")


def relative_error(A, A_approx):
    """The size of the error divided by the size of A: ||A - A_approx|| / ||A||, with the Frobenius norm
    (the square root of the sum of the squares of all the numbers)."""
    raise NotImplementedError("TODO: write relative_error")
