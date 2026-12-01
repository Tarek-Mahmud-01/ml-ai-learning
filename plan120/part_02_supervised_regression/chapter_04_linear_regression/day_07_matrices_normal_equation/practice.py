"""Day 7 practice: matrices and the normal equation from scratch.

How to work:
  1. Write ONE function at a time, from the top (later ones use earlier ones).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_04_linear_regression/day_07_matrices_normal_equation -k test_dot

Do not call np.dot, np.matmul, @, np.linalg.solve, inv, lstsq or pinv in
dot, matmul and gaussian_solve. That is the practice.
After matmul and gaussian_solve work, you may use @ in the other functions.
"""

import numpy as np


def dot(a, b):
    """Multiply two vectors pair by pair and add. Return one number.

    Raise ValueError if the lengths are different.
    Hint: for a_i, b_i in zip(a, b).
    """
    raise NotImplementedError("TODO: write dot")


def matmul(A, B):
    """Matrix product with loops. A and B are lists of rows (or 2-D arrays).

    Return an array (or a list of lists) with shape (rows of A) x (columns of B).
    Raise ValueError if the number of columns of A is not the number of rows of B.
    Hint: cell [i][j] is dot(row i of A, column j of B).
    """
    raise NotImplementedError("TODO: write matmul")


def gaussian_solve(A, b):
    """Solve A x = b by Gaussian elimination with partial pivoting.

    A is a square matrix, b is a vector. Do not change the caller's A and b.
    Raise ValueError if A is singular: after the row swap, the pivot is
    (almost) zero. For example, compare abs(pivot) with
    1e-12 * np.abs(original A).max().
    Hint: lesson section 5. Start with np.array(A, dtype=float), which copies.
    """
    raise NotImplementedError("TODO: write gaussian_solve")


def add_ones_column(X):
    """Return X with a new first column of 1s.

    Hint: np.column_stack and np.ones.
    """
    raise NotImplementedError("TODO: write add_ones_column")


def normal_equation(X, y):
    """Best least-squares weights. X has NO column of 1s yet.

    Return one array: [intercept, w1, w2, ...].
    Hint: add the ones column, then use your gaussian_solve on (X.T X) and (X.T y).
    """
    raise NotImplementedError("TODO: write normal_equation")


def gradient(X1, y, w):
    """The gradient (1/n) * X1.T (X1 w - y). X1 already has the ones column.

    Hint: it must have the same length as w.
    """
    raise NotImplementedError("TODO: write gradient")


def gradient_descent(X1, y, rate, steps):
    """Start with all weights 0. Repeat `steps` times: w = w - rate * gradient.

    Return the final weights.
    Hint: use your gradient function.
    """
    raise NotImplementedError("TODO: write gradient_descent")
