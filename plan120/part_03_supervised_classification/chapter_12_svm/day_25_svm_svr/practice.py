"""Day 25 practice: support vector machines from scratch.

How to work:
  1. Write ONE function at a time (start with margin_width).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_12_svm/day_25_svm_svr -k test_margin

Do not call SVC, SVR, LinearSVC or sklearn.metrics.pairwise here. That is the practice.
NumPy (np.maximum, np.linalg.norm, np.exp, ...) is allowed.

In this file the two classes are written -1 and +1 (not 0 and 1). The "score" of a row is w . x + b.
"""

import numpy as np


def margin_width(w):
    """The width of the street between the two margin lines: 2 / ||w||.

    w is a list or array of numbers. Hint: np.linalg.norm(w).
    """
    raise NotImplementedError("TODO: write margin_width")


def hinge_loss(y, scores):
    """The hinge loss of every row: max(0, 1 - y * score). Return an array, one number per row.

    y has the values -1 and +1. Hint: np.maximum(0, ...).
    """
    raise NotImplementedError("TODO: write hinge_loss")


def svm_objective(w, b, X, y, C):
    """The soft-margin objective: 0.5 * ||w||^2 + C * (the SUM of the hinge losses of all rows).

    The score of the rows is X @ w + b. Hint: use your hinge_loss.
    """
    raise NotImplementedError("TODO: write svm_objective")


def svm_subgradient(w, b, X, y, C):
    """A sub-gradient of svm_objective. Return the pair (gradient for w, gradient for b).

    The hinge is flat for rows with y * score >= 1, so those rows add nothing. For rows with y * score < 1:
    the gradient for w gets -C * y_i * x_i, and the gradient for b gets -C * y_i. The ||w||^2 part gives w.
    Hint: mask = y * (X @ w + b) < 1.
    """
    raise NotImplementedError("TODO: write svm_subgradient")


def train_linear_svm(X, y, C=1.0, steps=3000, lr=0.002):
    """Train a linear SVM by plain sub-gradient descent. Return (w, b).

    Start with w = zeros and b = 0. Repeat `steps` times: (grad_w, grad_b) = svm_subgradient(...), then
    w = w - lr * grad_w and b = b - lr * grad_b. The step size lr stays the same all the time.
    """
    raise NotImplementedError("TODO: write train_linear_svm")


def rbf_kernel_matrix(A, B, gamma):
    """The RBF kernel between every row of A and every row of B: exp(-gamma * ||a - b||^2).

    Return a table with len(A) rows and len(B) columns.
    Hint: ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2) gives all squared distances.
    """
    raise NotImplementedError("TODO: write rbf_kernel_matrix")


def svm_decision(X_new, support_vectors, dual_coef, intercept, gamma):
    """The decision value of an RBF SVM from its support vectors only: sum_i dual_coef_i * k(sv_i, x) + intercept.

    dual_coef holds one number per support vector (in scikit-learn: model.dual_coef_[0], which is alpha_i * y_i).
    Return one number per row of X_new. A positive number means class +1. Hint: use your rbf_kernel_matrix.
    """
    raise NotImplementedError("TODO: write svm_decision")


def epsilon_insensitive_loss(y, y_pred, epsilon):
    """The loss of support vector regression: max(0, |y - y_pred| - epsilon) for every row.

    Errors smaller than epsilon cost nothing. Return an array.
    """
    raise NotImplementedError("TODO: write epsilon_insensitive_loss")
