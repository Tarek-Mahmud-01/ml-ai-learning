"""Day 6 practice: gradient descent from scratch.

How to work:
  1. Write ONE function at a time (start with gd_one_variable).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_04_linear_regression/day_06_gradient_descent -k test_gd_one_variable

Use NumPy only. Do not use torch or scikit-learn here. The tests use them to check your answers.
"""

import numpy as np


def gd_one_variable(grad, x0, alpha, steps):
    """Run gradient descent on one number. grad(x) gives the slope at x.

    Return a NumPy array with steps + 1 values: x0, then x after every step.
    Hint: start a list with x0, append x - alpha * grad(x) again and again.
    """
    raise NotImplementedError("TODO: write gd_one_variable")


def gradient_step(x, y, w, b, alpha):
    """Do ONE full-batch step for the line y = w*x + b. Return (new_w, new_b).

    The cost is J = (1 / 2n) * sum of (w*x + b - y) squared.
    Both slopes must be calculated from the OLD w and b.
    """
    raise NotImplementedError("TODO: write gradient_step")


def gradient_descent(x, y, alpha, tol=1e-6, max_steps=100_000):
    """Full-batch gradient descent from w = 0, b = 0. Return (w, b, steps).

    Stop when the gradient length sqrt(grad_w**2 + grad_b**2) is below tol,
    or after max_steps updates. steps is the number of updates that you made.
    Hint: np.hypot(grad_w, grad_b).
    """
    raise NotImplementedError("TODO: write gradient_descent")


def max_learning_rate(x):
    """Return 2 / (largest eigenvalue of H), where H = [[mean(x^2), mean(x)], [mean(x), 1]].

    Plain gradient descent converges for 0 < alpha < this number.
    Hint: np.linalg.eigvalsh returns the eigenvalues from small to large.
    """
    raise NotImplementedError("TODO: write max_learning_rate")


def unscale(w_z, b_z, mu, sigma):
    """Turn a line on z = (x - mu) / sigma back into a line on x. Return (w, b).

    Hint: lesson section 7.
    """
    raise NotImplementedError("TODO: write unscale")


def minibatches(n, batch_size, rng):
    """Return a list of index arrays for ONE epoch.

    Shuffle the numbers 0 .. n-1 with rng, then cut them into pieces of batch_size.
    Every number appears exactly once. The last piece may be smaller.
    Hint: rng.permutation(n), then slices in a loop with range(0, n, batch_size).
    """
    raise NotImplementedError("TODO: write minibatches")


def momentum_step(p, v, grad, alpha, beta):
    """One momentum update: v <- beta*v + grad, then p <- p - alpha*v.

    Return (new_p, new_v). p, v and grad may be numbers or NumPy arrays.
    Do not change the arrays that you receive.
    """
    raise NotImplementedError("TODO: write momentum_step")
