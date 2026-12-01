"""Day 5 practice: the cost function and its derivatives from scratch.

How to work:
  1. Write ONE function at a time (start with cost).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_04_linear_regression/day_05_cost_and_derivatives -k test_cost_values

Use NumPy only. Do not use torch here. The tests use torch to check your answers.
"""

import numpy as np


def cost(x, y, w, b):
    """Return J = (1 / 2n) * sum of (w*x + b - y) squared.

    x and y may be plain lists.
    Hint: np.asarray, then np.mean(...) / 2.
    """
    raise NotImplementedError("TODO: write cost")


def forward_difference(f, x, h=1e-6):
    """Return the forward difference estimate of the slope of f at x.

    f is a function of one number.
    """
    raise NotImplementedError("TODO: write forward_difference")


def central_difference(f, x, h=1e-5):
    """Return the central difference estimate of the slope of f at x."""
    raise NotImplementedError("TODO: write central_difference")


def gradients(x, y, w, b):
    """Return (dJ/dw, dJ/db) with the formulas from lesson section 6.

    Hint: d = w*x + b - y.
    """
    raise NotImplementedError("TODO: write gradients")


def numeric_gradients(x, y, w, b, h=1e-5):
    """Return (dJ/dw, dJ/db) using your central_difference and your cost.

    For dJ/dw, only w moves and b stands still. For dJ/db, the other way round.
    Hint: central_difference(lambda v: cost(x, y, v, b), w, h)
    """
    raise NotImplementedError("TODO: write numeric_gradients")


def cost_grid(x, y, w_values, b_values):
    """Return a 2D array of costs: element [i, j] is the cost at b_values[i], w_values[j].

    So the array has shape (len(b_values), len(w_values)). plt.contour expects this order.
    Hint: two loops, or a nested list comprehension, are fine.
    """
    raise NotImplementedError("TODO: write cost_grid")


def lowest_point(grid, w_values, b_values):
    """Return (w, b) of the lowest cost in a grid made as in cost_grid.

    Hint: i, j = np.unravel_index(np.argmin(grid), grid.shape)
    """
    raise NotImplementedError("TODO: write lowest_point")
