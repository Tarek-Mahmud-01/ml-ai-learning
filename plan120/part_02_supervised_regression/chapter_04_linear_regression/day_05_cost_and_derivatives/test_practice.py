"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_diabetes

spec = importlib.util.spec_from_file_location("day5_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

# The 10 delivery orders (made for practice).
X = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
Y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])


def diabetes_train():
    data = load_diabetes(as_frame=True, scaled=False).frame
    order = np.random.default_rng(42).permutation(len(data))
    train = data.iloc[order[:309]]
    return train["bmi"].to_numpy(), train["target"].to_numpy()


def torch_gradients(x, y, w, b):
    """The trusted answer: PyTorch autograd in float64."""
    xt = torch.tensor(np.asarray(x), dtype=torch.float64)
    yt = torch.tensor(np.asarray(y), dtype=torch.float64)
    p = torch.tensor([w, b], dtype=torch.float64, requires_grad=True)
    (((p[0] * xt + p[1] - yt) ** 2).sum() / (2 * len(xt))).backward()
    return p.grad.numpy()


def test_cost_values():
    assert np.isclose(practice.cost(X, Y, 0, 30), 28.9)
    assert np.isclose(practice.cost(X, Y, 4, 10), 4.9)
    assert np.isclose(practice.cost(list(X), list(Y), 3, 15), 1.9)
    x, y = diabetes_train()
    assert np.isclose(practice.cost(x, y, 5, 10), np.mean((5 * x + 10 - y) ** 2) / 2)


def test_forward_difference():
    assert np.isclose(practice.forward_difference(lambda v: v ** 2, 3.0, 0.1), 6.1)
    assert np.isclose(practice.forward_difference(np.sin, 1.0, 0.5), (np.sin(1.5) - np.sin(1.0)) / 0.5)
    assert abs(practice.forward_difference(np.sin, 1.0) - np.cos(1.0)) < 1e-5


def test_central_difference():
    assert np.isclose(practice.central_difference(lambda v: v ** 2, 3.0, 1.0), 6.0)
    assert np.isclose(practice.central_difference(np.sin, 1.0, 0.5), np.sin(1.5) - np.sin(0.5))
    assert abs(practice.central_difference(np.sin, 1.0) - np.cos(1.0)) < 1e-8


def test_gradients():
    assert np.allclose(practice.gradients(X, Y, 4, 10), [6.0, 0.0])
    assert np.allclose(practice.gradients(X, Y, 3, 15), [0.0, 0.0])
    x, y = diabetes_train()
    for w, b in [(0.0, 0.0), (5.0, 10.0), (12.0, -150.0)]:
        assert np.allclose(practice.gradients(x, y, w, b), torch_gradients(x, y, w, b))


def test_numeric_gradients():
    x, y = diabetes_train()
    for w, b in [(0.0, 0.0), (5.0, 10.0)]:
        gap = np.abs(np.array(practice.numeric_gradients(x, y, w, b)) - torch_gradients(x, y, w, b))
        assert gap.max() < 1e-6          # the Done-when rule of today


def test_cost_grid():
    w_values = np.linspace(0, 6, 7)
    b_values = np.linspace(5, 25, 5)
    grid = np.asarray(practice.cost_grid(X, Y, w_values, b_values))
    assert grid.shape == (5, 7)
    for i, j in [(0, 0), (4, 1), (2, 3), (1, 6)]:
        expected = np.mean((w_values[j] * X + b_values[i] - Y) ** 2) / 2
        assert np.isclose(grid[i, j], expected)


def test_lowest_point():
    w_values = np.linspace(0, 6, 61)
    b_values = np.linspace(0, 30, 31)
    grid = np.array([[np.mean((w * X + b - Y) ** 2) / 2 for w in w_values] for b in b_values])
    w, b = practice.lowest_point(grid, w_values, b_values)
    assert np.isclose(w, 3.0) and np.isclose(b, 15.0)
