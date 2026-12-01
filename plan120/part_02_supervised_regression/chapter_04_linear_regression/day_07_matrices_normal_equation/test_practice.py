"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

spec = importlib.util.spec_from_file_location("day7_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

rng = np.random.default_rng(0)
DATA = load_diabetes(as_frame=True, scaled=False).frame
TRAIN = DATA.iloc[np.random.default_rng(42).permutation(442)[:309]]
X = TRAIN.drop(columns="target").to_numpy()
y = TRAIN["target"].to_numpy()
LIBRARY = LinearRegression().fit(X, y)
BEST = np.concatenate([[LIBRARY.intercept_], LIBRARY.coef_])
Z1 = np.column_stack([np.ones(len(X)), (X - X.mean(axis=0)) / X.std(axis=0)])


def test_dot():
    assert practice.dot([2, 3], [4, 1]) == 11
    a, b = rng.normal(size=20), rng.normal(size=20)
    assert np.isclose(practice.dot(a, b), np.dot(a, b))
    with pytest.raises(ValueError):
        practice.dot([1, 2], [1, 2, 3])


def test_matmul():
    result = practice.matmul([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]])
    assert np.array_equal(np.array(result), [[58, 64], [139, 154]])
    A, B = rng.normal(size=(4, 6)), rng.normal(size=(6, 3))
    assert np.allclose(practice.matmul(A, B), A @ B)
    with pytest.raises(ValueError):
        practice.matmul(np.ones((3, 2)), np.ones((3, 2)))


def test_gaussian_solve():
    A, b = [[2, 1, 1], [4, 3, 2], [2, 2, 4]], [7, 16, 18]
    assert np.allclose(practice.gaussian_solve(A, b), [1, 2, 3])
    assert A == [[2, 1, 1], [4, 3, 2], [2, 2, 4]] and b == [7, 16, 18]
    # needs a row swap: the first pivot is 0
    assert np.allclose(practice.gaussian_solve([[0, 1], [1, 1]], [2, 5]), [3, 2])
    # a tiny pivot: wrong without partial pivoting
    assert np.allclose(practice.gaussian_solve([[1e-20, 1], [1, 1]], [1, 2]), [1, 1])
    M = rng.normal(size=(8, 8))
    v = rng.normal(size=8)
    original = M.copy()
    assert np.allclose(practice.gaussian_solve(M, v), np.linalg.solve(M, v))
    assert np.array_equal(M, original)


def test_gaussian_solve_singular():
    with pytest.raises(ValueError):
        practice.gaussian_solve([[1, 2], [2, 4]], [1, 2])


def test_add_ones_column():
    result = practice.add_ones_column(np.array([[5, 6], [7, 8]]))
    assert np.array_equal(result, [[1, 5, 6], [1, 7, 8]])


def test_normal_equation():
    tiny = practice.normal_equation(np.array([[1], [2], [3]]), np.array([2, 3, 5]))
    assert np.allclose(tiny, [1 / 3, 1.5])
    assert np.abs(np.asarray(practice.normal_equation(X, y)) - BEST).max() < 1e-6


def test_gradient():
    X1 = np.array([[1, 1], [1, 2], [1, 3]])
    target = np.array([2, 3, 5])
    assert np.allclose(practice.gradient(X1, target, np.array([1.0, 1.0])), [-1 / 3, -1])
    assert np.allclose(practice.gradient(X1, target, np.array([1 / 3, 1.5])), [0, 0])


def test_gradient_descent():
    one_step = practice.gradient_descent(
        np.array([[1, 1], [1, 2], [1, 3]]), np.array([2, 3, 5]), rate=0.1, steps=1
    )
    # start at [0, 0]: gradient is [-10/3, -23/3]
    assert np.allclose(one_step, [1 / 3, 23 / 30])
    w = practice.gradient_descent(Z1, y, rate=0.4, steps=10_000)
    assert np.allclose(w, np.linalg.lstsq(Z1, y, rcond=None)[0], atol=1e-6)
