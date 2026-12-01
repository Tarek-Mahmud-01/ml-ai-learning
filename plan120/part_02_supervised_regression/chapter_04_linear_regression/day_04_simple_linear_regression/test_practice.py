"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

spec = importlib.util.spec_from_file_location("day4_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

# The 10 delivery orders from the lesson (made for practice).
X = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
Y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

rng = np.random.default_rng(0)
BIG_X = rng.normal(40, 8, 120)
BIG_Y = 100 - 1.5 * BIG_X + rng.normal(0, 6, 120)      # a falling line plus noise


def test_fit_line():
    w, b = practice.fit_line(X, Y)
    assert np.isclose(w, 3) and np.isclose(b, 15)
    w, b = practice.fit_line([1, 2, 3], [2, 4, 9])      # plain lists must work too
    assert np.isclose(w, 3.5) and np.isclose(b, -2)
    model = LinearRegression().fit(BIG_X.reshape(-1, 1), BIG_Y)
    w, b = practice.fit_line(BIG_X, BIG_Y)
    assert np.isclose(w, model.coef_[0]) and np.isclose(b, model.intercept_)


def test_fit_line_needs_different_x():
    with pytest.raises(ValueError):
        practice.fit_line([5, 5, 5], [1, 2, 3])


def test_predict():
    assert np.allclose(practice.predict([0, 7], 3, 15), [15, 36])
    assert np.allclose(practice.predict(BIG_X, -1.5, 100), -1.5 * BIG_X + 100)


def test_residuals():
    result = practice.residuals([40, 10], [46, 7])
    assert np.allclose(result, [-6, 3])                # actual minus predicted
    w, b = np.polyfit(BIG_X, BIG_Y, 1)
    assert abs(np.sum(practice.residuals(BIG_Y, w * BIG_X + b))) < 1e-8


def test_sum_squared_errors():
    assert np.isclose(practice.sum_squared_errors(X, Y, 4, 10), 98)
    assert np.isclose(practice.sum_squared_errors(X, Y, 3, 15), 38)
    expected = np.sum((BIG_Y - (-1.0 * BIG_X + 70)) ** 2)
    assert np.isclose(practice.sum_squared_errors(BIG_X, BIG_Y, -1.0, 70), expected)


def test_smallest_sse_from_r():
    for a, c in [(X, Y), (BIG_X, BIG_Y)]:
        w, b = np.polyfit(a, c, 1)
        expected = np.sum((c - (w * a + b)) ** 2)
        assert np.isclose(practice.smallest_sse_from_r(a, c), expected)


def test_best_feature():
    noise = np.random.default_rng(1)
    target = noise.normal(0, 1, 300)
    table = pd.DataFrame({
        "weak_positive": target + noise.normal(0, 3, 300),
        "strong_negative": -target + noise.normal(0, 0.3, 300),
        "pure_noise": noise.normal(0, 1, 300),
        "y": target,
    })
    assert practice.best_feature(table, "y") == "strong_negative"

    data = load_diabetes(as_frame=True, scaled=False).frame
    order = np.random.default_rng(42).permutation(len(data))
    assert practice.best_feature(data.iloc[order[:309]], "target") == "bmi"
