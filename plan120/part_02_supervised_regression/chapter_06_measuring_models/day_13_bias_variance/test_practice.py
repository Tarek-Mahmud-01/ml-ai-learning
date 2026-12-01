"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import PredefinedSplit, learning_curve, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

spec = importlib.util.spec_from_file_location("day13_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

rng = np.random.default_rng(13)
X_TR = rng.uniform(-1, 1, 40)
Y_TR = np.sin(2.5 * X_TR + 1) + rng.normal(0, 0.3, 40)
X_VA = rng.uniform(-1, 1, 60)
Y_VA = np.sin(2.5 * X_VA + 1) + rng.normal(0, 0.3, 60)


def test_fit_polynomial():
    x = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    assert np.allclose(practice.fit_polynomial(x, 1 + 2 * x + 3 * x ** 2, 2), [1, 2, 3])
    for degree in (1, 3, 5):
        expected = np.polynomial.polynomial.polyfit(X_TR, Y_TR, degree)
        assert np.allclose(practice.fit_polynomial(X_TR, Y_TR, degree), expected)


def test_predict_polynomial():
    assert np.allclose(practice.predict_polynomial(np.array([1, 0, -1, 0.5]), np.array([2.0])), [1.0])
    weights = np.array([0.5, -1.0, 2.0, 0.25])
    expected = np.polynomial.polynomial.polyval(X_VA, weights)
    assert np.allclose(practice.predict_polynomial(weights, X_VA), expected)


def test_validation_curve_rmse():
    degrees = [1, 2, 3, 6]
    train, val = practice.validation_curve_rmse(X_TR, Y_TR, X_VA, Y_VA, degrees)
    lib_train, lib_val = validation_curve(
        make_pipeline(PolynomialFeatures(include_bias=False), LinearRegression()),
        np.concatenate([X_TR, X_VA])[:, None], np.concatenate([Y_TR, Y_VA]),
        param_name="polynomialfeatures__degree", param_range=degrees,
        cv=PredefinedSplit([-1] * 40 + [0] * 60), scoring="neg_root_mean_squared_error")
    assert np.allclose(train, -lib_train[:, 0])
    assert np.allclose(val, -lib_val[:, 0])


def test_learning_curve_rmse():
    data = load_diabetes(as_frame=True, scaled=False)
    X, y = data.data.to_numpy(), data.target.to_numpy()
    order = np.random.default_rng(42).permutation(442)
    train_rows, val_rows = order[:309], order[309:375]
    sizes = [20, 80, 200, 309]
    train, val = practice.learning_curve_rmse(
        LinearRegression(), X[train_rows], y[train_rows], X[val_rows], y[val_rows], sizes)
    rows = np.concatenate([train_rows, val_rows])
    _, lib_train, lib_val = learning_curve(
        LinearRegression(), X[rows], y[rows], train_sizes=sizes,
        cv=PredefinedSplit([-1] * 309 + [0] * 66),
        scoring="neg_root_mean_squared_error", shuffle=False)
    assert np.allclose(train, -lib_train[:, 0])
    assert np.allclose(val, -lib_val[:, 0])


def test_bias_variance():
    bias2, variance = practice.bias_variance(np.array([[7.0], [9.0], [8.0], [8.0]]), np.array([10.0]))
    assert np.isclose(bias2, 4.0) and np.isclose(variance, 0.5)
    truth = np.linspace(-1, 1, 25)
    preds = truth + 0.4 + np.random.default_rng(1).normal(0, 0.2, (500, 25))
    bias2, variance = practice.bias_variance(preds, truth)
    # without new noise, the mean squared distance to the truth is bias squared + variance
    assert np.isclose(bias2 + variance, np.mean((preds - truth) ** 2))
    assert np.isclose(bias2, np.mean((preds.mean(axis=0) - truth) ** 2))


def test_diagnose():
    assert practice.diagnose(12.0, 12.5, 5.0, 2.0) == "high bias"
    assert practice.diagnose(1.0, 9.0, 5.0, 2.0) == "high variance"
    assert practice.diagnose(12.0, 20.0, 5.0, 2.0) == "both"
    assert practice.diagnose(3.0, 3.5, 5.0, 2.0) == "good fit"
    assert practice.diagnose(4.9, 4.2, 5.0, 0.5) == "good fit"      # a negative gap
