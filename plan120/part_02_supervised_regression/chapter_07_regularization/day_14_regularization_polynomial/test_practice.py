"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

spec = importlib.util.spec_from_file_location("day14_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

data = load_diabetes(as_frame=True, scaled=False)
TRAIN = np.random.default_rng(42).permutation(442)[:309]
X_RAW = data.data.to_numpy()[TRAIN]
X_STD = StandardScaler().fit_transform(X_RAW)
Y = data.target.to_numpy()[TRAIN]

# the tiny by-hand data of lesson section 5
TINY_X = np.array([[-1.0], [-1.0], [1.0], [1.0]])
TINY_Y = np.array([-3.0, -1.0, 1.0, 3.0])


def test_degree2_features():
    assert np.allclose(practice.degree2_features(np.array([[2.0, 3.0]])), [[2, 3, 4, 6, 9]])
    X = np.random.default_rng(0).normal(size=(50, 4))
    expected = PolynomialFeatures(2, include_bias=False).fit_transform(X)
    result = practice.degree2_features(X)
    assert result.shape == (50, 14)
    assert np.allclose(result, expected)


def test_date_parts():
    result = practice.date_parts(["2019-03-23 20:21:09", "2019-03-25 07:05:00", "2019-02-28 23:29:03"])
    assert list(result.columns) == ["month", "weekday", "hour", "is_weekend"]
    assert result["month"].tolist() == [3, 3, 2]
    assert result["weekday"].tolist() == [5, 0, 3]
    assert result["hour"].tolist() == [20, 7, 23]
    assert result["is_weekend"].tolist() == [1, 0, 0]


def test_penalized_cost():
    w = np.array([1.0])
    assert np.isclose(practice.penalized_cost(TINY_X, TINY_Y, w, 0.0, 0.0, 1.0), 1.0)
    assert np.isclose(practice.penalized_cost(TINY_X, TINY_Y, w, 0.0, 2.0, 1.0), 3.0)
    assert np.isclose(practice.penalized_cost(TINY_X, TINY_Y, w, 0.0, 2.0, 0.0), 2.0)
    assert np.isclose(practice.penalized_cost(TINY_X, TINY_Y, w, 0.0, 2.0, 0.5), 2.5)
    assert np.isclose(practice.penalized_cost(TINY_X, TINY_Y, w, 1.0, 0.0, 1.0), 1.5)


def test_ridge_fit():
    w, b = practice.ridge_fit(TINY_X, TINY_Y, 4.0)
    assert np.allclose(w, [1.0]) and np.isclose(b, 0.0)
    for lam in (0.1, 1.0, 100.0):
        w, b = practice.ridge_fit(X_RAW, Y, lam)
        library = Ridge(alpha=lam).fit(X_RAW, Y)
        assert np.allclose(w, library.coef_) and np.isclose(b, library.intercept_)


def test_soft_threshold():
    result = practice.soft_threshold(np.array([2.0, -2.0, 0.3, -0.3, 0.0]), 0.5)
    assert np.allclose(result, [1.5, -1.5, 0.0, 0.0, 0.0])
    assert np.isclose(practice.soft_threshold(2.0, 0.5), 1.5)


def test_elastic_net_fit():
    w, _ = practice.elastic_net_fit(TINY_X, TINY_Y, 3.0, 1.0)
    assert w[0] == 0
    for lam, rho in [(2.0, 1.0), (1.0, 0.5)]:
        w, b = practice.elastic_net_fit(X_STD, Y, lam, rho)
        model = Lasso(alpha=lam, tol=1e-12, max_iter=100000) if rho == 1.0 else ElasticNet(
            alpha=lam, l1_ratio=rho, tol=1e-12, max_iter=100000)
        model.fit(X_STD, Y)
        assert np.allclose(w, model.coef_, atol=1e-5)
        assert np.isclose(b, model.intercept_)
    w, _ = practice.elastic_net_fit(X_STD, Y, 0.1, 0.0)
    assert np.allclose(w, Ridge(alpha=len(Y) * 0.1).fit(X_STD, Y).coef_, atol=1e-5)
