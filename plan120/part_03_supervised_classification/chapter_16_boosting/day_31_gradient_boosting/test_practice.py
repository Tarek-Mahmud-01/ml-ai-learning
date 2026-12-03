"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

spec = importlib.util.spec_from_file_location("day31_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

HOURS = np.array([1, 2, 3, 4, 5, 6.0]).reshape(-1, 1)
SCORE = np.array([2, 4, 5, 9, 10, 6.0])


def random_data(seed, n=150):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = 3 * X[:, 0] + np.sin(2 * X[:, 1]) + X[:, 0] * X[:, 2] + rng.normal(0, 0.5, n)
    return X, y


def test_negative_gradient():
    y, F = np.array([7.0, 2.0, -1.0]), np.array([4.0, 5.0, -1.0])
    assert np.allclose(practice.negative_gradient(y, F), [3.0, -3.0, 0.0])
    assert np.allclose(practice.negative_gradient(y, F, "squared"), [3.0, -3.0, 0.0])
    assert np.allclose(practice.negative_gradient(y, F, "absolute"), [1.0, -1.0, 0.0])
    # log loss: a spam e-mail with F = 0 has p = 0.5; a real one with F = 2 has p = 0.8808
    assert np.allclose(practice.negative_gradient(np.array([1, 0]), np.array([0.0, 2.0]), "logistic"), [0.5, -0.880797], atol=1e-5)
    with pytest.raises(ValueError):
        practice.negative_gradient(y, F, "huber")


def test_start_value():
    y = np.array([1.0, 2.0, 3.0, 10.0])
    assert np.isclose(practice.start_value(y), 4.0)
    assert np.isclose(practice.start_value(y, "absolute"), 2.5)
    assert np.isclose(practice.start_value(np.array([1, 1, 0, 0, 0]), "logistic"), np.log(0.4 / 0.6))
    assert np.isclose(practice.start_value(np.array([1, 0, 1, 1]), "logistic"), np.log(3))
    with pytest.raises(ValueError):
        practice.start_value(y, "other")


def test_best_stump_small():
    cut, left, right = practice.best_stump(HOURS[:, 0], SCORE - SCORE.mean())     # the lesson, round 1
    assert np.isclose(cut, 3.5) and np.isclose(left, -7 / 3) and np.isclose(right, 7 / 3)
    # repeated values: a cut is only possible between different values
    cut, left, right = practice.best_stump([1, 1, 2, 2], [1.0, 1.0, 5.0, 5.0])
    assert np.isclose(cut, 1.5) and np.isclose(left, 1.0) and np.isclose(right, 5.0)
    assert practice.best_stump([4, 4, 4], [1.0, 2.0, 3.0]) is None


def test_best_stump_like_sklearn():
    X, y = random_data(1)
    for column in range(3):
        cut, left, right = practice.best_stump(X[:, column], y)
        stump = DecisionTreeRegressor(max_depth=1, random_state=0).fit(X[:, [column]], y)
        assert np.isclose(cut, stump.tree_.threshold[0], atol=1e-4)
        assert np.isclose(left, stump.tree_.value[1, 0, 0]) and np.isclose(right, stump.tree_.value[2, 0, 0])


def test_myboosting_hand_example():
    # lesson section 2: stumps, learning rate 0.5, three rounds
    model = practice.MyBoosting(n_trees=3, learning_rate=0.5, max_depth=1).fit(HOURS, SCORE)
    assert np.allclose(model.predict(HOURS), [2.958, 4.108, 5.483, 7.817, 7.817, 7.817], atol=1e-3)
    zero = practice.MyBoosting(n_trees=0, learning_rate=0.5, max_depth=1).fit(HOURS, SCORE)
    assert np.allclose(zero.predict(HOURS), SCORE.mean())


def test_myboosting_like_sklearn():
    X, y = random_data(2, n=300)
    X_fresh, y_fresh = X[150:], y[150:]
    X, y = X[:150], y[:150]
    for n_trees, rate, depth in [(20, 0.1, 3), (50, 0.3, 2), (10, 1.0, 1)]:
        mine = practice.MyBoosting(n_trees, rate, depth).fit(X, y)
        theirs = GradientBoostingRegressor(n_estimators=n_trees, learning_rate=rate, max_depth=depth,
                                           criterion="squared_error", random_state=0).fit(X, y)
        # On the training rows the two models agree to the last digit. (Two columns can cut the rows in
        # the same way: a tie. Then the programs may pick different columns, and rows they have not seen
        # can get slightly different answers.)
        assert np.allclose(mine.predict(X), theirs.predict(X), atol=1e-6), (n_trees, rate, depth)
        error_mine = np.sqrt(np.mean((y_fresh - mine.predict(X_fresh)) ** 2))
        error_theirs = np.sqrt(np.mean((y_fresh - theirs.predict(X_fresh)) ** 2))
        assert abs(error_mine - error_theirs) <= 0.03 * error_theirs, (n_trees, rate, depth)    # the map: within 3%


def test_myboosting_error_falls():
    X, y = random_data(3)
    errors = [np.sqrt(np.mean((y - practice.MyBoosting(n, 0.1, 2).fit(X, y).predict(X)) ** 2)) for n in (1, 5, 25, 100)]
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 0.5 * errors[0]


def test_early_stopping_round():
    errors = [5, 4, 3, 3.5, 3.2, 3.1, 3.4, 3.6, 3.8, 4.0]
    assert practice.early_stopping_round(errors, 3) == 3
    assert practice.early_stopping_round(errors, 5) == 3
    # a new best resets the waiting
    errors = [5, 4, 3.9, 3.95, 3.8, 3.9, 3.7]
    assert practice.early_stopping_round(errors, 2) == 7
    assert practice.early_stopping_round(errors, 1) == 3
    # equal is not better: the first of two equal errors stays
    assert practice.early_stopping_round([3, 2, 2, 2, 1], 2) == 2
    # the list ends before the patience is used up
    assert practice.early_stopping_round([5, 4, 3, 2, 1], 10) == 5
    assert practice.early_stopping_round([5, 4, 6, 7], 10) == 2


def test_newton_leaf_value():
    # lesson section 8: 3 e-mails, 2 spam, 1 real, all with p = 0.4
    assert np.isclose(practice.newton_leaf_value([0.6, 0.6, -0.4], [0.4, 0.4, 0.4]), 0.8 / 0.72)
    assert np.isclose(practice.newton_leaf_value(np.array([0.5]), np.array([0.5])), 2.0)
    r, p = np.array([0.2, -0.3, 0.9]), np.array([0.8, 0.3, 0.1])
    assert np.isclose(practice.newton_leaf_value(r, p), r.sum() / (p * (1 - p)).sum())
