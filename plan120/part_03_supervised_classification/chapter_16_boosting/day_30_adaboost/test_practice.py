"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.ensemble import AdaBoostClassifier

spec = importlib.util.spec_from_file_location("day30_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

X_TOY = np.arange(1, 11, dtype=float).reshape(-1, 1)             # the ten made-up points of the lesson
Y_TOY = np.array([1, 1, 1, -1, -1, -1, 1, 1, 1, -1])


def stump(x, cut, polarity):
    return np.where(x > cut, polarity, -polarity)


def test_stump_vote():
    assert np.isclose(practice.stump_vote(0.3), 0.4236, atol=1e-4)
    assert np.isclose(practice.stump_vote(0.5), 0.0)
    assert np.isclose(practice.stump_vote(0.7), -0.4236, atol=1e-4)
    assert np.isclose(practice.stump_vote(0.25), 0.5 * np.log(3))
    assert np.isclose(practice.stump_vote(0.1), 1.0986, atol=1e-4)
    assert np.isfinite(practice.stump_vote(0.0)) and practice.stump_vote(0.0) > 5
    assert np.isfinite(practice.stump_vote(1.0)) and practice.stump_vote(1.0) < -5


def test_weighted_error():
    pred = stump(X_TOY[:, 0], 3.5, -1)                                   # wrong for x = 7, 8, 9
    assert np.isclose(practice.weighted_error(np.full(10, 0.1), Y_TOY, pred), 0.3)
    assert np.isclose(practice.weighted_error(np.array([1.0, 1.0, 2.0]), np.array([1, 1, 1]), np.array([1, 1, -1])), 0.5)
    assert practice.weighted_error(np.full(4, 0.25), np.array([1, -1, 1, -1]), np.array([1, -1, 1, -1])) == 0.0


def test_update_weights():
    pred = stump(X_TOY[:, 0], 3.5, -1)
    w = np.full(10, 0.1)
    new = practice.update_weights(w, Y_TOY, pred, practice.stump_vote(0.3))
    assert np.allclose(new[[6, 7, 8]], 1 / 6) and np.allclose(new[[0, 1, 2, 3, 4, 5, 9]], 1 / 14)
    assert np.isclose(new.sum(), 1.0) and np.isclose(new[[6, 7, 8]].sum(), 0.5)      # the wrong rows hold half of the weight
    assert np.allclose(w, 0.1), "do not change w"
    same = practice.update_weights(w, Y_TOY, pred, 0.0)
    assert np.allclose(same, 0.1)                                                  # a vote of 0 changes nothing


def test_best_stump_small():
    cut, polarity, error = practice.best_stump(np.array([1.0, 2, 3, 4]), np.array([-1, -1, 1, 1]), np.full(4, 0.25))
    assert np.isclose(cut, 2.5) and polarity == 1 and np.isclose(error, 0.0)
    cut, polarity, error = practice.best_stump(np.array([1.0, 2, 3, 4]), np.array([1, 1, -1, -1]), np.full(4, 0.25))
    assert np.isclose(cut, 2.5) and polarity == -1 and np.isclose(error, 0.0)
    cut, polarity, error = practice.best_stump(X_TOY[:, 0], Y_TOY, np.full(10, 0.1))      # round 1 of the lesson
    assert np.isclose(error, 0.3)
    assert np.isclose(0.1 * (stump(X_TOY[:, 0], cut, polarity) != Y_TOY).sum(), 0.3), "the returned stump must have the returned error"


def test_best_stump_ties_and_weights():
    cut, polarity, error = practice.best_stump(np.array([1.0, 2, 3]), np.array([1, -1, 1]), np.full(3, 1 / 3))
    assert np.isclose(cut, 1.5) and polarity == -1 and np.isclose(error, 1 / 3)       # (2.5, +1) ties: the smaller cut wins
    # round 2 of the lesson: the weights make the cut 9.5 the best
    w = np.array([0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.1667, 0.1667, 0.1667, 0.0714])
    cut, polarity, error = practice.best_stump(X_TOY[:, 0], Y_TOY, w)
    assert np.isclose(cut, 9.5) and polarity == -1 and np.isclose(error, 0.2143, atol=1e-3)


def test_best_stump_is_the_best():
    rng = np.random.default_rng(0)
    for trial in range(5):
        x = np.round(rng.normal(size=40), 1)
        y = np.where(x + rng.normal(0, 0.8, 40) > 0, 1, -1)
        w = rng.random(40)
        w /= w.sum()
        cut, polarity, error = practice.best_stump(x, y, w)
        values = np.unique(x)
        best = min(w[stump(x, c, p) != y].sum() for c in (values[:-1] + values[1:]) / 2 for p in (1, -1))
        assert np.isclose(error, best)
        assert np.isclose(w[stump(x, cut, polarity) != y].sum(), error), "the returned stump must have the returned error"


def test_adaboost_on_the_toy_points():
    model = practice.adaboost_fit(X_TOY, Y_TOY, 3)
    assert [m[0] for m in model] == [0, 0, 0]
    assert np.allclose([m[1] for m in model], [3.5, 9.5, 6.5])
    assert [m[2] for m in model] == [-1, -1, 1]
    assert np.allclose([m[3] for m in model], [0.4236, 0.6496, 0.7520], atol=1e-4)
    assert practice.adaboost_predict(model, X_TOY).tolist() == Y_TOY.tolist()


def test_adaboost_like_scikit_learn():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 3))
    y = np.where(X[:, 0] ** 2 + X[:, 1] + rng.normal(0, 0.4, 300) > 0.5, 1, -1)       # not a straight line: one stump cannot do it
    train, test = slice(0, 200), slice(200, 300)
    model = practice.adaboost_fit(X[train], y[train], 40)
    mine = (practice.adaboost_predict(model, X[test]) == y[test]).mean()
    theirs = AdaBoostClassifier(n_estimators=40, random_state=0).fit(X[train], y[train]).score(X[test], y[test])
    assert abs(mine - theirs) <= 0.06
    assert (practice.adaboost_predict(model, X[train]) == y[train]).mean() > 0.85
    one = practice.adaboost_fit(X[train], y[train], 1)
    assert (practice.adaboost_predict(model, X[train]) == y[train]).mean() > (practice.adaboost_predict(one, X[train]) == y[train]).mean()


def test_training_error_bound():
    assert np.isclose(practice.training_error_bound([0.3, 0.2143, 0.1818]), 0.58, atol=0.01)
    assert np.isclose(practice.training_error_bound([0.5, 0.5]), 1.0)
    assert np.isclose(practice.training_error_bound([0.25]), 2 * np.sqrt(0.25 * 0.75))
