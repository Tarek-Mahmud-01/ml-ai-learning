"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

spec = importlib.util.spec_from_file_location("day33_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)


def test_majority_vote_accuracy():
    assert np.isclose(practice.majority_vote_accuracy(0.7, 3), 0.784)                       # lesson section 1
    assert np.isclose(practice.majority_vote_accuracy(0.7, 5), 0.83692)
    assert np.isclose(practice.majority_vote_accuracy(0.6, 5), 0.68256)
    assert np.isclose(practice.majority_vote_accuracy(0.5, 11), 0.5)
    assert np.isclose(practice.majority_vote_accuracy(1.0, 3), 1.0) and np.isclose(practice.majority_vote_accuracy(0.0, 3), 0.0)
    assert np.isclose(practice.majority_vote_accuracy(0.8, 1), 0.8)                         # one voter: no gain


def test_hard_vote():
    votes = np.array([[1, 0, 1, 2], [1, 1, 0, 2], [0, 0, 1, 1]])
    assert practice.hard_vote(votes).tolist() == [1, 0, 1, 2]
    # weights: the first model counts as much as the other two together
    assert practice.hard_vote(votes, weights=[2, 1, 1]).tolist() == [1, 0, 1, 2]
    assert practice.hard_vote(np.array([[0, 1], [1, 0]])).tolist() == [0, 0]               # a tie: the smaller class wins
    assert practice.hard_vote(np.array([[0, 1], [1, 0]]), weights=[1, 3]).tolist() == [1, 0]
    # an answer with the right shape, and the classes 0, 1, 2
    rng = np.random.default_rng(0)
    many = rng.integers(0, 3, size=(5, 40))
    expected = [np.bincount(many[:, j], minlength=3).argmax() for j in range(40)]
    assert practice.hard_vote(many).tolist() == expected


def test_soft_vote():
    p = np.array([[0.90, 0.2], [0.40, 0.2], [0.45, 0.2]])
    assert np.allclose(practice.soft_vote(p), [0.5833333, 0.2])                              # lesson section 2
    assert np.allclose(practice.soft_vote(p, weights=[1, 0, 0]), [0.90, 0.2])
    assert np.allclose(practice.soft_vote(p, weights=[2, 1, 1]), [(1.8 + 0.4 + 0.45) / 4, 0.2])
    assert practice.soft_vote(p).shape == (2,)


def test_error_correlation():
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    same = np.array([1, 0, 0, 1, 1, 0, 0, 0])                                              # wrong on rows 1, 3, 6
    assert np.isclose(practice.error_correlation(y, same, same), 1.0)
    other = np.array([0, 1, 0, 0, 1, 1, 1, 0])                                             # wrong on rows 0, 5
    a = (same != y).astype(float)
    b = (other != y).astype(float)
    assert np.isclose(practice.error_correlation(y, same, other), np.corrcoef(a, b)[0, 1])
    assert practice.error_correlation(y, y, other) == 0.0                                   # never wrong: no correlation
    assert practice.error_correlation(y, 1 - y, other) == 0.0                               # always wrong: no correlation


def test_out_of_fold():
    X = np.arange(12, dtype=float).reshape(-1, 1)
    y = np.arange(12, dtype=float)
    fold = np.array([0, 1, 2] * 4)
    # a model that predicts the mean of its training y: every row gets the mean of the OTHER folds
    result = practice.out_of_fold(lambda Xt, yt, Xn: np.full(len(Xn), yt.mean()), X, y, fold)
    expected = np.array([y[fold != k].mean() for k in fold])
    assert np.allclose(result, expected)
    assert not np.allclose(result, y.mean())                                                # it is NOT the mean of all rows
    # the model sees only the training part, never the rows that it predicts
    seen = []

    def spy(Xt, yt, Xn):
        seen.append(set(Xt[:, 0]) & set(Xn[:, 0]))
        return np.zeros(len(Xn))

    practice.out_of_fold(spy, X, y, fold)
    assert seen == [set(), set(), set()]
    # a real model, in the original order
    rng = np.random.default_rng(1)
    Xr = rng.normal(size=(120, 3))
    yr = (Xr[:, 0] + rng.normal(0, 0.5, 120) > 0).astype(int)
    fr = np.arange(120) % 4
    p = practice.out_of_fold(lambda Xt, yt, Xn: LogisticRegression().fit(Xt, yt).predict_proba(Xn)[:, 1], Xr, yr, fr)
    row = 7
    one = LogisticRegression().fit(Xr[fr != fr[row]], yr[fr != fr[row]]).predict_proba(Xr[[row]])[0, 1]
    assert p.shape == (120,) and np.isclose(p[row], one)


def test_best_blend_weight():
    y = np.array([1, 1, 0, 0, 1, 0])
    good = np.array([0.9, 0.8, 0.1, 0.2, 0.7, 0.3])
    bad = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert practice.best_blend_weight(good, bad, y) == 1.0                                  # the good model alone
    assert practice.best_blend_weight(bad, good, y) == 0.0
    assert practice.best_blend_weight(good, good, y) == 0.0                                 # a tie: the first weight wins
    # two noisy models of the same strength: the best blend is in the middle
    rng = np.random.default_rng(2)
    yy = rng.integers(0, 2, 300)
    a = np.clip(yy * 0.6 + 0.2 + rng.normal(0, 0.3, 300), 0.01, 0.99)
    b = np.clip(yy * 0.6 + 0.2 + rng.normal(0, 0.3, 300), 0.01, 0.99)
    w = practice.best_blend_weight(a, b, yy, steps=21)
    losses = [log_loss(yy, np.clip(x * a + (1 - x) * b, 1e-12, 1 - 1e-12)) for x in np.linspace(0, 1, 21)]
    assert np.isclose(w, np.linspace(0, 1, 21)[int(np.argmin(losses))])
    assert 0.0 < w < 1.0
