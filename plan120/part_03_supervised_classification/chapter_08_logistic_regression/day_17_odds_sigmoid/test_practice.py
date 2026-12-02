"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

spec = importlib.util.spec_from_file_location("day17_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

DATA = load_breast_cancer(as_frame=True)
X = DATA.data[["mean radius", "mean texture"]].to_numpy()
Y = (DATA.target == 0).astype(int).to_numpy()                  # 1 = malignant
ORDER = np.random.default_rng(42).permutation(len(Y))
TRAIN, VAL = ORDER[:398], ORDER[398:483]                       # the test rows are not used
MODEL = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[TRAIN], Y[TRAIN])
W, B = MODEL.coef_[0], MODEL.intercept_[0]


def test_odds():
    assert np.isclose(practice.odds(0.75), 3.0)
    assert np.isclose(practice.odds(0.5), 1.0)
    p = np.array([0.01, 0.1, 0.25, 0.9, 0.99])
    assert np.allclose(practice.odds(p), p / (1 - p))
    assert np.allclose(practice.odds(p) / (1 + practice.odds(p)), p)       # and back


def test_log_odds():
    assert np.isclose(practice.log_odds(0.5), 0.0)
    p = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
    assert np.allclose(practice.log_odds(p), logit(p))
    assert np.allclose(practice.log_odds(p), -practice.log_odds(1 - p))    # symmetric


def test_sigmoid():
    z = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
    assert np.allclose(practice.sigmoid(z), expit(z))
    assert np.isclose(practice.sigmoid(0.0), 0.5)
    assert np.allclose(practice.sigmoid(-z), 1 - practice.sigmoid(z))
    with np.errstate(over="raise", invalid="raise", divide="raise"):       # an overflow would raise an error
        big = practice.sigmoid(np.array([1000.0, -1000.0, 40.0, -745.0]))
        assert np.allclose(big, [1.0, 0.0, 1.0, 0.0])
        assert not np.isnan(big).any()
        assert practice.sigmoid(-1000.0) == 0.0


def test_predict_proba():
    two = practice.predict_proba(np.array([[15.0, 20.0], [17.0, 22.0]]), np.array([1.0, 0.2]), -19.0)
    assert np.allclose(two, [0.5, 0.9168], atol=1e-4)
    mine = practice.predict_proba(X[VAL], W, B)
    assert mine.shape == (len(VAL),)
    assert np.allclose(mine, MODEL.predict_proba(X[VAL])[:, 1])


def test_predict_label():
    on_the_limit = practice.predict_label(np.array([[15.0, 5.0]]), np.array([1.0, 0.5]), -17.5)
    assert list(on_the_limit) == [1]                                       # z = 0, so p = 0.5
    labels = practice.predict_label(X[VAL], W, B)
    assert np.issubdtype(np.asarray(labels).dtype, np.integer)
    assert np.array_equal(labels, MODEL.predict(X[VAL]))
    stricter = practice.predict_label(X[VAL], W, B, limit=0.9)
    assert stricter.sum() < labels.sum()
    assert np.array_equal(stricter, (MODEL.predict_proba(X[VAL])[:, 1] >= 0.9).astype(int))


def test_odds_ratio():
    assert np.isclose(practice.odds_ratio(0.0), 1.0)
    assert np.allclose(practice.odds_ratio(np.array([1.1054, -0.7])), [3.0200, 0.4966], atol=1e-3)
    low = MODEL.predict_proba([[15.0, 20.0]])[0, 1]
    high = MODEL.predict_proba([[16.0, 20.0]])[0, 1]
    real = (high / (1 - high)) / (low / (1 - low))                         # one more unit of radius
    assert np.isclose(practice.odds_ratio(W)[0], real)


def test_boundary_x2():
    assert np.isclose(practice.boundary_x2(15.0, np.array([1.0, 0.2]), -19.0), 20.0)
    for radius in [10.0, 14.0, 18.0]:
        texture = practice.boundary_x2(radius, W, B)
        assert np.isclose(MODEL.predict_proba([[radius, texture]])[0, 1], 0.5)
    several = practice.boundary_x2(np.array([14.0, 15.0, 16.0]), np.array([1.0, 0.2]), -19.0)
    assert np.allclose(several, [25.0, 20.0, 15.0])


def test_baseline_accuracy():
    assert np.isclose(practice.baseline_accuracy([0, 0, 1], [0, 1, 0, 0]), 0.75)
    assert np.isclose(practice.baseline_accuracy([1, 1, 0], [0, 1, 0, 0]), 0.25)
    assert np.isclose(practice.baseline_accuracy([0, 1], [1, 1, 0, 1]), 0.75)    # a tie answers 1
    assert np.isclose(practice.baseline_accuracy(Y[TRAIN], Y[VAL]), 56 / 85)
