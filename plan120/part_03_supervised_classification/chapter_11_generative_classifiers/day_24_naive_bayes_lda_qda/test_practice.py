"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location("day24_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

SPAM = ["free prize now", "win free cash"]
HAM = ["see you now", "call you later", "lunch now you"]

# word counts made up at random (30 words, 3 classes) and the wine data (13 numbers, 3 classes), split 70 / 30
rng = np.random.default_rng(0)
LABELS = rng.integers(0, 3, 240)
COUNTS = rng.poisson(1.0 + 0.8 * np.eye(3)[LABELS] @ rng.random((3, 30)))
X_WINE, Y_WINE = load_wine(return_X_y=True)
ORDER = np.random.default_rng(42).permutation(len(Y_WINE))
TRAIN, TEST = ORDER[:124], ORDER[124:]
SCALER = StandardScaler().fit(X_WINE[TRAIN])
ZTR, ZTE, YTR = SCALER.transform(X_WINE[TRAIN]), SCALER.transform(X_WINE[TEST]), Y_WINE[TRAIN]


def test_toy_spam_probability():
    assert np.isclose(practice.toy_spam_probability(SPAM, HAM, "free now you", alpha=1), 0.358, atol=5e-4)
    assert np.isnan(practice.toy_spam_probability(SPAM, HAM, "free now you", alpha=0))
    # "free prize" with alpha = 1, using exact fractions
    spam = Fraction(2, 5) * Fraction(3, 16) * Fraction(2, 16)
    ham = Fraction(3, 5) * Fraction(1, 19) * Fraction(1, 19)
    assert np.isclose(practice.toy_spam_probability(SPAM, HAM, "free prize", alpha=1), float(spam / (spam + ham)))
    # no smoothing: "free" was never seen in ham, so ham scores 0 and spam gets all of the probability
    assert practice.toy_spam_probability(SPAM, HAM, "free now", alpha=0) == 1.0
    # a repeated word counts each time, and a word outside the vocabulary is ignored
    a = practice.toy_spam_probability(SPAM, HAM, "free free", alpha=1)
    b = practice.toy_spam_probability(SPAM, HAM, "free free zebra", alpha=1)
    assert np.isclose(a, b) and a > practice.toy_spam_probability(SPAM, HAM, "free", alpha=1)


def test_softmax_rows():
    s = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [1000.0, 1001.0, 999.0]])
    p = practice.softmax_rows(s)
    assert np.allclose(p, softmax(s, axis=1))
    assert np.allclose(p.sum(axis=1), 1.0) and np.isfinite(p).all()


def test_multinomial_nb_scores():
    for alpha in [1.0, 0.1]:
        scores = practice.multinomial_nb_scores(COUNTS[:170], LABELS[:170], COUNTS[170:], alpha)
        expected = MultinomialNB(alpha=alpha).fit(COUNTS[:170], LABELS[:170]).predict_proba(COUNTS[170:])
        assert scores.shape == (70, 3)
        assert np.allclose(softmax(scores, axis=1), expected, atol=1e-10)


def test_gaussian_nb_scores():
    scores = practice.gaussian_nb_scores(ZTR, YTR, ZTE)
    expected = GaussianNB(var_smoothing=0).fit(ZTR, YTR).predict_proba(ZTE)
    assert scores.shape == (len(ZTE), 3)
    assert np.allclose(softmax(scores, axis=1), expected, atol=1e-8)


def test_class_covariance():
    assert np.allclose(practice.class_covariance(ZTR), np.cov(ZTR.T))
    tiny = np.array([[1.0, 1.0], [2.0, 3.0], [3.0, 2.0]])
    assert np.allclose(practice.class_covariance(tiny), [[1.0, 0.5], [0.5, 1.0]])


def test_lda_scores():
    scores = practice.lda_scores(ZTR, YTR, ZTE)
    expected = LinearDiscriminantAnalysis().fit(ZTR, YTR).predict_proba(ZTE)
    assert scores.shape == (len(ZTE), 3)
    assert np.allclose(softmax(scores, axis=1), expected, atol=1e-8)
    # the lesson's hand example: delta_0 = 5.9735, delta_1 = 3.3069
    two = practice.lda_scores([[1, 1], [2, 3], [3, 2], [5, 5], [6, 7], [7, 6]], [0, 0, 0, 1, 1, 1], [[4, 3]])
    assert np.allclose(two, [[5.9735, 3.3069]], atol=1e-4)


def test_qda_scores():
    for r in [0.0, 0.1, 0.5]:
        scores = practice.qda_scores(ZTR, YTR, ZTE, reg_param=r)
        expected = QuadraticDiscriminantAnalysis(reg_param=r).fit(ZTR, YTR).predict_proba(ZTE)
        assert scores.shape == (len(ZTE), 3)
        assert np.allclose(softmax(scores, axis=1), expected, atol=1e-7), r
