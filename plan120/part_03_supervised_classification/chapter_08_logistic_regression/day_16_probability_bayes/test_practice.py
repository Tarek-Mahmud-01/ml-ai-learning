"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.naive_bayes import BernoulliNB

spec = importlib.util.spec_from_file_location("day16_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

MAIL = pd.read_csv(Path(__file__).parent / "datasets" / "spambase.csv")
TRAIN = MAIL.iloc[np.random.default_rng(42).permutation(len(MAIL))[:3220]]


def test_bayes():
    assert np.isclose(practice.bayes(0.01, 0.90, 0.05), 90 / 585)
    assert np.isclose(practice.bayes(0.30, 0.20, 0.20), 0.30)       # a useless clue changes nothing
    has, spam = TRAIN["word_freq_free"] > 0, TRAIN["class"] == 1
    mine = practice.bayes(spam.mean(), has[spam].mean(), has[~spam].mean())
    assert np.isclose(mine, spam[has].mean())                       # the same as counting


def test_update_many():
    result = practice.update_many(0.01, [(0.90, 0.05)] * 3)
    expected = []
    for k in (1, 2, 3):                                             # k positive tests at once
        top = 0.01 * 0.90 ** k
        expected.append(top / (top + 0.99 * 0.05 ** k))
    assert np.allclose(result, expected)
    forward = practice.update_many(0.4, [(0.6, 0.1), (0.4, 0.02), (0.6, 0.98)])
    backward = practice.update_many(0.4, [(0.6, 0.98), (0.4, 0.02), (0.6, 0.1)])
    assert np.isclose(forward[-1], backward[-1])                    # the order does not change the end
    assert list(practice.update_many(0.25, [])) == []


def test_word_likelihoods():
    has = [True, True, False, True, False]
    spam = [True, True, True, False, False]
    assert np.allclose(practice.word_likelihoods(has, spam), (2 / 3, 1 / 2))
    columns = ["word_freq_free", "word_freq_money"]
    model = BernoulliNB(alpha=1e-10, force_alpha=True).fit(TRAIN[columns] > 0, TRAIN["class"])
    for index, column in enumerate(columns):
        ours = practice.word_likelihoods(TRAIN[column] > 0, TRAIN["class"] == 1)
        library = np.exp(model.feature_log_prob_[::-1, index])     # row 1 is spam, row 0 is not
        assert np.allclose(ours, library, atol=1e-8)


def test_mean_and_variance():
    mean, variance = practice.mean_and_variance([1, 2, 3, 4, 5, 6], [1 / 6] * 6)
    assert np.isclose(mean, 3.5) and np.isclose(variance, 35 / 12)
    values, probs = [0, 1, 5], [0.5, 0.3, 0.2]
    library = stats.rv_discrete(values=(values, probs))
    assert np.allclose(practice.mean_and_variance(values, probs), (library.mean(), library.var()))


def test_count_picks():
    for n, k in [(4, 2), (5, 3), (10, 0), (10, 10), (52, 5)]:
        assert tuple(practice.count_picks(n, k)) == (math.perm(n, k), math.comb(n, k))


def test_binomial_pmf():
    for n, p in [(3, 0.5), (10, 0.3), (25, 0.9)]:
        for k in range(n + 1):
            assert np.isclose(practice.binomial_pmf(k, n, p), stats.binom.pmf(k, n, p))


def test_pi_from_points():
    x = np.array([0.0, 1.0, 0.5, 0.9])
    y = np.array([0.0, 1.0, 0.5, 0.9])
    assert np.isclose(practice.pi_from_points(x, y), 2.0)           # two of four points are inside
    rng = np.random.default_rng(1)
    x, y = rng.random(200_000), rng.random(200_000)
    assert abs(practice.pi_from_points(x, y) - math.pi) < 0.02


def test_markov_after():
    table = np.array([[0.9, 0.1], [0.5, 0.5]])
    start = np.array([1.0, 0.0])
    assert np.allclose(practice.markov_after(start, table, 0), [1.0, 0.0])
    assert np.allclose(practice.markov_after(start, table, 2), [0.86, 0.14])
    assert np.allclose(practice.markov_after(start, table, 100), [5 / 6, 1 / 6])
    assert np.allclose(start, [1.0, 0.0])                           # the input stays the same
    three = np.array([[0.2, 0.5, 0.3], [0.1, 0.8, 0.1], [0.4, 0.4, 0.2]])
    expected = np.array([0.0, 0.0, 1.0]) @ np.linalg.matrix_power(three, 7)
    assert np.allclose(practice.markov_after([0.0, 0.0, 1.0], three, 7), expected)
