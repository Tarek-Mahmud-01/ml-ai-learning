"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.feature_selection import VarianceThreshold, chi2
from sklearn.metrics import mutual_info_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

spec = importlib.util.spec_from_file_location("day38_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)


def test_variance_filter():
    X = np.array([[1.0, 5.0, 0.0], [1.0, 7.0, 0.1], [1.0, 9.0, 0.0], [1.0, 5.0, 0.1]])
    assert practice.variance_filter(X, 0.0).tolist() == [False, True, True]       # a constant column has variance 0
    assert practice.variance_filter(X, 0.001).tolist() == [False, True, True]        # the third column has variance 0.0025
    assert practice.variance_filter(X, 0.01).tolist() == [False, True, False]
    assert practice.variance_filter(X, 1.0).tolist() == [False, True, False]
    rng = np.random.default_rng(0)
    big = rng.normal(0, [0.1, 1, 3, 0.01], size=(80, 4))
    for limit in (0.0, 0.05, 1.0):
        assert practice.variance_filter(big, limit).tolist() == VarianceThreshold(limit).fit(big).get_support().tolist()


def test_mutual_information():
    x = np.array([1] * 50 + [0] * 50)
    y = np.array([1] * 40 + [0] * 10 + [1] * 10 + [0] * 40)
    assert np.isclose(practice.mutual_information(x, y), 0.19274, atol=1e-4)           # the table of lesson section 4
    independent = np.array([1] * 25 + [0] * 25 + [1] * 25 + [0] * 25)
    assert np.isclose(practice.mutual_information(x, independent), 0.0)
    assert np.isclose(practice.mutual_information(x, x), np.log(2))                  # a copy: ln 2 for a 50/50 column
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 4, 300), rng.integers(0, 3, 300)
    assert np.isclose(practice.mutual_information(a, b), mutual_info_score(a, b))


def test_chi2_scores():
    x, label = np.array([[1], [1], [0], [1], [0], [0]]), np.array([1, 1, 1, 0, 0, 0])
    assert np.allclose(practice.chi2_scores(x, label), [1 / 3])
    assert np.allclose(practice.chi2_scores(label.reshape(-1, 1), label), [3.0])
    rng = np.random.default_rng(2)
    X, y = rng.integers(0, 6, size=(120, 5)).astype(float), rng.integers(0, 3, 120)
    assert np.allclose(practice.chi2_scores(X, y), chi2(X, y)[0])


def test_vif():
    rng = np.random.default_rng(3)
    a = rng.normal(size=500)
    two = np.column_stack([a, 0.9 * a + np.sqrt(1 - 0.81) * rng.normal(size=500)])
    r = np.corrcoef(two.T)[0, 1]
    assert np.allclose(practice.vif(two), 1 / (1 - r ** 2))                          # two columns: 1 / (1 - r squared)
    X = rng.normal(size=(200, 4))
    X[:, 3] = X[:, 0] + 0.3 * X[:, 1] + 0.2 * rng.normal(size=200)
    expected = [variance_inflation_factor(np.column_stack([np.ones(200), X]), j + 1) for j in range(4)]
    assert np.allclose(practice.vif(X), expected)


def test_forward_selection():
    weights = {0: 0.1, 1: 0.5, 2: 0.3, 3: 0.5}
    first = practice.forward_selection(lambda cols: sum(weights[c] for c in cols), 4, 3)
    assert first == [1, 3, 2]                                                        # a tie between 1 and 3: the smaller wins
    table = {frozenset([0]): 0.2, frozenset([1]): 0.2, frozenset([2]): 0.5, frozenset([3]): 0.1,
             frozenset([2, 0]): 0.55, frozenset([2, 1]): 0.55, frozenset([2, 3]): 0.5}
    calls = []

    def score(cols):
        calls.append(list(cols))
        return table[frozenset(cols)]

    assert practice.forward_selection(score, 4, 2) == [2, 0]                          # greedy: the best single column first
    assert len(calls) == 4 + 3                                                       # 4 columns at step 1, 3 at step 2


def test_jaccard_stability():
    assert np.isclose(practice.jaccard_stability([{1, 2, 3}, {1, 2, 3}]), 1.0)
    assert np.isclose(practice.jaccard_stability([{1, 2}, {3, 4}]), 0.0)
    assert np.isclose(practice.jaccard_stability([{1, 2, 3}, {2, 3, 4}, {1, 2, 3}]), (0.5 + 1.0 + 0.5) / 3)


def test_smallest_within():
    assert practice.smallest_within([1, 2, 5, 10], [0.90, 0.95, 0.99, 0.995], 0.01) == 5
    assert practice.smallest_within([1, 2, 5, 10], [0.90, 0.95, 0.99, 0.995], 0.0) == 10
    assert practice.smallest_within([10, 5, 2, 1], [0.995, 0.99, 0.95, 0.90], 0.05) == 2          # sizes in any order
    assert practice.smallest_within([3, 8], [0.9, 0.9], 0.0) == 3
