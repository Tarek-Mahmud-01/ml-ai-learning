"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from scipy import stats

spec = importlib.util.spec_from_file_location("day3_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

X = np.array([1, 2, 3, 4, 5])
Y = np.array([2, 4, 5, 4, 5])
rng = np.random.default_rng(0)
BIG_X = rng.normal(50, 10, 200)
BIG_Y = 0.5 * BIG_X + rng.normal(0, 8, 200)


def test_covariance():
    assert np.isclose(practice.covariance(X, Y), 1.5)
    assert np.isclose(practice.covariance(BIG_X, BIG_Y), np.cov(BIG_X, BIG_Y)[0, 1])


def test_pearson_r():
    for a, b in [(X, Y), (BIG_X, BIG_Y), (BIG_X, -BIG_Y)]:
        assert np.isclose(practice.pearson_r(a, b), np.corrcoef(a, b)[0, 1])


def test_pearson_sums():
    for a, b in [(X, Y), (BIG_X, BIG_Y)]:
        expected = np.corrcoef(a, b)[0, 1]
        assert abs(practice.pearson_r_sums(a, b) - expected) < 1e-10


def test_spearman_r():
    for a, b in [(X, Y), (X, np.array([1, 4, 9, 16, 100])), (BIG_X, BIG_Y)]:
        assert np.isclose(practice.spearman_r(a, b), stats.spearmanr(a, b)[0])


def test_strongest_first():
    result = practice.strongest_first(["a", "b", "c", "d"], [0.2, -0.8, 0.5, 0.0])
    assert list(result) == ["b", "c", "a", "d"]
