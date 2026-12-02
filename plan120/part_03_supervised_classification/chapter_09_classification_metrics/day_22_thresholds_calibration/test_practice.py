"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

spec = importlib.util.spec_from_file_location("day22_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

# the lesson's 10 made-up rows
P10 = np.array([0.1, 0.1, 0.2, 0.2, 0.3, 0.7, 0.8, 0.8, 0.9, 0.9])
Y10 = np.array([0, 0, 0, 1, 0, 1, 1, 0, 1, 1])


def random_data(seed, n=400):
    rng = np.random.default_rng(seed)
    p = rng.beta(0.6, 3, n)
    return (rng.random(n) < p).astype(int), p


def test_expected_cost():
    assert np.isclose(practice.expected_cost(Y10, (P10 >= 0.5).astype(int), 20, 200), 220)
    assert np.isclose(practice.expected_cost(Y10, (P10 >= 0.2).astype(int), 20, 200), 60)
    assert np.isclose(practice.expected_cost(Y10, np.zeros(10, dtype=int), 20, 200), 1000)
    assert np.isclose(practice.expected_cost(Y10, Y10, 20, 200), 0)


def test_cost_threshold():
    assert np.isclose(practice.cost_threshold(20, 200), 20 / 220)
    assert np.isclose(practice.cost_threshold(1, 1), 0.5)
    assert np.isclose(practice.cost_threshold(5, 1), 5 / 6)


def test_best_threshold():
    threshold, cost = practice.best_threshold(Y10, P10, 20, 200)
    assert np.isclose(threshold, 0.2) and np.isclose(cost, 60)
    for seed in range(3):
        y, p = random_data(seed)
        for cost_fp, cost_fn in [(20, 200), (1, 1), (50, 10)]:
            threshold, cost = practice.best_threshold(y, p, cost_fp, cost_fn)
            candidates = np.unique(np.r_[p, np.inf])
            costs = [cost_fp * ((p >= t) & (y == 0)).sum() + cost_fn * ((p < t) & (y == 1)).sum() for t in candidates]
            assert np.isclose(cost, min(costs))
            assert np.isclose(candidates[np.flatnonzero(np.isclose(costs, min(costs)))[-1]], threshold)
    # the best-scored row is a negative and a false alarm is very costly: "nobody is positive" wins
    threshold, cost = practice.best_threshold(np.array([0, 1, 1]), np.array([0.9, 0.5, 0.4]), 100, 1)
    assert threshold == np.inf and np.isclose(cost, 2)


def test_brier_score():
    assert np.isclose(practice.brier_score(Y10, P10), 0.158)
    y, p = random_data(5)
    assert np.isclose(practice.brier_score(y, p), brier_score_loss(y, p))


def test_calibration_table():
    mean_p, share, counts = practice.calibration_table(Y10, P10, n_bins=2)
    assert np.allclose(mean_p, [0.18, 0.82]) and np.allclose(share, [0.2, 0.8]) and list(counts) == [5, 5]
    y, p = random_data(6)
    p[:2] = [0.0, 1.0]                                                        # the two ends
    true, predicted = calibration_curve(y, p, n_bins=10, strategy="uniform")
    mean_p, share, counts = practice.calibration_table(y, p, n_bins=10)
    assert np.allclose(mean_p, predicted) and np.allclose(share, true)
    assert counts.sum() == len(y)
    mean_p, share, counts = practice.calibration_table(np.array([1, 0]), np.array([0.5, 0.5]), n_bins=2)
    assert list(counts) == [2]                                                # 0.5 is on the edge: upper bin


def test_expected_calibration_error():
    assert np.isclose(practice.expected_calibration_error(Y10, P10, n_bins=2), 0.02)
    y, p = random_data(7)
    bins = np.digitize(p, np.linspace(0, 1, 11)[1:-1])
    expected = sum((bins == b).mean() * abs(p[bins == b].mean() - y[bins == b].mean()) for b in np.unique(bins))
    assert np.isclose(practice.expected_calibration_error(y, p, 10), expected)
    assert np.isclose(practice.expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0]), 10), 0.0)
