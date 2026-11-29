"""Checks for practice.py. Read them: each test says what correct code must do."""

import numpy as np
import pytest
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error

import practice as p

Y_TRUE = [100, 150, 200, 250, 300]
Y_PRED = [200, 200, 200, 200, 200]


@pytest.mark.parametrize("n", [10, 442, 1001])
def test_split_sizes_and_no_overlap(n):
    train, val, test = p.split_indices(n)
    assert len(train) == int(0.70 * n)
    assert len(val) == int(0.15 * n)
    # every row is used exactly once
    assert sorted(np.concatenate([train, val, test]).tolist()) == list(range(n))


def test_split_is_repeatable_and_shuffled():
    first = p.split_indices(442, seed=42)
    again = p.split_indices(442, seed=42)
    other = p.split_indices(442, seed=7)
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert not np.array_equal(first[0], other[0])
    assert not np.array_equal(first[0], np.arange(len(first[0])))


def test_mean_baseline():
    assert p.mean_baseline(Y_TRUE) == pytest.approx(200)


def test_mae_by_hand():
    assert p.mae(Y_TRUE, Y_PRED) == pytest.approx(60)


def test_mse_by_hand():
    assert p.mse(Y_TRUE, Y_PRED) == pytest.approx(5000)


def test_rmse_by_hand():
    assert p.rmse(Y_TRUE, Y_PRED) == pytest.approx(70.7107, abs=1e-4)


def test_biggest_errors():
    worst = p.biggest_errors([10, 10, 10, 10], [11, 4, 19, 10], k=2)
    assert list(worst) == [2, 1]  # sizes 9 and 6: the sign must not matter


def test_matches_sklearn_on_real_data():
    y = load_diabetes().target
    train, val, _ = p.split_indices(len(y), seed=42)
    pred = np.full(len(val), p.mean_baseline(y[train]))
    assert p.mae(y[val], pred) == pytest.approx(mean_absolute_error(y[val], pred))
    assert p.mse(y[val], pred) == pytest.approx(mean_squared_error(y[val], pred))
    assert p.rmse(y[val], pred) == pytest.approx(75.30, abs=0.01)
