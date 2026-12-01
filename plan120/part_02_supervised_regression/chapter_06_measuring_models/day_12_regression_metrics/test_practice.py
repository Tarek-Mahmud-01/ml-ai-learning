"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm
from sklearn import metrics

spec = importlib.util.spec_from_file_location("day12_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

# the tiny table from the lesson
Y = [10, 20, 30, 40, 50]
P = [12, 18, 33, 37, 52]

# made-up regression data for testing, with 3 features
rng = np.random.default_rng(0)
FEATURES = rng.normal(size=(80, 3))
TARGET = 100 + FEATURES @ np.array([10.0, -5.0, 2.0]) + rng.normal(0, 8, 80)
FIT = sm.OLS(TARGET, sm.add_constant(FEATURES)).fit()
PRED = FIT.predict(sm.add_constant(FEATURES))


def test_mae():
    assert np.isclose(practice.mae(Y, P), 2.4)
    assert np.isclose(practice.mae(TARGET, PRED), metrics.mean_absolute_error(TARGET, PRED))


def test_rmse():
    assert np.isclose(practice.rmse(Y, P), np.sqrt(6))
    assert np.isclose(practice.rmse(TARGET, PRED), metrics.root_mean_squared_error(TARGET, PRED))


def test_r_squared():
    assert np.isclose(practice.r_squared(Y, P), 0.97)
    assert np.isclose(practice.r_squared(Y, [50, 40, 30, 20, 10]), -3.0)
    shifted = PRED + 30                       # a bad model: R2 can be negative
    assert np.isclose(practice.r_squared(TARGET, shifted), metrics.r2_score(TARGET, shifted))


def test_adjusted_r_squared():
    assert np.isclose(practice.adjusted_r_squared(Y, P, 1), 0.96)
    assert np.isclose(practice.adjusted_r_squared(TARGET, PRED, 3), FIT.rsquared_adj)
    with pytest.raises(ValueError):
        practice.adjusted_r_squared(Y, P, 4)


def test_residual_standard_error():
    assert np.isclose(practice.residual_standard_error(Y, P, 1), np.sqrt(10))
    assert np.isclose(practice.residual_standard_error(TARGET, PRED, 3), np.sqrt(FIT.mse_resid))


def test_mape():
    assert np.isclose(practice.mape(Y, P), 10.3)
    expected = 100 * metrics.mean_absolute_percentage_error(TARGET, PRED)
    assert np.isclose(practice.mape(TARGET, PRED), expected)
    with pytest.raises(ValueError):
        practice.mape([0, 100], [1, 100])


def test_wape():
    assert np.isclose(practice.wape(Y, P), 8.0)
    expected = 100 * np.abs(TARGET - PRED).sum() / np.abs(TARGET).sum()
    assert np.isclose(practice.wape(TARGET, PRED), expected)


def test_asymmetric_cost():
    assert np.isclose(practice.asymmetric_cost([10, 10], [8, 13], 3, 1), (6 + 3) / 2)
    for under, over in [(3, 1), (1, 1), (1, 4)]:
        alpha = under / (under + over)
        expected = (under + over) * metrics.mean_pinball_loss(TARGET, PRED + 4, alpha=alpha)
        assert np.isclose(practice.asymmetric_cost(TARGET, PRED + 4, under, over), expected)
