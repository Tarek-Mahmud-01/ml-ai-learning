"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.preprocessing import KBinsDiscretizer, MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

spec = importlib.util.spec_from_file_location("day11_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

rng = np.random.default_rng(0)
TRAIN = rng.lognormal(3, 0.8, 200)          # skewed numbers, made up for testing
NEW = np.concatenate([rng.lognormal(3, 0.8, 20), [0.0, 5000.0, -7.0]])
CONSTANT = np.full(10, 4.0)


def check_scaler(mine, library):
    for train, new in [(TRAIN, NEW), (-TRAIN, NEW), (CONSTANT, np.array([4.0, 6.0]))]:
        fitted = library().fit(train.reshape(-1, 1))
        expected = fitted.transform(new.reshape(-1, 1)).ravel()
        assert np.allclose(mine(train, new), expected)


def test_min_max_scale():
    assert np.allclose(practice.min_max_scale([2, 4, 6, 8, 30], [8, 40]), [6 / 28, 38 / 28])
    check_scaler(practice.min_max_scale, MinMaxScaler)


def test_standard_scale():
    check_scaler(practice.standard_scale, StandardScaler)


def test_robust_scale():
    assert np.allclose(practice.robust_scale([2, 4, 6, 8, 30], [8, 40]), [0.5, 8.5])
    check_scaler(practice.robust_scale, RobustScaler)


def test_max_abs_scale():
    check_scaler(practice.max_abs_scale, MaxAbsScaler)


def library_bins(strategy, extra):
    binner = KBinsDiscretizer(n_bins=4, encode="ordinal", strategy=strategy, subsample=None, **extra)
    return binner.fit(TRAIN.reshape(-1, 1))


def test_equal_width_edges():
    assert np.allclose(practice.equal_width_edges([1, 2, 3, 4, 5, 21], 2), [1, 11, 21])
    expected = library_bins("uniform", {}).bin_edges_[0]
    assert np.allclose(practice.equal_width_edges(TRAIN, 4), expected)


def test_equal_frequency_edges():
    assert np.allclose(practice.equal_frequency_edges([1, 2, 3, 4, 5, 21], 2), [1, 3.5, 21])
    expected = library_bins("quantile", {"quantile_method": "linear"}).bin_edges_[0]
    assert np.allclose(practice.equal_frequency_edges(TRAIN, 4), expected)


def test_assign_bins():
    result = practice.assign_bins([-5, 0, 9.9, 10, 19, 20, 99], [0, 10, 20])
    assert list(result) == [0, 0, 0, 1, 1, 1, 1]
    binner = library_bins("quantile", {"quantile_method": "linear"})
    expected = binner.transform(NEW.reshape(-1, 1)).ravel().astype(int)
    assert np.array_equal(practice.assign_bins(NEW, binner.bin_edges_[0]), expected)
