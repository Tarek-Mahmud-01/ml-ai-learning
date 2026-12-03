"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest
import xgboost as xgb

spec = importlib.util.spec_from_file_location("day32_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

HOURS = np.array([1, 2, 3, 4, 5, 6.0])
SCORE = np.array([2, 4, 5, 9, 10, 6.0])
G_SQUARED = 6.0 - SCORE                      # lesson section 2: g = F - y with F = 6 -> 4, 2, 1, -3, -4, 0


def test_gradients_hessians():
    g, h = practice.gradients_hessians([7.0, 2.0], [4.0, 5.0], "squared")
    assert np.allclose(g, [-3.0, 3.0]) and np.allclose(h, [1.0, 1.0])
    g, h = practice.gradients_hessians(np.array([1, 0]), np.array([0.0, 2.0]), "logistic")
    p = np.array([0.5, 1 / (1 + np.exp(-2.0))])
    assert np.allclose(g, [-0.5, p[1]], atol=1e-6)
    assert np.allclose(h, [0.25, p[1] * (1 - p[1])], atol=1e-6)
    g, h = practice.gradients_hessians(np.array([1, 1, 0]), np.zeros(3))                # default loss is squared
    assert np.allclose(g, [-1, -1, 0]) and np.allclose(h, 1.0)
    with pytest.raises(ValueError):
        practice.gradients_hessians([1.0], [0.0], "huber")


def test_leaf_weight():
    assert np.isclose(practice.leaf_weight([4, 2, 1], [1, 1, 1], 0), -7 / 3)
    assert np.isclose(practice.leaf_weight([4, 2, 1], [1, 1, 1], 1), -1.75)
    assert np.isclose(practice.leaf_weight(np.array([4, 2, 1.0]), np.array([1, 1, 1.0]), 3), -7 / 6)
    assert np.isclose(practice.leaf_weight([-6.0], [4.0], 2.0), 1.0)                       # the lesson's quick check
    assert np.isclose(practice.leaf_weight([0.5, 0.5, 0.5], [0.25, 0.25, 0.25], 1.0), -1.5 / 1.75)   # log loss, p = 0.5


def test_split_gain():
    left, right = G_SQUARED[:3], G_SQUARED[3:]
    ones = np.ones(3)
    assert np.isclose(practice.split_gain(left, ones, right, ones, 1.0), 12.25)
    assert np.isclose(practice.split_gain(left, ones, right, ones, 0.0), 49 / 3)
    assert np.isclose(practice.split_gain(left, ones, right, ones, 1.0, gamma=2.0), 10.25)
    assert practice.split_gain(left, ones, right, ones, 1.0, gamma=13.0) < 0                  # gamma can make the gain negative
    # log loss, p = 0.5 for all six rows
    g = np.array([0.5, 0.5, 0.5])
    h = np.full(3, 0.25)
    assert np.isclose(practice.split_gain(g, h, -g, h, 1.0), 0.5 * 2 * 1.5 ** 2 / 1.75)


def test_best_cut_small():
    cut, gain = practice.best_cut(HOURS, G_SQUARED, np.ones(6), reg_lambda=1.0)
    assert np.isclose(cut, 3.5) and np.isclose(gain, 12.25)
    cut, gain = practice.best_cut(HOURS, G_SQUARED, np.ones(6), reg_lambda=0.0)
    assert np.isclose(cut, 3.5) and np.isclose(gain, 49 / 3)
    assert practice.best_cut(HOURS, G_SQUARED, np.ones(6), reg_lambda=1.0, gamma=13.0) is None   # 12.25 - 13 < 0
    assert practice.best_cut([5, 5, 5], [1.0, -1.0, 2.0], [1.0, 1.0, 1.0]) is None               # one value: no cut
    cut, gain = practice.best_cut([1, 1, 2, 2], [-1.0, -1.0, 1.0, 1.0], [1.0] * 4, reg_lambda=0.0)
    assert np.isclose(cut, 1.5) and np.isclose(gain, 0.5 * (4 / 2 + 4 / 2 - 0))


def test_best_cut_like_xgboost():
    rng = np.random.default_rng(4)
    x = rng.normal(size=80)
    y = (x + rng.normal(0, 1.0, 80) > 0.3).astype(int)
    g, h = practice.gradients_hessians(y, np.zeros(80), "logistic")                          # round 1: p = 0.5
    for reg_lambda in (0.0, 1.0, 5.0):
        cut, gain = practice.best_cut(x, g, h, reg_lambda=reg_lambda)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = xgb.XGBClassifier(n_estimators=1, max_depth=1, learning_rate=1.0, base_score=0.5, reg_lambda=reg_lambda,
                                      min_child_weight=0, tree_method="exact", random_state=0)
            model.fit(x.reshape(-1, 1), y)
        tree = model.get_booster().trees_to_dataframe()
        assert np.isclose(cut, float(tree.Split.iloc[0]), atol=1e-4)
        assert np.isclose(2 * gain, float(tree.Gain.iloc[0]), rtol=1e-3)                     # XGBoost prints the gain without the 1/2


def test_quantile_bins():
    assert practice.quantile_bins(np.arange(1, 11), 2).tolist() == [0] * 5 + [1] * 5
    assert practice.quantile_bins([0, 0, 0, 0, 0, 0, 1, 2, 3, 4], 4).tolist() == [0, 0, 0, 0, 0, 0, 1, 2, 2, 2]
    bins = practice.quantile_bins(np.random.default_rng(1).normal(size=1000), 10)
    assert bins.min() == 0 and bins.max() == 9
    assert np.bincount(bins).min() >= 95 and np.bincount(bins).max() <= 105                 # about 100 rows in each bin
    assert practice.quantile_bins([3.0, 1.0, 2.0], 3).tolist() == [2, 0, 1]                 # the order of the input is kept


def test_ordered_target_statistic():
    values = ["A", "A", "B", "A", "B", "A"]
    targets = [1, 0, 1, 1, 0, 1]
    assert np.allclose(practice.ordered_target_statistic(values, targets, prior=0.5, weight=1.0),
                       [0.5, 0.75, 0.5, 0.5, 0.75, 0.625])
    result = practice.ordered_target_statistic(values, targets, prior=0.2, weight=2.0)
    assert np.isclose(result[0], 0.2) and np.isclose(result[2], 0.2)                       # the first row of each value: the prior
    assert np.isclose(result[1], (1 + 2 * 0.2) / (1 + 2.0))
    assert np.isclose(result[5], (2 + 2 * 0.2) / (3 + 2.0))
    assert len(practice.ordered_target_statistic(["x"], [1])) == 1
