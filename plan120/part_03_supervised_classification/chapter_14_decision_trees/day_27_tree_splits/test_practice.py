"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

spec = importlib.util.spec_from_file_location("day27_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

BAG = ["yes"] * 9 + ["no"] * 5
# the three groups of the question "outlook?" in the lesson (4 / 0, 3 / 2 and 2 / 3 yes / no)
OUTLOOK = [["yes"] * 3 + ["no"] * 2, ["yes"] * 4, ["yes"] * 2 + ["no"] * 3]


def test_gini():
    assert np.isclose(practice.gini(BAG), 0.4592, atol=1e-4)
    assert np.isclose(practice.gini(["a"] * 7), 0.0)
    assert np.isclose(practice.gini([0, 1] * 5), 0.5)
    assert np.isclose(practice.gini(np.array([0, 1, 2])), 2 / 3)


def test_entropy():
    assert np.isclose(practice.entropy(BAG), 0.9403, atol=1e-4)
    assert practice.entropy(["a"] * 7) == 0.0
    assert np.isclose(practice.entropy([0, 1] * 5), 1.0)
    assert np.isclose(practice.entropy(np.array([0, 1, 2])), np.log2(3))


def test_information_gain():
    assert np.isclose(practice.information_gain(BAG, OUTLOOK), 0.2467, atol=1e-4)
    assert np.isclose(practice.information_gain(BAG, OUTLOOK, "gini"), 0.1163, atol=1e-4)
    humidity = [["yes"] * 3 + ["no"] * 4, ["yes"] * 6 + ["no"] * 1]
    assert np.isclose(practice.information_gain(BAG, humidity, kind="entropy"), 0.1518, atol=1e-4)
    # one group that holds every row gives no gain
    assert np.isclose(practice.information_gain(BAG, [BAG]), 0.0)


def test_gain_ratio():
    assert np.isclose(practice.gain_ratio(BAG, OUTLOOK), 0.1564, atol=1e-4)
    one_each = [[label] for label in BAG]                       # an ID column: 14 groups of one row
    assert np.isclose(practice.gain_ratio(BAG, one_each), 0.9403 / np.log2(14), atol=1e-4)


def test_best_threshold():
    cut, gain = practice.best_threshold([1, 2, 3, 4, 5, 6], [0, 0, 0, 1, 0, 1], "gini")
    assert np.isclose(cut, 3.5) and np.isclose(gain, 0.2222, atol=1e-4)
    cut, gain = practice.best_threshold([6, 1, 5, 2, 4, 3], [1, 0, 0, 0, 1, 0], "gini")      # the same rows, mixed up
    assert np.isclose(cut, 3.5)
    cut, gain = practice.best_threshold([1, 2, 3, 4], [0, 0, 1, 1], "entropy")
    assert np.isclose(cut, 2.5) and np.isclose(gain, 1.0)
    assert practice.best_threshold([5, 5, 5, 5], [0, 1, 0, 1]) == (None, 0.0)
    rng = np.random.default_rng(1)
    x = rng.normal(size=120)
    y = (x + rng.normal(0, 0.5, 120) > 0.4).astype(int)
    for kind in ("gini", "entropy"):
        cut, gain = practice.best_threshold(x, y, kind)
        stump = DecisionTreeClassifier(max_depth=1, criterion=kind, random_state=0).fit(x.reshape(-1, 1), y)
        assert np.isclose(cut, stump.tree_.threshold[0], rtol=1e-4, atol=1e-4)


def test_variance_reduction():
    price = [10, 12, 11, 20, 22, 21]
    assert np.isclose(practice.variance_reduction(price, [[10, 12, 11], [20, 22, 21]]), 25.0)
    assert np.isclose(practice.variance_reduction(price, [[10, 12], [11, 20, 22, 21]]), 12.5)
    assert np.isclose(practice.variance_reduction(price, [price]), 0.0)


def test_best_split():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 4))
    y = (X[:, 2] + rng.normal(0, 0.4, 200) > 0.3).astype(int)
    for kind in ("gini", "entropy"):
        column, cut, gain = practice.best_split(X, y, kind)
        stump = DecisionTreeClassifier(max_depth=1, criterion=kind, random_state=0).fit(X, y)
        assert column == stump.tree_.feature[0] == 2
        assert np.isclose(cut, stump.tree_.threshold[0], rtol=1e-4, atol=1e-4)
        assert gain > 0.2
