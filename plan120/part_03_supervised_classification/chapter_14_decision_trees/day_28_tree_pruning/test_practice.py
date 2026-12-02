"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

spec = importlib.util.spec_from_file_location("day28_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

HOURS = np.arange(1, 9, dtype=float).reshape(-1, 1)
PASSED = np.array([0, 0, 0, 1, 0, 1, 1, 1])


def random_data(seed, n=160):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.7, n) > 0).astype(int)
    return X, y


def test_best_split_small():
    column, cut, gain = practice.best_split(HOURS, PASSED)
    assert column == 0 and np.isclose(cut, 3.5) and np.isclose(gain, 0.3)
    column, cut, gain = practice.best_split(np.array([[7.0, 1], [7.0, 2], [7.0, 3], [7.0, 4]]), np.array([0, 0, 1, 1]))
    assert column == 1 and np.isclose(cut, 2.5) and np.isclose(gain, 0.5)
    assert practice.best_split(np.full((4, 2), 5.0), np.array([0, 1, 0, 1])) is None


def test_best_split_like_sklearn():
    X, y = random_data(3)
    for min_leaf in (1, 3, 20):
        column, cut, gain = practice.best_split(X, y, min_leaf=min_leaf)
        stump = DecisionTreeClassifier(max_depth=1, min_samples_leaf=min_leaf, random_state=0).fit(X, y)
        assert column == stump.tree_.feature[0]
        assert np.isclose(cut, stump.tree_.threshold[0], rtol=1e-4, atol=1e-4)
        left = X[:, column] <= cut
        assert left.sum() >= min_leaf and (~left).sum() >= min_leaf


def test_mytree_like_sklearn():
    X, y = random_data(5)
    rng = np.random.default_rng(99)
    fresh = rng.normal(size=(300, 3))
    for max_depth, min_leaf in [(3, 1), (None, 10), (5, 4)]:
        mine = practice.MyTree(max_depth=max_depth, min_leaf=min_leaf).fit(X, y)
        theirs = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf, random_state=0).fit(X, y)
        assert mine.n_leaves() == theirs.get_n_leaves(), (max_depth, min_leaf)
        assert mine.depth() == theirs.get_depth(), (max_depth, min_leaf)
        assert np.array_equal(mine.predict(X), theirs.predict(X))
        assert (mine.predict(fresh) == theirs.predict(fresh)).mean() >= 0.98


def test_mytree_full():
    # a tree without limits ends with pure leaves, so it must get every training row right.
    # (Its size can differ a little from scikit-learn's: equal gains are broken in another way.)
    X, y = random_data(5)
    mine = practice.MyTree().fit(X, y)
    theirs = DecisionTreeClassifier(random_state=0).fit(X, y)
    assert np.array_equal(mine.predict(X), y)
    assert abs(mine.n_leaves() - theirs.get_n_leaves()) <= 3
    fresh = np.random.default_rng(99).normal(size=(300, 3))
    assert (mine.predict(fresh) == theirs.predict(fresh)).mean() >= 0.9


def test_mytree_small():
    full = practice.MyTree().fit(HOURS, PASSED)
    assert full.n_leaves() == 4 and full.depth() == 3
    assert full.predict(HOURS).tolist() == PASSED.tolist()
    limited = practice.MyTree(min_leaf=2).fit(HOURS, PASSED)
    assert limited.n_leaves() == 3
    assert limited.predict(HOURS).tolist() == [0, 0, 0, 0, 0, 1, 1, 1]
    stump = practice.MyTree(max_depth=0).fit(HOURS, PASSED)
    assert stump.n_leaves() == 1 and stump.depth() == 0


def test_cost_complexity():
    assert np.isclose(practice.cost_complexity([0, 0, 0, 0], [3, 1, 1, 3], 0.05), 0.2)
    assert np.isclose(practice.cost_complexity([0, 0.32], [3, 5], 0.2), 0.6)
    assert np.isclose(practice.cost_complexity([0.5], [8], 0.4), 0.9)
    assert np.isclose(practice.cost_complexity([0.5], [8], 0.0), 0.5)


def test_effective_alpha():
    assert np.isclose(practice.effective_alpha(0.125, 0.0, 2), 0.125)
    assert np.isclose(practice.effective_alpha(0.2, 0.0, 3), 0.1)
    assert np.isclose(practice.effective_alpha(0.5, 0.2, 2), 0.3)


def test_weakest_link():
    nodes = [("hours 4, 5", 0.125, 0.0, 2), ("hours 4 to 8", 0.2, 0.0, 3), ("root", 0.5, 0.0, 4)]
    assert practice.weakest_link(nodes) == "hours 4 to 8"
    assert practice.weakest_link([("a", 0.1, 0.0, 2), ("b", 0.2, 0.0, 3)]) == "a"          # a tie: the first one wins
    assert practice.weakest_link([("a", 0.5, 0.0, 2), ("b", 0.3, 0.1, 3)]) == "b"


def test_pick_alpha():
    alphas = [0.0, 0.001, 0.002, 0.004]
    assert practice.pick_alpha(alphas, [0.89, 0.91, 0.906, 0.85], [0.005] * 4) == 0.002
    assert practice.pick_alpha(alphas, [0.89, 0.91, 0.904, 0.85], [0.005] * 4) == 0.001
    assert practice.pick_alpha(alphas, [0.95, 0.91, 0.906, 0.85], [0.001] * 4) == 0.0
