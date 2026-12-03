"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

spec = importlib.util.spec_from_file_location("day29_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)


def gini(y):
    p = np.bincount(y, minlength=2) / len(y)
    return 1 - float(np.sum(p ** 2))


class FakeRng:
    """Gives the numbers we choose, one for each call of uniform. A call with no number left is an error."""

    def __init__(self, numbers):
        self.numbers = list(numbers)
        self.calls = []

    def uniform(self, lo, hi):
        self.calls.append((lo, hi))
        return self.numbers.pop(0)


def test_variance_of_average():
    assert np.isclose(practice.variance_of_average(1.0, 0.0, 10), 0.1)
    assert np.isclose(practice.variance_of_average(1.0, 0.3, 100), 0.307)
    assert np.isclose(practice.variance_of_average(4.0, 0.5, 4), 2.5)
    assert np.isclose(practice.variance_of_average(1.0, 1.0, 50), 1.0)
    assert np.isclose(practice.variance_of_average(2.5, 0.2, 1), 2.5)


def test_expected_unique_share():
    assert np.isclose(practice.expected_unique_share(5), 1 - 0.8 ** 5)
    assert np.isclose(practice.expected_unique_share(10), 1 - 0.9 ** 10)
    assert abs(practice.expected_unique_share(1_000_000) - (1 - np.exp(-1))) < 1e-5


def test_bootstrap_rows():
    rows = np.asarray(practice.bootstrap_rows(5000, seed=3))
    assert rows.shape == (5000,) and rows.min() >= 0 and rows.max() <= 4999
    assert np.issubdtype(rows.dtype, np.integer)
    assert np.array_equal(rows, practice.bootstrap_rows(5000, seed=3))
    assert not np.array_equal(rows, practice.bootstrap_rows(5000, seed=4))
    assert abs(len(set(rows.tolist())) / 5000 - 0.632) < 0.02
    assert len(practice.bootstrap_rows(7, seed=0)) == 7


def test_forest_vote():
    votes = np.array([[1, 0, 1], [1, 0, 0], [0, 0, 1]])
    assert practice.forest_vote(votes).tolist() == [1, 0, 1]
    assert practice.forest_vote(np.array([[1, 0], [0, 1]])).tolist() == [0, 0]           # a tie goes to class 0
    assert practice.forest_vote(np.array([[1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 0]])).tolist() == [1, 1, 1, 0]


def test_oob_accuracy_by_hand():
    y = [1, 0, 1, 0, 1]
    predictions = np.array([[1, 0, 0, 1, 1],
                            [1, 1, 1, 0, 1],
                            [0, 0, 1, 0, 1]])
    used = [[0, 1, 4], [1, 2, 2, 4], [0, 3, 4]]                 # row 4 is used by every tree: it is ignored
    # row 0: tree 1 says 1 (right). row 1: tree 2 says 0 (right). row 2: trees 0 and 2 say 0 and 1: a tie, so 0 (wrong).
    # row 3: trees 0 and 1 say 1 and 0: a tie, so 0 (right).
    assert np.isclose(practice.oob_accuracy(predictions, used, y), 3 / 4)


def test_oob_accuracy_like_scikit_learn():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] + X[:, 1] + rng.normal(0, 0.8, 300) > 0).astype(int)
    bag = BaggingClassifier(DecisionTreeClassifier(random_state=0), n_estimators=31, oob_score=True, random_state=0).fit(X, y)
    predictions = np.array([tree.predict(X) for tree in bag.estimators_])
    mine = practice.oob_accuracy(predictions, bag.estimators_samples_, y)
    assert np.isclose(mine, bag.oob_score_)


def test_permutation_drop():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(600, 3))
    y = (X[:, 0] > 0).astype(int)
    before = X.copy()

    def predict(A):
        return (A[:, 0] > 0).astype(int)

    used = practice.permutation_drop(predict, X, y, 0, n_repeats=8, seed=0)
    assert 0.35 < used < 0.65, "the model uses column 0, so shuffling it must cost about half of the accuracy"
    assert practice.permutation_drop(predict, X, y, 1, n_repeats=8, seed=0) == 0.0
    assert practice.permutation_drop(predict, X, y, 2, n_repeats=1, seed=5) == 0.0
    assert np.array_equal(X, before), "do not change X"
    assert practice.permutation_drop(predict, X, y, 0, n_repeats=3, seed=1) == practice.permutation_drop(predict, X, y, 0, n_repeats=3, seed=1)


def test_extra_split_by_hand():
    X = np.array([[1.0], [2.0], [3.0], [4.0], [10.0]])
    y = np.array([0, 0, 1, 1, 1])
    fake = FakeRng([5.2])
    column, cut, gain = practice.extra_split(X, y, fake)
    assert column == 0 and np.isclose(cut, 5.2) and np.isclose(gain, 0.08)          # the example of lesson section 9
    assert fake.calls == [(1.0, 10.0)]
    fake = FakeRng([2.5])
    assert np.isclose(practice.extra_split(X, y, fake)[2], 0.48)                    # a lucky cut: both sides are pure


def test_extra_split_several_columns():
    X = np.array([[1.0, 7, 1], [2.0, 7, 1], [3.0, 7, 2], [4.0, 7, 2], [10.0, 7, 2]])
    y = np.array([0, 0, 1, 1, 1])
    fake = FakeRng([5.2, 1.5])                         # column 1 is constant: it must be skipped WITHOUT a draw
    column, cut, gain = practice.extra_split(X, y, fake)
    assert column == 2 and np.isclose(cut, 1.5) and np.isclose(gain, 0.48)
    assert fake.calls == [(1.0, 10.0), (1.0, 2.0)]
    tie = FakeRng([2.5, 1.5])                           # two cuts with the same gain 0.48: the first column wins
    assert practice.extra_split(np.c_[X[:, 0], X[:, 2]], y, tie)[0] == 0
    assert practice.extra_split(X[:, [0]], y, FakeRng([10.0])) is None             # the cut is the biggest value: everything goes left
    assert practice.extra_split(np.full((4, 2), 3.0), np.array([0, 1, 0, 1]), FakeRng([])) is None


def test_extra_split_real_rng():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 4))
    y = (X[:, 1] > 0.2).astype(int)
    column, cut, gain = practice.extra_split(X, y, np.random.default_rng(0))
    assert X[:, column].min() <= cut <= X[:, column].max()
    left = X[:, column] <= cut
    expected = gini(y) - (left.sum() * gini(y[left]) + (~left).sum() * gini(y[~left])) / len(y)
    assert np.isclose(gain, expected)
