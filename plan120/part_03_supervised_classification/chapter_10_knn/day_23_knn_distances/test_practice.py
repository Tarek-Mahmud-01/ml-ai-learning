"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial import distance
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location("day23_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

# breast cancer, split like Day 1 (seed 42), scaled with training rows only. 1 = malignant.
X, target = load_breast_cancer(return_X_y=True)
Y = (target == 0).astype(int)
ORDER = np.random.default_rng(42).permutation(len(Y))
TRAIN, VAL = ORDER[:398], ORDER[398:483]
SCALER = StandardScaler().fit(X[TRAIN])
XTR, XVA = SCALER.transform(X[TRAIN]), SCALER.transform(X[VAL])
YTR, YVA = Y[TRAIN], Y[VAL]


def test_minkowski_distance():
    a, b = [1, 1], [4, 5]
    assert np.isclose(practice.minkowski_distance(a, b, 1), 7)
    assert np.isclose(practice.minkowski_distance(a, b, 2), 5)
    assert np.isclose(practice.minkowski_distance(a, b, 3), 91 ** (1 / 3))
    assert np.isclose(practice.minkowski_distance(a, b), 5)  # p = 2 is the default
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=30), rng.normal(size=30)
    for p in [1, 2, 3, 4.5]:
        assert np.isclose(practice.minkowski_distance(u, v, p), distance.minkowski(u, v, p=p))


def test_cosine_similarity():
    A, B, C = np.array([2, 1, 0]), np.array([8, 4, 0]), np.array([0, 1, 2])
    assert np.isclose(practice.cosine_similarity(A, B), 1.0)
    assert np.isclose(practice.cosine_similarity(A, C), 0.2)
    assert np.isclose(practice.cosine_similarity([1, 0], [0, 1]), 0.0)
    assert np.isclose(practice.cosine_similarity([1, 2], [-1, -2]), -1.0)
    rng = np.random.default_rng(1)
    u, v = rng.normal(size=30), rng.normal(size=30)
    assert np.isclose(practice.cosine_similarity(u, v), 1 - distance.cosine(u, v))


def test_nearest_rows():
    table = [[3, 3], [5, 0], [10, 10]]
    assert list(practice.nearest_rows(table, [0, 0], 2, p=2)) == [0, 1]   # 4.24 and 5
    assert list(practice.nearest_rows(table, [0, 0], 2, p=1)) == [1, 0]   # 5 and 6
    ties = [[1, 0], [0, 1], [-1, 0]]                                      # all at distance 1
    assert list(practice.nearest_rows(ties, [0, 0], 3)) == [0, 1, 2]
    found = practice.nearest_rows(XTR, XVA[0], 7)
    expected = KNeighborsClassifier(7).fit(XTR, YTR).kneighbors(XVA[:1], return_distance=False)[0]
    assert list(found) == list(expected)


def test_knn_classify():
    for k in [1, 5, 13, 50]:
        for p in [1, 2, 3]:
            for weighted in [False, True]:
                mine = practice.knn_classify(XTR, YTR, XVA, k, p=p, weighted=weighted)
                model = KNeighborsClassifier(k, p=p, weights="distance" if weighted else "uniform").fit(XTR, YTR)
                assert np.array_equal(mine, model.predict(XVA)), (k, p, weighted)


def test_knn_classify_ties_and_copies():
    table, labels = [[0], [1], [2], [3]], [7, 2, 2, 7]
    # query 1.5: the four distances are 1.5, 0.5, 0.5, 1.5, so k = 4 gives two votes each
    assert list(practice.knn_classify(table, labels, [[1.5]], 4)) == [2]      # the smallest label, not the first seen
    # exact copies decide alone when weights are 1 / d
    mine = practice.knn_classify(XTR, YTR, XTR[:20], 9, weighted=True)
    assert np.array_equal(mine, YTR[:20])
    model = KNeighborsClassifier(9, weights="distance").fit(XTR, YTR)
    assert np.array_equal(mine, model.predict(XTR[:20]))
    # 3 classes
    iris_like = np.array([[0.0], [0.1], [5.0], [5.1], [9.0], [9.1]])
    assert list(practice.knn_classify(iris_like, [0, 0, 1, 1, 2, 2], [[0.05], [5.05], [9.05]], 2)) == [0, 1, 2]


def test_knn_regress():
    Xd, yd = load_diabetes(return_X_y=True)
    order = np.random.default_rng(42).permutation(len(yd))
    tr, va = order[:309], order[309:375]
    for k in [1, 5, 25]:
        mine = practice.knn_regress(Xd[tr], yd[tr], Xd[va], k)
        expected = KNeighborsRegressor(k).fit(Xd[tr], yd[tr]).predict(Xd[va])
        assert np.allclose(mine, expected), k
    assert np.isclose(practice.knn_regress([[0], [1], [2], [10]], [10, 20, 30, 99], [[1]], 3)[0], 20)


def test_standardize():
    train, other = practice.standardize(X[TRAIN], X[VAL])
    assert np.allclose(train, XTR)
    assert np.allclose(other, XVA)
    # a column that never changes in training becomes zeros (no division by zero)
    a = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    b = np.array([[4.0, 5.0]])
    s_train, s_other = practice.standardize(a, b)
    assert np.allclose(s_train[:, 1], 0) and np.allclose(s_other[:, 1], 0)
    assert np.isfinite(s_train).all() and np.isclose(s_other[0, 0], (4 - 2) / np.sqrt(2 / 3))


def test_choose_k():
    ks = list(range(1, 32, 2))
    errors = {k: int(np.sum(KNeighborsClassifier(k).fit(XTR, YTR).predict(XVA) != YVA)) for k in ks}
    best = min(errors.values())
    expected = max(k for k in ks if errors[k] == best)       # fewest errors, ties go to the larger k
    assert practice.choose_k(XTR, YTR, XVA, YVA, ks) == expected
    # the answer is a value from the list, and k = 1 wins only if it is strictly best
    assert practice.choose_k(XTR, YTR, XVA, YVA, [1]) == 1


def test_box_side():
    assert np.isclose(practice.box_side(0.1, 1), 0.1)
    assert np.isclose(practice.box_side(0.1, 2), 0.3162, atol=1e-4)
    assert np.isclose(practice.box_side(0.1, 10), 0.7943, atol=1e-4)
    assert np.isclose(practice.box_side(0.1, 100), 0.9772, atol=1e-4)
    assert np.isclose(practice.box_side(0.25, 2), 0.5)
