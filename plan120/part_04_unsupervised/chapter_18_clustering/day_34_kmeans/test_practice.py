"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_samples

spec = importlib.util.spec_from_file_location("day34_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

SIX = np.array([[1, 1], [2, 1], [1, 3], [6, 5], [7, 7], [8, 6]], dtype=float)
BLOBS, _ = make_blobs(150, centers=3, cluster_std=1.2, random_state=4)


def test_assign_to_nearest():
    labels = practice.assign_to_nearest(SIX, SIX[[0, 1]])
    assert labels.tolist() == [0, 1, 0, 1, 1, 1]
    labels = practice.assign_to_nearest(np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 5.0]]), np.array([[0.0, 0.0], [4.0, 0.0]]))
    assert labels.tolist() == [0, 1, 0]
    assert practice.assign_to_nearest(np.array([[2.0, 0.0]]), np.array([[0.0, 0.0], [4.0, 0.0]])).tolist() == [0]   # a tie: the smaller number
    centres = BLOBS[[3, 40, 90]]
    assert np.array_equal(practice.assign_to_nearest(BLOBS, centres), cdist(BLOBS, centres).argmin(axis=1))


def test_update_centres():
    centres = practice.update_centres(SIX, np.array([0, 1, 0, 1, 1, 1]), SIX[[0, 1]])
    assert np.allclose(centres, [[1.0, 2.0], [5.75, 4.75]])
    kept = practice.update_centres(SIX, np.array([0, 0, 0, 0, 0, 0]), np.array([[3.0, 3.0], [9.0, 9.0]]))
    assert np.allclose(kept[1], [9.0, 9.0]) and np.allclose(kept[0], SIX.mean(axis=0))


def test_total_sse():
    assert np.isclose(practice.total_sse(SIX, np.array([0, 1, 0, 1, 1, 1]), SIX[[0, 1]]), 158.0)
    assert np.isclose(practice.total_sse(SIX, np.array([0, 1, 0, 1, 1, 1]), np.array([[1.0, 2.0], [5.75, 4.75]])), 43.5)
    km = KMeans(3, n_init=1, random_state=0).fit(BLOBS)
    assert np.isclose(practice.total_sse(BLOBS, km.labels_, km.cluster_centers_), km.inertia_)


def test_lloyd_six_points():
    labels, centres, j = practice.lloyd(SIX, SIX[[0, 1]])
    assert labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert np.allclose(centres, [[4 / 3, 5 / 3], [7.0, 6.0]])
    assert np.isclose(j, 22 / 3)


def test_lloyd_like_sklearn():
    for rows in ([0, 1, 2], [5, 60, 120], [10, 11, 12]):
        start = BLOBS[rows]
        labels, centres, j = practice.lloyd(BLOBS, start)
        theirs = KMeans(3, init=start, n_init=1, tol=0, max_iter=300, algorithm="lloyd").fit(BLOBS)
        assert np.array_equal(labels, theirs.labels_), rows
        assert np.allclose(centres, theirs.cluster_centers_), rows
        assert np.isclose(j, theirs.inertia_), rows


def test_plus_plus_chances():
    chances = practice.plus_plus_chances(SIX, SIX[[0]])
    assert np.allclose(chances, np.array([0, 1, 4, 41, 72, 74]) / 192)
    assert np.isclose(chances.sum(), 1.0)
    two = practice.plus_plus_chances(SIX, SIX[[0, 5]])          # the nearest of the two centres counts
    assert np.isclose(two.sum(), 1.0) and two[0] == 0 and two[5] == 0
    d2 = np.minimum(((SIX - SIX[0]) ** 2).sum(axis=1), ((SIX - SIX[5]) ** 2).sum(axis=1))
    assert np.allclose(two, d2 / d2.sum())


def test_silhouette_scores():
    x = np.array([[1.0], [2.0], [3.0], [8.0], [10.0]])
    labels = np.array([0, 0, 0, 1, 1])
    mine = practice.silhouette_scores(x, labels)
    assert np.allclose(mine, [0.8125, 6 / 7, 0.75, 2 / 3, 0.75])
    km = KMeans(3, n_init=1, random_state=0).fit(BLOBS)
    assert np.allclose(practice.silhouette_scores(BLOBS, km.labels_), silhouette_samples(BLOBS, km.labels_))
    alone = practice.silhouette_scores(np.array([[0.0], [1.0], [10.0]]), np.array([0, 0, 1]))
    assert alone[2] == 0


def test_best_k():
    assert practice.best_k([2, 3, 4, 5], [0.28, 0.27, 0.20, 0.20]) == 2
    assert practice.best_k([2, 3, 4, 5], [0.20, 0.31, 0.31, 0.25]) == 3
    assert practice.best_k(range(2, 5), [0.1, 0.2, 0.3]) == 4
