"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.stats import norm
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

spec = importlib.util.spec_from_file_location("day35_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

LINE = np.array([0.0, 1.0, 2.5, 4.0, 5.0])


def test_gaussian_pdf():
    assert np.isclose(practice.gaussian_pdf(0.0, 0.0, 1.0), 0.3989422804)
    x = np.linspace(-3, 6, 25)
    assert np.allclose(practice.gaussian_pdf(x, 1.5, 2.0), norm.pdf(x, 1.5, 2.0))
    both = practice.gaussian_pdf(x[:, None], np.array([0.0, 3.0]), np.array([1.0, 2.0]))
    assert both.shape == (25, 2) and np.allclose(both[:, 1], norm.pdf(x, 3.0, 2.0))


def test_responsibilities():
    r = practice.responsibilities(LINE, np.array([1.0, 4.0]), np.array([1.0, 1.0]), np.array([0.5, 0.5]))
    assert r.shape == (5, 2)
    assert np.allclose(r.sum(axis=1), 1.0)
    assert np.allclose(r[:, 0], [0.9994, 0.9890, 0.5, 0.0110, 0.0006], atol=1e-4)
    r = practice.responsibilities(LINE, np.array([1.0, 4.0]), np.array([1.0, 2.0]), np.array([0.8, 0.2]))
    assert np.allclose(r.sum(axis=1), 1.0) and r[2, 0] > 0.5            # a bigger weight pulls the middle point


def test_m_step():
    r = practice.responsibilities(LINE, np.array([1.0, 4.0]), np.array([1.0, 1.0]), np.array([0.5, 0.5]))
    pi, mu, sigma = practice.m_step(LINE, r)
    assert np.allclose(pi, [0.5, 0.5])
    assert np.allclose(mu, [0.9143, 4.0857], atol=1e-4)
    assert np.allclose(sigma, [0.941, 0.941], atol=1e-3)


def test_log_likelihood_and_em():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0, 1.0, 240), rng.normal(4, 1.5, 160)]
    mu, sigma, pi = np.array([x.min(), x.max()]), np.array([1.0, 1.0]), np.array([0.5, 0.5])
    history = []
    for _ in range(300):
        history.append(practice.log_likelihood(x, mu, sigma, pi))
        pi, mu, sigma = practice.m_step(x, practice.responsibilities(x, mu, sigma, pi))
        if len(history) > 1 and history[-1] - history[-2] < 1e-10:
            break
    assert np.all(np.diff(history) > -1e-8)                                  # EM never lowers the log-likelihood
    theirs = GaussianMixture(2, tol=1e-9, max_iter=500, means_init=[[x.min()], [x.max()]]).fit(x.reshape(-1, 1))
    assert np.allclose(mu, theirs.means_.ravel(), atol=1e-3)
    assert np.allclose(sigma, np.sqrt(theirs.covariances_.ravel()), atol=1e-3)
    assert np.allclose(pi, theirs.weights_, atol=1e-3)
    assert np.isclose(history[-1], theirs.score(x.reshape(-1, 1)) * len(x), rtol=1e-6)


def test_adjusted_rand():
    assert np.isclose(practice.adjusted_rand([0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]), 0.32432432)
    assert np.isclose(practice.adjusted_rand([0, 0, 0, 1, 1, 1], [5, 5, 5, 9, 9, 9]), 1.0)       # other names, same groups
    assert np.isclose(practice.adjusted_rand([0, 0, 0, 1, 1, 1], [1, 1, 1, 0, 0, 0]), 1.0)
    rng = np.random.default_rng(3)
    for k in (2, 3, 5):
        truth, found = rng.integers(0, 3, 120), rng.integers(0, k, 120)
        assert np.isclose(practice.adjusted_rand(truth, found), adjusted_rand_score(truth, found))
    assert np.isclose(practice.adjusted_rand([0, 0, 0, 0], [1, 1, 1, 1]), 1.0)


def test_cluster_distance():
    a, b = np.array([[1.0], [2.0]]), np.array([[4.0]])
    assert np.isclose(practice.cluster_distance(a, b, "single"), 2.0)
    assert np.isclose(practice.cluster_distance(a, b, "complete"), 3.0)
    assert np.isclose(practice.cluster_distance(a, b, "average"), 2.5)
    assert np.isclose(practice.cluster_distance(a, b, "ward"), 2 * 1 / 3 * 2.5 ** 2)
    c, d = np.array([[0.0, 0.0], [3.0, 4.0]]), np.array([[6.0, 8.0]])
    assert np.isclose(practice.cluster_distance(c, d, "single"), 5.0)
    assert np.isclose(practice.cluster_distance(c, d, "complete"), 10.0)
    x = np.array([[1.0], [2.0], [4.0], [9.0], [13.0]])                      # the lesson points: scipy has the same merge heights
    assert np.isclose(linkage(x, "single")[-1, 2], practice.cluster_distance(x[:3], x[3:], "single"))
    assert np.isclose(linkage(x, "complete")[-1, 2], practice.cluster_distance(x[:3], x[3:], "complete"))


def test_dbscan_small():
    x = np.array([1, 1.5, 2, 3, 3.8, 9, 10, 10.4, 11, 20]).reshape(-1, 1)
    labels = practice.dbscan(x, 1.0, 3)
    assert labels.tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, -1]
    assert practice.dbscan(x, 10.0, 3).tolist() == [0] * 10
    assert practice.dbscan(np.array([[0.0], [5.0], [10.0]]), 1.0, 2).tolist() == [-1, -1, -1]


def test_dbscan_like_sklearn():
    moons, _ = make_moons(250, noise=0.07, random_state=1)
    blobs, _ = make_blobs(250, centers=3, cluster_std=0.5, random_state=2)
    for X, eps, min_pts in [(moons, 0.18, 5), (moons, 0.12, 4), (blobs, 0.5, 6)]:
        mine, theirs = practice.dbscan(X, eps, min_pts), DBSCAN(eps=eps, min_samples=min_pts).fit_predict(X)
        assert np.array_equal(mine == -1, theirs == -1)
        assert np.isclose(adjusted_rand_score(mine, theirs), 1.0)
