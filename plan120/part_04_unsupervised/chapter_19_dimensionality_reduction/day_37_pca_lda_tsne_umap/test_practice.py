"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

spec = importlib.util.spec_from_file_location("day37_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

TINY = np.array([[1, 2], [2, 1], [3, 3], [4, 5], [5, 4]], dtype=float)       # the five points of lesson section 2
SQUARES = np.array([[0, 0], [4, 0], [0, 2], [4, 2], [0, 3], [4, 3], [0, 5], [4, 5]], dtype=float)
SQUARES_Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])


def random_table(seed=0, n=120):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 5)) @ rng.normal(size=(5, 5)) + rng.normal(5, 2, 5)


def random_classes(seed=1, per_class=40):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(shift, 1.0, size=(per_class, 4)) for shift in ([0, 0, 0, 0], [2, 1, 0, 0], [0, 2, 2, 0])])
    return X, np.repeat([0, 1, 2], per_class)


def test_pca_fit():
    mean, vectors, values = practice.pca_fit(TINY)
    assert np.allclose(mean, [3, 3])
    assert np.allclose(values, [4.5, 0.5])
    assert np.allclose(np.abs(vectors), 0.5 ** 0.5)
    assert np.allclose(vectors.T @ vectors, np.eye(2))                      # the axes are at right angles, length 1
    X = random_table()
    mean, vectors, values = practice.pca_fit(X)
    sk = PCA().fit(X)
    assert np.allclose(values, sk.explained_variance_)
    assert np.allclose(np.abs(vectors.T), np.abs(sk.components_))
    assert np.all(values[:-1] >= values[1:])
    for j in range(vectors.shape[1]):                                       # the sign rule
        assert vectors[np.argmax(np.abs(vectors[:, j])), j] > 0


def test_pca_transform():
    X = random_table()
    mean, vectors, values = practice.pca_fit(X)
    new = random_table(seed=7, n=10)
    Z = practice.pca_transform(new, mean, vectors, 3)
    assert Z.shape == (10, 3)
    assert np.allclose(np.abs(Z), np.abs(PCA(3).fit(X).transform(new)))
    assert np.allclose(practice.pca_transform(new[:1], mean, vectors, 3), Z[:1])      # one row alone: the mean is not re-learned


def test_pca_inverse():
    X = random_table()
    mean, vectors, values = practice.pca_fit(X)
    assert np.allclose(practice.pca_inverse(practice.pca_transform(X, mean, vectors, 5), mean, vectors), X)
    mean, vectors, values = practice.pca_fit(TINY)
    back = practice.pca_inverse(practice.pca_transform(TINY, mean, vectors, 1), mean, vectors)
    assert np.allclose(back, [[1.5, 1.5], [1.5, 1.5], [3, 3], [4.5, 4.5], [4.5, 4.5]])
    assert np.isclose(((TINY - back) ** 2).sum(), 4 * 0.5)                  # (n - 1) x the dropped eigenvalue


def test_components_for():
    assert practice.components_for([6, 3, 1], 0.8) == 2
    assert practice.components_for([6, 3, 1], 0.5) == 1
    assert practice.components_for([6, 3, 1], 0.95) == 3
    assert practice.components_for(np.array([5.0, 5.0]), 1.0) == 2
    mean, vectors, values = practice.pca_fit(random_table())
    k = practice.components_for(values, 0.9)
    share = np.cumsum(values) / values.sum()
    assert share[k - 1] >= 0.9 and (k == 1 or share[k - 2] < 0.9)


def test_scatter_matrices():
    within, between = practice.scatter_matrices(SQUARES, SQUARES_Y)
    assert np.allclose(within, [[32, 0], [0, 8]])
    assert np.allclose(between, [[0, 0], [0, 18]])
    X, y = random_classes()
    within, between = practice.scatter_matrices(X, y)
    centred = X - X.mean(axis=0)
    assert np.allclose(within + between, centred.T @ centred)               # total scatter = within + between


def test_lda_fit():
    vectors, values = practice.lda_fit(SQUARES, SQUARES_Y, 1)
    axis = vectors[:, 0] / np.linalg.norm(vectors[:, 0])
    assert np.allclose(np.abs(axis), [0, 1]) and np.isclose(values[0], 2.25)
    X, y = random_classes()
    vectors, values = practice.lda_fit(X, y, 2)
    assert vectors.shape == (4, 2) and values[0] >= values[1]
    sk = LinearDiscriminantAnalysis(solver="eigen").fit(X, y)
    assert np.allclose(values / values.sum(), sk.explained_variance_ratio_, atol=1e-8)         # 3 classes: 2 useful axes
    for j in range(2):                                                     # the same axes as scikit-learn, up to length and sign
        mine = vectors[:, j] / np.linalg.norm(vectors[:, j])
        theirs = sk.scalings_[:, j] / np.linalg.norm(sk.scalings_[:, j])
        assert np.isclose(abs(mine @ theirs), 1.0)


def test_kl_divergence():
    p = [0.6, 0.3, 0.1]
    assert np.isclose(practice.kl_divergence(p, [0.5, 0.3, 0.2]), 0.0400, atol=1e-4)
    assert np.isclose(practice.kl_divergence(p, [0.2, 0.3, 0.5]), 0.4982, atol=1e-4)
    assert np.isclose(practice.kl_divergence(p, p), 0.0)
    assert np.isclose(practice.kl_divergence([1.0, 0.0], [0.5, 0.5]), np.log(2))      # a term with p = 0 counts as 0
