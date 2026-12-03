"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("day36_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

POINTS = np.array([[1, 2], [2, 3], [3, 5], [4, 6]], dtype=float)
A22 = np.array([[3.0, 0.0], [4.0, 5.0]])


def random_table(seed, rows=120, columns=4):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, columns)) @ rng.normal(size=(columns, columns)) + rng.normal(size=columns) * 5


def test_eigenvalues_2x2():
    assert np.allclose(practice.eigenvalues_2x2([[2, 1], [1, 2]]), (3.0, 1.0))
    assert np.allclose(practice.eigenvalues_2x2([[4, 1], [2, 3]]), (5.0, 2.0))
    assert np.allclose(practice.eigenvalues_2x2([[2, 0], [1, 3]]), (3.0, 2.0))
    for seed in range(5):
        M = random_table(seed, rows=2, columns=2)
        M = M + M.T                                                     # a symmetric matrix has real eigenvalues
        assert np.allclose(practice.eigenvalues_2x2(M), np.sort(np.linalg.eigvalsh(M))[::-1])


def test_covariance_matrix():
    assert np.allclose(practice.covariance_matrix(POINTS), [[5 / 3, 7 / 3], [7 / 3, 10 / 3]])
    for seed in range(3):
        X = random_table(seed)
        assert np.allclose(practice.covariance_matrix(X), np.cov(X.T))
    assert np.allclose(practice.covariance_matrix(POINTS + 100.0), practice.covariance_matrix(POINTS))   # the mean does not matter


def test_power_iteration():
    value, v = practice.power_iteration(np.array([[2.0, 1.0], [1.0, 2.0]]), steps=60)
    assert np.isclose(value, 3.0) and np.isclose(np.linalg.norm(v), 1.0) and np.allclose(np.abs(v), [2 ** -0.5, 2 ** -0.5])
    C = np.cov(random_table(4).T)
    values, vectors = np.linalg.eigh(C)
    value, v = practice.power_iteration(C, steps=500)
    assert np.isclose(value, values[-1], rtol=1e-6)
    assert np.isclose(np.linalg.norm(v), 1.0) and abs(float(v @ vectors[:, -1])) > 0.99999


def test_rank_k_approx():
    A1 = practice.rank_k_approx(A22, 1)
    assert np.allclose(A1, [[1.5, 1.5], [4.5, 4.5]])
    assert np.isclose(np.linalg.norm(A22 - A1), np.sqrt(5))             # the error is the second singular value
    assert np.allclose(practice.rank_k_approx(A22, 2), A22)
    X = random_table(7, rows=30, columns=8)
    for k in (1, 3, 5):
        Ak = practice.rank_k_approx(X, k)
        assert np.linalg.matrix_rank(Ak) == k
        s = np.linalg.svd(X, compute_uv=False)
        assert np.isclose(np.linalg.norm(X - Ak), np.sqrt((s[k:] ** 2).sum()))      # Eckart-Young


def test_energy_kept():
    s = np.array([np.sqrt(45), np.sqrt(5)])
    assert np.isclose(practice.energy_kept(s, 1), 0.9) and np.isclose(practice.energy_kept(s, 2), 1.0)
    assert np.isclose(practice.energy_kept([10, 5, 2, 1], 2), 125 / 130)
    assert np.isclose(practice.energy_kept([10, 5, 2, 1], 0), 0.0)


def test_choose_k():
    s = [10, 5, 2, 1]                                                   # squares 100, 25, 4, 1: shares 0.769, 0.962, 0.992, 1
    assert practice.choose_k(s, 0.5) == 1
    assert practice.choose_k(s, 0.95) == 2
    assert practice.choose_k(s, 0.99) == 3
    assert practice.choose_k(s, 1.0) == 4
    assert practice.choose_k(np.sqrt([45, 5]), 0.9) == 1                # the share is exactly 0.9 at k = 1


def test_relative_error():
    A1 = practice.rank_k_approx(A22, 1)
    assert np.isclose(practice.relative_error(A22, A1), np.sqrt(5) / np.sqrt(50))
    assert np.isclose(practice.relative_error(A22, A22), 0.0)
    assert np.isclose(practice.relative_error(np.ones((2, 2)), np.zeros((2, 2))), 1.0)
