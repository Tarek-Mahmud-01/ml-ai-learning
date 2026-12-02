"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax as scipy_softmax
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, precision_recall_fscore_support

spec = importlib.util.spec_from_file_location("day19_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)


def scores_and_labels(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 3, (20, 4)), rng.integers(0, 4, 20)


def wine():
    """The standardized wine training rows of the Day 1 split."""
    X, y = load_wine(return_X_y=True)
    train = np.random.default_rng(42).permutation(len(y))[:124]
    X = X[train]
    return (X - X.mean(axis=0)) / X.std(axis=0), y[train]


def objective(X, y, W, b, C):
    scores = X @ W + b
    log_p = scores - logsumexp(scores, axis=1, keepdims=True)
    return -log_p[np.arange(len(y)), y].mean() + np.sum(W ** 2) / (2 * C * len(y))


def test_softmax():
    Z, _ = scores_and_labels()
    assert np.allclose(practice.softmax(Z), scipy_softmax(Z, axis=1))
    big = np.array([[1000.0, 999.0, 998.0], [-1000.0, -1001.0, -1002.0]])
    result = practice.softmax(big)
    assert np.allclose(result, scipy_softmax(big, axis=1))
    assert np.allclose(result.sum(axis=1), 1)


def test_cross_entropy_from_scores():
    Z, y = scores_and_labels(1)
    assert np.isclose(practice.cross_entropy_from_scores(Z, y),
                      log_loss(y, scipy_softmax(Z, axis=1), labels=range(4)))
    hand = np.array([[2.0, 1.0, 0.0]])
    assert np.isclose(practice.cross_entropy_from_scores(hand, np.array([2])), 2.4076059644)
    hard = np.array([[0.0, 1000.0], [1000.0, 0.0]])
    assert np.isclose(practice.cross_entropy_from_scores(hard, np.array([0, 0])), 500.0)


def test_softmax_gradients():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(15, 3))
    y = rng.integers(0, 4, 15)
    W, b = rng.normal(size=(3, 4)), rng.normal(size=4)
    grad_W, grad_b = practice.softmax_gradients(X, y, W, b, 0.7)
    h = 1e-6
    for i in range(3):
        for k in range(4):
            step = np.zeros_like(W)
            step[i, k] = h
            numeric = (objective(X, y, W + step, b, 0.7) - objective(X, y, W - step, b, 0.7)) / (2 * h)
            assert np.isclose(grad_W[i, k], numeric, atol=1e-5)
    for k in range(4):
        step = h * np.eye(4)[k]
        numeric = (objective(X, y, W, b + step, 0.7) - objective(X, y, W, b - step, 0.7)) / (2 * h)
        assert np.isclose(grad_b[k], numeric, atol=1e-5)


def reference_steps(X, y, C, alpha, beta, steps):
    W, b = np.zeros((X.shape[1], 3)), np.zeros(3)
    v_w, v_b = 0, 0
    for _ in range(steps):
        error = scipy_softmax(X @ W + b, axis=1) - np.eye(3)[y]
        v_w = beta * v_w + X.T @ error / len(y) + W / (C * len(y))
        v_b = beta * v_b + error.mean(axis=0)
        W, b = W - alpha * v_w, b - alpha * v_b
    return W, b


def test_fit_softmax():
    X, y = wine()
    for beta in [0.0, 0.9]:                      # a few steps: the update rule must match exactly
        W, b = practice.fit_softmax(X, y, 3, C=1.0, alpha=0.1, beta=beta, steps=3)
        expected_W, expected_b = reference_steps(X, y, 1.0, 0.1, beta, 3)
        assert np.allclose(W, expected_W) and np.allclose(b, expected_b)
    W, b = practice.fit_softmax(X, y, 3, C=0.5, alpha=0.5, beta=0.0, steps=5000)
    library = LogisticRegression(C=0.5, max_iter=10000, tol=1e-10).fit(X, y)
    assert np.allclose(scipy_softmax(X @ W + b, axis=1), library.predict_proba(X), atol=1e-3)


def test_ovr_probabilities():
    result = practice.ovr_probabilities(np.array([[0.9, 0.6, 0.1], [0.2, 0.2, 0.1]]))
    assert np.allclose(result, [[0.5625, 0.375, 0.0625], [0.4, 0.4, 0.2]])


def test_precision_recall_per_class():
    y_true = np.array([0] * 10 + [1] * 8 + [2] * 7)
    y_pred = np.array([0] * 8 + [1] * 2 + [0] + [1] * 6 + [2] + [1] * 2 + [2] * 5)
    precision, recall = practice.precision_recall_per_class(y_true, y_pred, 3)
    assert np.isclose(precision[1], 0.60) and np.isclose(recall[1], 0.75)
    rng = np.random.default_rng(3)
    random_true, random_pred = rng.integers(0, 4, 100), rng.integers(0, 3, 100)   # class 3 never predicted
    expected = precision_recall_fscore_support(random_true, random_pred, labels=range(4), zero_division=0)
    precision, recall = practice.precision_recall_per_class(random_true, random_pred, 4)
    assert np.allclose(precision, expected[0]) and np.allclose(recall, expected[1])


def test_most_confused_pair():
    cm = np.array([[8, 4, 0], [1, 6, 1], [0, 2, 5]])
    assert tuple(practice.most_confused_pair(cm)) == (0, 1, 5)
    # the largest single cell (5) is not in the largest pair
    cm = np.array([[9, 3, 0], [3, 9, 0], [5, 0, 9]])
    assert tuple(practice.most_confused_pair(cm)) == (0, 1, 6)
    cm = np.array([[9, 0, 1], [0, 9, 4], [0, 3, 9]])
    assert tuple(practice.most_confused_pair(cm)) == (1, 2, 7)
