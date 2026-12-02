"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

spec = importlib.util.spec_from_file_location("day25_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

# breast cancer, split like Day 1 (seed 42), scaled with training rows only. +1 = malignant, -1 = benign.
X, target = load_breast_cancer(return_X_y=True)
Y = np.where(target == 0, 1, -1)
ORDER = np.random.default_rng(42).permutation(len(Y))
TRAIN, VAL = ORDER[:398], ORDER[398:483]
SCALER = StandardScaler().fit(X[TRAIN])
XTR, XVA, YTR = SCALER.transform(X[TRAIN]), SCALER.transform(X[VAL]), Y[TRAIN]


def test_margin_width():
    assert np.isclose(practice.margin_width([1, 0]), 2.0)
    assert np.isclose(practice.margin_width([3, 4]), 0.4)
    assert np.isclose(practice.margin_width(np.array([0.5, 0.0, 0.0])), 4.0)


def test_hinge_loss():
    loss = practice.hinge_loss([1, 1, 1, -1], [2.0, 0.4, -0.5, -1.5])
    assert np.allclose(loss, [0.0, 0.6, 1.5, 0.0])
    assert np.allclose(practice.hinge_loss([-1], [0.0]), [1.0])         # on the boundary: loss 1


def test_svm_objective():
    rows, labels = np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([1, -1])
    assert np.isclose(practice.svm_objective([1.0, 0.0], 0.0, rows, labels, C=5), 0.5)           # no hinge loss
    assert np.isclose(practice.svm_objective([0.5, 0.0], 0.0, rows, labels, C=2), 0.125 + 2 * 1.0)
    w = np.linspace(-1, 1, 30)
    expected = 0.5 * w @ w + 3.0 * np.maximum(0, 1 - YTR * (XTR @ w + 0.2)).sum()
    assert np.isclose(practice.svm_objective(w, 0.2, XTR, YTR, C=3.0), expected)


def test_svm_subgradient():
    rows, labels = np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([1, -1])
    grad_w, grad_b = practice.svm_subgradient([0.5, 0.0], 0.0, rows, labels, C=2)     # both rows inside the margin
    assert np.allclose(grad_w, [0.5 - 2 * 1.0 - 2 * 1.0, 0.0]) and np.isclose(grad_b, 0.0)
    # finite differences at a point where no row sits exactly on a kink
    w, b = np.linspace(-0.3, 0.3, 30), 0.1
    grad_w, grad_b = practice.svm_subgradient(w, b, XTR, YTR, C=1.5)
    h = 1e-6
    for j in [0, 7, 29]:
        step = np.zeros(30)
        step[j] = h
        numeric = (practice.svm_objective(w + step, b, XTR, YTR, 1.5) - practice.svm_objective(w - step, b, XTR, YTR, 1.5)) / (2 * h)
        assert np.isclose(grad_w[j], numeric, rtol=1e-4, atol=1e-4)
    numeric_b = (practice.svm_objective(w, b + h, XTR, YTR, 1.5) - practice.svm_objective(w, b - h, XTR, YTR, 1.5)) / (2 * h)
    assert np.isclose(grad_b, numeric_b, rtol=1e-4, atol=1e-4)


def test_train_linear_svm():
    w, b = practice.train_linear_svm(XTR, YTR, C=1.0)
    library = SVC(kernel="linear", C=1.0).fit(XTR, YTR)
    best = practice.svm_objective(library.coef_[0], library.intercept_[0], XTR, YTR, 1.0)
    mine = practice.svm_objective(w, b, XTR, YTR, 1.0)
    assert mine <= 1.05 * best, (mine, best)                      # within 5 % of the best possible objective
    pred = np.where(XVA @ w + b >= 0, 1, -1)
    assert np.mean(pred == library.predict(XVA)) >= 0.97


def test_rbf_kernel_matrix():
    assert np.isclose(practice.rbf_kernel_matrix([[1, 2]], [[3, 1]], 0.5)[0, 0], np.exp(-2.5))
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(7, 3)), rng.normal(size=(5, 3))
    K = practice.rbf_kernel_matrix(A, B, 0.8)
    assert K.shape == (7, 5)
    assert np.allclose(K, rbf_kernel(A, B, gamma=0.8))
    assert np.allclose(np.diag(practice.rbf_kernel_matrix(A, A, 2.0)), 1.0)


def test_svm_decision():
    A, y = make_moons(n_samples=200, noise=0.25, random_state=1)
    model = SVC(kernel="rbf", C=3.0, gamma=0.7).fit(A[:150], y[:150])
    mine = practice.svm_decision(A[150:], model.support_vectors_, model.dual_coef_[0], model.intercept_[0], 0.7)
    assert np.allclose(mine, model.decision_function(A[150:]))
    assert np.array_equal((mine > 0).astype(int), model.predict(A[150:]))


def test_epsilon_insensitive_loss():
    loss = practice.epsilon_insensitive_loss([1.0, 2.0, 3.0], [1.05, 1.7, 2.2], 0.2)
    assert np.allclose(loss, [0.0, 0.1, 0.6])
    assert np.allclose(practice.epsilon_insensitive_loss([1.0, 2.0], [1.0, 2.0], 0.0), [0.0, 0.0])
