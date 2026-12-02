"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import entropy as scipy_entropy
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss as sklearn_log_loss
from sklearn.preprocessing import StandardScaler

spec = importlib.util.spec_from_file_location("day18_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

DATA = load_breast_cancer(as_frame=True)
X = DATA.data.to_numpy()
Y = (DATA.target == 0).astype(int).to_numpy()                  # 1 = malignant
ORDER = np.random.default_rng(42).permutation(len(Y))
TRAIN, VAL = ORDER[:398], ORDER[398:483]                       # the test rows are not used
Z = (X - X[TRAIN].mean(axis=0)) / X[TRAIN].std(axis=0)


def test_log_loss():
    assert np.isclose(practice.log_loss([1, 0, 1, 1], [0.9, 0.2, 0.6, 0.3]), 0.5108256)
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 200), rng.uniform(0.01, 0.99, 200)
    assert np.isclose(practice.log_loss(y, p), sklearn_log_loss(y, p))
    assert np.isclose(practice.log_loss([1, 1], [0.5, 0.5]), np.log(2))
    sure_and_wrong = practice.log_loss([1, 0], [0.0, 1.0])                  # p = 0 and p = 1: no infinity allowed
    assert np.isfinite(sure_and_wrong) and sure_and_wrong > 30


def test_entropy():
    assert np.isclose(practice.entropy([0.5, 0.5]), np.log(2))
    assert np.isclose(practice.entropy([0.9, 0.1]), 0.3250830)
    assert practice.entropy([1.0, 0.0]) == 0.0                              # 0 * ln 0 is 0, not nan
    p = np.array([0.2, 0.5, 0.3])
    assert np.isclose(practice.entropy(p), scipy_entropy(p))


def test_cross_entropy():
    assert np.isclose(practice.cross_entropy([0.9, 0.1], [0.5, 0.5]), np.log(2))
    assert np.isclose(practice.cross_entropy([0.9, 0.1], [0.8, 0.2]), 0.3617730)
    assert np.isclose(practice.cross_entropy([0.0, 1.0], [0.3, 0.7]), -np.log(0.7))   # one row of log loss
    p = [0.2, 0.5, 0.3]
    assert np.isclose(practice.cross_entropy(p, p), practice.entropy(p))              # believing the truth


def test_kl_divergence():
    p, q = np.array([0.9, 0.1]), np.array([0.8, 0.2])
    assert np.isclose(practice.kl_divergence(p, q), scipy_entropy(p, q))
    assert np.isclose(practice.kl_divergence(p, p), 0.0)
    assert practice.kl_divergence(p, [0.5, 0.5]) > 0
    assert not np.isclose(practice.kl_divergence(p, q), practice.kl_divergence(q, p))   # not symmetric


def test_coin_mle():
    grid = np.linspace(0.001, 0.999, 999)
    flips = [1] * 7 + [0] * 3
    assert np.isclose(practice.coin_mle(flips, grid), 0.7)
    assert np.isclose(practice.coin_mle(np.array([1, 1, 1]), grid), 0.999)           # all heads: the edge of the grid
    assert abs(practice.coin_mle(Y[TRAIN], grid) - Y[TRAIN].mean()) < 0.0006          # the share of malignant lumps


def test_gradient():
    x, y = np.array([[1.0], [2.0], [3.0], [4.0]]), np.array([0, 0, 1, 1])
    grad_w, grad_b = practice.gradient(x, y, np.zeros(1), 0.0)
    assert np.allclose(grad_w, [-0.5]) and np.isclose(grad_b, 0.0)
    rng = np.random.default_rng(1)
    rows, w, b, lam = rng.normal(size=(30, 3)), rng.normal(size=3), 0.3, 0.2
    labels = rng.integers(0, 2, 30)

    def objective(w_try, b_try):                                                     # what the gradient is the slope of
        p = expit(rows @ w_try + b_try)
        return -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)) + 0.5 * lam * np.sum(w_try ** 2)

    grad_w, grad_b = practice.gradient(rows, labels, w, b, lam)
    tiny = 1e-6
    for j in range(3):
        step = np.zeros(3)
        step[j] = tiny
        assert np.isclose(grad_w[j], (objective(w + step, b) - objective(w - step, b)) / (2 * tiny), atol=1e-6)
    assert np.isclose(grad_b, (objective(w, b + tiny) - objective(w, b - tiny)) / (2 * tiny), atol=1e-6)


def test_train_logistic():
    lam = 1 / 398                                                                    # the same as C = 1
    w, b, history = practice.train_logistic(Z[TRAIN], Y[TRAIN], alpha=2.0, steps=4000, lam=lam)
    library = LogisticRegression(C=1.0, tol=1e-12, max_iter=100_000).fit(Z[TRAIN], Y[TRAIN])
    assert np.allclose(w, library.coef_[0], atol=1e-3) and np.isclose(b, library.intercept_[0], atol=1e-3)
    assert np.allclose(expit(Z[VAL] @ w + b), library.predict_proba(Z[VAL])[:, 1], atol=1e-3)
    assert len(history) == 4001 and np.isclose(history[0], np.log(2))
    _, _, slow = practice.train_logistic(Z[TRAIN], Y[TRAIN], alpha=0.1, steps=50)       # no penalty, a small step
    assert np.all(np.diff(slow) < 1e-12) and slow[-1] < slow[0] - 0.3                # the loss only goes down


def test_standardize_like_train():
    z_train, z_val = practice.standardize_like_train(X[TRAIN], X[VAL])
    assert np.allclose(z_train.mean(axis=0), 0, atol=1e-9) and np.allclose(z_train.std(axis=0), 1)
    scaler = StandardScaler().fit(X[TRAIN])
    assert np.allclose(z_val, scaler.transform(X[VAL]))
    assert not np.allclose(z_val.mean(axis=0), 0, atol=1e-3)                          # scaled with TRAINING numbers
