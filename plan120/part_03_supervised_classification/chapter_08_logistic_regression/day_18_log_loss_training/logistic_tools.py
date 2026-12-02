"""The two functions of lesson section 7, saved here so that later lesson blocks can import them.

They are the same code as in the lesson. Your own versions go in practice.py.
"""

import numpy as np
from scipy.special import expit


def mean_log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)                      # log(0) would be minus infinity
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def train_logistic(Z, y, alpha, steps, lam=0.0, tol=0.0):
    n = len(y)
    w, b, history = np.zeros(Z.shape[1]), 0.0, []
    for step in range(steps):
        p = expit(Z @ w + b)
        history.append(mean_log_loss(y, p))               # the log loss before this step
        grad_w, grad_b = Z.T @ (p - y) / n + lam * w, np.mean(p - y)       # lam * w is the L2 penalty
        if np.hypot(np.linalg.norm(grad_w), grad_b) < tol:
            break
        w, b = w - alpha * grad_w, b - alpha * grad_b
    return w, b, history
