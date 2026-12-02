"""Day 18 practice: log loss, entropy and logistic regression trained from scratch.

How to work:
  1. Write ONE function at a time (start with log_loss).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_18_log_loss_training -k test_log_loss

Use NumPy and scipy.special.expit. Do not use scikit-learn or scipy.stats here. The tests use them to check you.
Do not copy logistic_tools.py: it is the teacher's version, and writing your own is the practice.
All natural logs (np.log). Probabilities are numbers between 0 and 1.
"""

import numpy as np
from scipy.special import expit


def log_loss(y, p):
    """Mean log loss of probabilities p for labels y (0 or 1): -mean(y ln p + (1 - y) ln(1 - p)).

    Clip p to the range from 1e-15 to 1 - 1e-15 first, so that log(0) never happens.
    Hint: lesson section 3. np.clip, np.log, np.mean.
    """
    raise NotImplementedError("TODO: write log_loss")


def entropy(p):
    """Entropy -sum(p ln p) of a list of probabilities that adds to 1. Treat 0 * ln 0 as 0.

    Hint: lesson section 4. Use only the entries where p > 0.
    """
    raise NotImplementedError("TODO: write entropy")


def cross_entropy(p, q):
    """Cross-entropy -sum(p ln q): the truth is p, the belief is q. Entries where p = 0 add nothing.

    Hint: np.asarray, then mask the entries where p > 0.
    """
    raise NotImplementedError("TODO: write cross_entropy")


def kl_divergence(p, q):
    """KL divergence of the belief q from the truth p: cross_entropy(p, q) - entropy(p).

    Hint: use your two functions. It is never negative, and it is 0 only when q equals p.
    """
    raise NotImplementedError("TODO: write kl_divergence")


def coin_mle(flips, grid):
    """Return the bias p in `grid` with the largest log-likelihood for these coin flips (1 = heads, 0 = tails).

    Log-likelihood of p: heads * ln p + tails * ln(1 - p). Grid values lie strictly between 0 and 1.
    Hint: np.argmax over the grid. The answer should be close to the share of heads.
    """
    raise NotImplementedError("TODO: write coin_mle")


def gradient(Z, y, w, b, lam=0.0):
    """Gradient of the log loss (plus the L2 penalty 0.5 * lam * sum(w**2)) of logistic regression.

    Return (grad_w, grad_b). Z has one row for each example, y holds 0 and 1.
    grad_w = Z.T @ (p - y) / n + lam * w     grad_b = mean(p - y)     p = expit(Z @ w + b).
    The intercept b is not penalised. Hint: lesson section 6.
    """
    raise NotImplementedError("TODO: write gradient")


def train_logistic(Z, y, alpha, steps, lam=0.0):
    """Train logistic regression by gradient descent, starting from w = 0 and b = 0.

    Return (w, b, history). history[k] is the log loss (without the penalty) of the training rows
    after k steps, so it has steps + 1 numbers, and history[0] is ln 2.
    Hint: use your gradient and log_loss. Each step: w = w - alpha * grad_w, b = b - alpha * grad_b.
    """
    raise NotImplementedError("TODO: write train_logistic")


def standardize_like_train(X_train, X_other):
    """Scale both arrays with the mean and the standard deviation of X_train (np.std, ddof=0), column by column.

    Return (Z_train, Z_other). X_other must be scaled with the TRAINING numbers, not with its own.
    Hint: lesson section 7, and Day 11.
    """
    raise NotImplementedError("TODO: write standardize_like_train")
