"""Day 19 practice: softmax regression and multi-class measures.

How to work:
  1. Write ONE function at a time (start with softmax).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_19_softmax -k test_softmax

(-k test_softmax runs every test whose name starts like that, so it also runs
test_softmax_gradients. To run only the first one, end the command with
-k "test_softmax and not gradients".)

Use only NumPy. Do not call scipy.special or sklearn here. That is the practice.
In all functions, y holds class numbers 0, 1, ..., K-1.
"""

import numpy as np


def softmax(Z):
    """Probabilities for a 2-D array of scores: one row per example.

    Each row of the result is positive and adds to 1. It must also work for
    very large scores such as 1000.
    Hint: first subtract Z.max(axis=1, keepdims=True), then np.exp, then
    divide each row by its sum.
    """
    raise NotImplementedError("TODO: write softmax")


def cross_entropy_from_scores(Z, y):
    """Mean cross-entropy, calculated DIRECTLY from the scores.

    For each row, with m = the largest score in that row:
        loss = ln(sum of e^(z - m)) - (z_true - m)
    Return one number: the mean over the rows. It must stay finite even when
    the true class has a probability so small that the computer stores it as 0.
    Hint: shifted[np.arange(len(y)), y] picks the true class in each row.
    """
    raise NotImplementedError("TODO: write cross_entropy_from_scores")


def softmax_gradients(X, y, W, b, C):
    """Return (grad_W, grad_b) of J = mean cross-entropy + sum(W**2) / (2*C*n).

    X is n x d, W is d x K, b has K numbers, n is the number of rows.
    The intercepts b are NOT penalized.
    Hint: P = softmax(X @ W + b); Y = np.eye(len(b))[y] (one-hot).
    """
    raise NotImplementedError("TODO: write softmax_gradients")


def fit_softmax(X, y, n_classes, C=1.0, alpha=0.5, beta=0.0, steps=2000):
    """Train softmax regression with gradient descent and momentum. Return (W, b).

    Start with W = zeros (d x K) and b = zeros (K). In each step:
        v = beta * v + gradient          (v starts at 0; one v for W, one for b)
        weights = weights - alpha * v
    With beta = 0 this is plain gradient descent.
    Hint: use your softmax_gradients function.
    """
    raise NotImplementedError("TODO: write fit_softmax")


def ovr_probabilities(binary_probs):
    """Turn One-vs-Rest outputs into probabilities that add to 1 in each row.

    binary_probs is n x K: column k is the yes-probability of model k.
    """
    raise NotImplementedError("TODO: write ovr_probabilities")


def precision_recall_per_class(y_true, y_pred, n_classes):
    """Return (precision, recall): two arrays with one number for each class.

    precision of k = correct predictions of k / all predictions of k
    recall of k    = correct predictions of k / all true rows of k
    If a denominator is 0, use 0.0 for that number.
    Hint: build the confusion matrix first (rows = truth, columns = prediction).
    """
    raise NotImplementedError("TODO: write precision_recall_per_class")


def most_confused_pair(cm):
    """Return (a, b, count) for the two classes with the most errors between them.

    cm is a square confusion matrix (rows = truth). The count of a pair is
    cm[a, b] + cm[b, a], and a < b. Return plain Python integers.
    You may assume there is one clear winner.
    """
    raise NotImplementedError("TODO: write most_confused_pair")
