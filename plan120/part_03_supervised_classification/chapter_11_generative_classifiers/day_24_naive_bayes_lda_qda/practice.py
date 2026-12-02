"""Day 24 practice: Naive Bayes, LDA and QDA from scratch.

How to work:
  1. Write ONE function at a time (start with toy_spam_probability).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_11_generative_classifiers/day_24_naive_bayes_lda_qda -k test_toy_spam

Do not call MultinomialNB, GaussianNB, LinearDiscriminantAnalysis or QuadraticDiscriminantAnalysis here.
That is the practice. NumPy (np.log, np.cov, np.linalg.inv, np.linalg.slogdet ...) is allowed.

All "scores" functions return a table with one row per new row and one column per class.
The columns are in the order of np.unique(y_train). Turn scores into probabilities with softmax_rows.
"""

import numpy as np


def toy_spam_probability(spam_messages, ham_messages, message, alpha=1.0):
    """P(spam | message) by Naive Bayes with Laplace smoothing, like lesson section 2.

    spam_messages, ham_messages: lists of strings. message: one string. Words are split on spaces.
    The vocabulary V is every different word in the spam and ham messages (not in `message`).
    Words of `message` that are not in the vocabulary are ignored. A word repeated in `message` counts each time.
    prior(c) = messages of class c / all messages.   P(word | c) = (count + alpha) / (N_c + alpha * V),
    where N_c is the number of words (with repeats) in all messages of class c.
    score(c) = prior(c) * product of P(word | c). Return score(spam) / (score(spam) + score(ham)).
    If both scores are exactly 0, return float("nan").
    Hint: " ".join(messages).split() gives all the words of a class.
    """
    raise NotImplementedError("TODO: write toy_spam_probability")


def softmax_rows(scores):
    """Turn each row of scores into probabilities that add to 1: exp(s) / sum(exp(s)).

    Subtract the largest number of the row first, so exp() cannot overflow.
    Hint: scores.max(axis=1, keepdims=True).
    """
    raise NotImplementedError("TODO: write softmax_rows")


def multinomial_nb_scores(X_train, y_train, X_new, alpha=1.0):
    """Log score of every class for every row of X_new: log P(c) + sum over words of x_w * log theta_cw.

    X_train, X_new: tables of word counts (2-D NumPy arrays). theta_cw = (count of w in class c + alpha)
    / (all words counted in class c + alpha * number of columns). P(c) = share of training rows in class c.
    Hint: for each class, counts = X_train[y_train == c].sum(axis=0). Then X_new @ np.log(theta).T.
    """
    raise NotImplementedError("TODO: write multinomial_nb_scores")


def gaussian_nb_scores(X_train, y_train, X_new):
    """Log score of every class: log P(c) + sum over columns of log( normal curve of that column in class c ).

    Per class and column use the mean and the variance of the training rows of that class (np.var, ddof=0).
    No smoothing. log normal curve = -0.5 * (log(2 * pi * var) + (x - mean) ** 2 / var).
    Hint: loop over the classes; X_new - mean uses broadcasting; sum over axis=1.
    """
    raise NotImplementedError("TODO: write gaussian_nb_scores")


def class_covariance(X):
    """The covariance matrix of the rows of X (columns are variables): divide by n - 1.

    Same as np.cov(X.T), but write it yourself.
    Hint: centred = X - X.mean(axis=0); then centred.T @ centred / (n - 1).
    """
    raise NotImplementedError("TODO: write class_covariance")


def lda_scores(X_train, y_train, X_new):
    """LDA score delta_c(x) = x' S^-1 mu_c - 0.5 mu_c' S^-1 mu_c + log P(c) for every class and row of X_new.

    S is the SHARED covariance: sum over classes of (rows - class mean)' (rows - class mean), divided by
    (n - number of classes). P(c) is the share of training rows in class c.
    Hint: np.linalg.inv(S). Row-wise: X_new @ inv @ mu_c is one number per row.
    """
    raise NotImplementedError("TODO: write lda_scores")


def qda_scores(X_train, y_train, X_new, reg_param=0.0):
    """QDA score delta_c(x) = -0.5 log|S_c| - 0.5 (x - mu_c)' S_c^-1 (x - mu_c) + log P(c).

    S_c is the covariance matrix of class c (divide by n_c - 1), shrunk toward the identity matrix:
    S_c = (1 - reg_param) * S_c + reg_param * I.
    Hint: np.linalg.slogdet(S)[1] is log|S|. For the squared distance of every row:
    np.einsum("ij,jk,ik->i", diff, np.linalg.inv(S), diff), with diff = X_new - mu_c.
    """
    raise NotImplementedError("TODO: write qda_scores")
