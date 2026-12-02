"""Day 16 practice: probability and Bayes from scratch.

How to work:
  1. Write ONE function at a time (start with bayes).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_16_probability_bayes -k test_bayes

Use NumPy and the math module. Do not use scipy or scikit-learn here. The tests use them to check your answers.
Do not use math.comb or math.perm: that is the practice. math.factorial is allowed.
"""

from math import factorial

import numpy as np


def bayes(prior, like_if_true, like_if_false):
    """Return P(H | E).

    prior         = P(H)
    like_if_true  = P(E | H)
    like_if_false = P(E | not H)
    Hint: lesson section 4. The bottom is the sum of the two ways to see E.
    """
    raise NotImplementedError("TODO: write bayes")


def update_many(prior, evidence):
    """Update a belief with several pieces of evidence, one after another.

    evidence is a list of pairs (like_if_true, like_if_false).
    Return a list with the posterior after each piece (same length as evidence).
    We assume the pieces are conditionally independent.
    Hint: use your bayes function. Each posterior is the next prior.
    """
    raise NotImplementedError("TODO: write update_many")


def word_likelihoods(has_word, is_spam):
    """Return (P(word | spam), P(word | not spam)) from two arrays of True/False.

    has_word[i] says whether email i contains the word. is_spam[i] says whether it is spam.
    Hint: np.asarray(..., dtype=bool), then has_word[is_spam].mean() and ~is_spam.
    """
    raise NotImplementedError("TODO: write word_likelihoods")


def mean_and_variance(values, probs):
    """Return (E[X], Var(X)) for a discrete random variable.

    values[i] happens with probability probs[i]. The probabilities add to 1.
    Hint: first E[X] = sum of x * p(x). Then the same kind of sum for (x - E[X]) ** 2.
    """
    raise NotImplementedError("TODO: write mean_and_variance")


def count_picks(n, k):
    """Return (permutations, combinations) for picking k things from n. Both are whole numbers.

    Hint: factorial, and // (whole-number division).
    """
    raise NotImplementedError("TODO: write count_picks")


def binomial_pmf(k, n, p):
    """Return P(X = k) for a Binomial(n, p) variable.

    Hint: use count_picks for C(n, k).
    """
    raise NotImplementedError("TODO: write binomial_pmf")


def pi_from_points(x, y):
    """Estimate pi from points (x[i], y[i]) in the square from 0 to 1.

    Return 4 * (share of points with x**2 + y**2 <= 1).
    """
    raise NotImplementedError("TODO: write pi_from_points")


def markov_after(start, table, steps):
    """Return the share of each state after `steps` steps of a Markov chain.

    start = the shares at the beginning (adds to 1).
    table[i][j] = P(next state is j | state now is i). Each row adds to 1.
    Return a NumPy array. Do not change `start`.
    Hint: now = now @ table, repeated.
    """
    raise NotImplementedError("TODO: write markov_after")
