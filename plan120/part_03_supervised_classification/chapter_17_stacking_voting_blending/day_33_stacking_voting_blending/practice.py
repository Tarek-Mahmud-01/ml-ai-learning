"""Day 33 practice: the pieces of voting, blending and stacking.

How to work:
  1. Write ONE function at a time (start with majority_vote_accuracy: it is short).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_17_stacking_voting_blending/day_33_stacking_voting_blending -k test_majority_vote_accuracy

Do not call VotingClassifier, StackingClassifier or cross_val_predict inside your functions.
That is the practice. NumPy and math.comb are allowed.
"""

import numpy as np


def majority_vote_accuracy(p, n_voters):
    """The chance that the majority of n_voters (an odd number) is right (lesson section 1).

    Each voter is right with chance p, and the voters are independent.
    The majority is right when MORE than half of the voters are right:
        sum over k > n/2 of  C(n, k) * p^k * (1 - p)^(n - k)
    Hint: math.comb(n, k) is C(n, k).
    """
    raise NotImplementedError("TODO: write majority_vote_accuracy")


def hard_vote(predictions, weights=None):
    """The class chosen by a (weighted) vote of the models.

    predictions: a 2-D array with one row for each model and one column for each example,
    holding class numbers 0, 1, 2, ... weights: one number for each model (default: all 1).
    For each example, add up the weights of the models that voted for each class, and take the class
    with the biggest total. On a tie, the smaller class number wins. Return a 1-D array of class numbers.
    Hint: np.bincount(votes, weights=weights, minlength=...) and np.argmax (it returns the first maximum).
    """
    raise NotImplementedError("TODO: write hard_vote")


def soft_vote(probabilities, weights=None):
    """The weighted average of the models' probabilities of class 1.

    probabilities: a 2-D array, one row for each model and one column for each example.
    weights: one number for each model (default: all equal). They need not add up to 1: divide by their sum.
    Return a 1-D array with one probability for each example.
    """
    raise NotImplementedError("TODO: write soft_vote")


def error_correlation(y_true, pred_a, pred_b):
    """The Pearson correlation between the mistakes of two models (lesson section 3).

    A mistake is 1 where the prediction is wrong and 0 where it is right. If one of the two models is
    never wrong, or always wrong, the correlation is not defined: return 0.0 then.
    """
    raise NotImplementedError("TODO: write error_correlation")


def out_of_fold(fit_predict, X, y, fold):
    """Out-of-fold predictions (lesson section 4): every row is predicted by a model that did not see it.

    fit_predict(X_train, y_train, X_new) fits a model on the first two arguments and returns one number
    for each row of X_new (for example the probability of class 1).
    fold: an integer array with the fold number of every row (0 to k - 1).
    For each fold number k: fit on the rows whose fold is NOT k, predict the rows whose fold IS k.
    Return an array with one number for each row, in the original order.
    """
    raise NotImplementedError("TODO: write out_of_fold")


def best_blend_weight(p_a, p_b, y, steps=11):
    """The weight w for model A that makes  w * p_a + (1 - w) * p_b  have the lowest log loss (lesson section 5).

    Try the weights np.linspace(0, 1, steps). The log loss is -mean(y*log(p) + (1-y)*log(1-p)).
    Clip the blended probability to [1e-12, 1 - 1e-12] first, so that log(0) cannot happen.
    The first best weight wins a tie. Losses that differ by less than 1e-9 count as a tie: a computer rounds,
    so for two equal models w * p + (1 - w) * p is not exactly p, and the losses differ in the 16th digit.
    Return w as a plain number.
    """
    raise NotImplementedError("TODO: write best_blend_weight")
