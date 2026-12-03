"""Day 31 practice: the pieces of gradient boosting.

How to work:
  1. Write ONE function at a time (start with negative_gradient: it is short).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_16_boosting/day_31_gradient_boosting -k test_negative_gradient

Do not call GradientBoostingRegressor, GradientBoostingClassifier or boost_tools here. That is the practice.
DecisionTreeRegressor is allowed inside MyBoosting. NumPy is allowed everywhere.
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor


def negative_gradient(y, F, loss="squared"):
    """The numbers the next tree must learn: minus the slope of the loss at the current answers F.

    y and F are arrays with one number for each row.
      "squared":  y - F
      "absolute": the sign of (y - F): +1, -1 or 0 (np.sign)
      "logistic": y - p, where p = 1 / (1 + exp(-F)). Here F is a log-odds score and y is 0 or 1.
    Raise ValueError for any other loss name.
    """
    raise NotImplementedError("TODO: write negative_gradient")


def start_value(y, loss="squared"):
    """F0: the one number every row gets before the first tree.

      "squared":  the mean of y
      "absolute": the median of y
      "logistic": the log-odds of the class share, ln(p / (1 - p)) with p = the mean of y (y holds 0 and 1)
    Raise ValueError for any other loss name.
    """
    raise NotImplementedError("TODO: write start_value")


def best_stump(x, residual):
    """The best one-question tree for ONE column x. Return (cut, left_value, right_value).

    Try the midpoint between each two neighbouring DIFFERENT values of x. A row goes left when
    x <= cut. A side answers the mean of its residuals. Choose the cut with the smallest total
    squared error (the sum over both sides of the squared distances to that side's mean).
    The first best cut wins a tie. If x has only one value, return None.
    Hint: np.unique(x) gives the sorted different values.
    """
    raise NotImplementedError("TODO: write best_stump")


class MyBoosting:
    """Gradient boosting for the squared error (lesson section 4).

    fit(X, y) returns self. It starts with the mean of y. Then, n_trees times:
    residual = y - F, fit DecisionTreeRegressor(max_depth=max_depth, random_state=0) to the residual,
    and add learning_rate * tree.predict(X) to F.
    predict(X) returns the start value plus learning_rate times the sum of all trees.
    Hint: keep the start value and the list of trees in self.
    """

    def __init__(self, n_trees=50, learning_rate=0.1, max_depth=3):
        self.n_trees = n_trees
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def fit(self, X, y):
        raise NotImplementedError("TODO: write MyBoosting.fit")

    def predict(self, X):
        raise NotImplementedError("TODO: write MyBoosting.predict")


def early_stopping_round(errors, patience):
    """The number of trees to keep, found with early stopping (lesson section 6).

    errors[i] is the validation error after i + 1 trees. Go through the errors in order and
    remember the lowest one and its round. A round is a new best only if its error is STRICTLY
    lower. Stop when `patience` rounds in a row have passed without a new best.
    Return the best round as a number of trees (1 means after the first tree).
    If the list ends first, return the best round of the whole list.
    """
    raise NotImplementedError("TODO: write early_stopping_round")


def newton_leaf_value(residuals, probabilities):
    """The value of one leaf for the log loss (lesson section 8).

    residuals and probabilities hold the numbers y - p and p of the rows in this leaf.
    Return (sum of the residuals) / (sum of p * (1 - p)).
    """
    raise NotImplementedError("TODO: write newton_leaf_value")
