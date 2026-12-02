"""Day 28 practice: a tree from scratch, and the numbers of cost-complexity pruning.

How to work:
  1. Write ONE function at a time (start with cost_complexity: it is short).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_14_decision_trees/day_28_tree_pruning -k test_cost_complexity

Do not call DecisionTreeClassifier or tree_tools here. That is the practice.
np.argsort, np.cumsum, np.bincount, np.unique and np.argmax are allowed.
"""

import numpy as np


def best_split(X, y, min_leaf=1):
    """Best question over all columns of a 2-D array X, with the Gini gain. Return (column, cut, gain).

    y holds the classes as whole numbers 0, 1, 2, ...
    For each column: sort it, and try the midpoint between each two neighbouring DIFFERENT values.
    Each side of the cut must keep at least min_leaf rows.
    The first best question wins (the first column, then the first cut). If no allowed
    question has a gain above 0, return None.
    Hint: the Gini gain is gini(parent) - (n_left * gini(left) + n_right * gini(right)) / n.
    """
    raise NotImplementedError("TODO: write best_split")


class MyTree:
    """A decision tree with Gini splits, grown by recursion (lesson section 2).

    max_depth: the most questions in a row (None = no limit). min_leaf: rows needed in each leaf.
    fit(X, y) returns self. predict(X) returns the class of each row (the biggest class of its leaf;
    on a tie, the smaller class number). n_leaves() counts the leaves. depth() is the number of
    questions on the longest path (a single leaf has depth 0).
    A node is a leaf when it is pure, or max_depth is reached, or best_split finds nothing.
    Hint: use best_split, and call the same code on the left rows and on the right rows.
    """

    def __init__(self, max_depth=None, min_leaf=1):
        self.max_depth = max_depth
        self.min_leaf = min_leaf

    def fit(self, X, y):
        raise NotImplementedError("TODO: write MyTree.fit")

    def predict(self, X):
        raise NotImplementedError("TODO: write MyTree.predict")

    def n_leaves(self):
        raise NotImplementedError("TODO: write MyTree.n_leaves")

    def depth(self):
        raise NotImplementedError("TODO: write MyTree.depth")


def cost_complexity(leaf_impurities, leaf_sizes, alpha):
    """R_alpha(T) = R(T) + alpha * |T| for one tree.

    R(T) = sum over the leaves of (rows in the leaf / rows in all leaves) * impurity of the leaf.
    |T| is the number of leaves. Both lists have one number for each leaf.
    """
    raise NotImplementedError("TODO: write cost_complexity")


def effective_alpha(r_node, r_subtree, n_leaves):
    """The price per saved leaf if the subtree is replaced by one leaf: (R(t) - R(T_t)) / (|T_t| - 1)."""
    raise NotImplementedError("TODO: write effective_alpha")


def weakest_link(nodes):
    """Return the name of the node that is cut first.

    nodes: a list of (name, r_node, r_subtree, n_leaves). The node with the smallest
    effective_alpha is the weakest link. The first one wins a tie.
    """
    raise NotImplementedError("TODO: write weakest_link")


def pick_alpha(alphas, cv_means, cv_ses):
    """The one-standard-error choice of alpha (lesson section 5).

    alphas, cv_means and cv_ses have one number for each alpha. Find the best CV mean, and the line
    best mean - (its standard error). Return the BIGGEST alpha whose CV mean is on or above the line.
    """
    raise NotImplementedError("TODO: write pick_alpha")
