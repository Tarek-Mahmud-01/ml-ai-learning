"""Day 34 practice: K-Means from scratch, k-means++ chances and the silhouette.

How to work:
  1. Write ONE function at a time (start with assign_to_nearest).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_04_unsupervised/chapter_18_clustering/day_34_kmeans -k test_assign

Do not call KMeans, silhouette_score, silhouette_samples or cluster_tools here. That is the practice.
NumPy only (np.argmin, np.mean, np.sum, np.unique are allowed).
X is a 2-D array: one row for each point, one column for each feature.
"""

import numpy as np


def assign_to_nearest(X, centres):
    """Step 1 of Lloyd: for every row of X, the number of the nearest centre (squared Euclidean distance).

    Return a 1-D integer array with one label for each row. On a tie the smaller number wins.
    Hint: X[:, None, :] - centres[None, :, :] has shape (rows, centres, columns); np.argmin(axis=1).
    """
    raise NotImplementedError("TODO: write assign_to_nearest")


def update_centres(X, labels, old_centres):
    """Step 2 of Lloyd: the new centre of every group is the mean of its rows.

    A group with no rows keeps its old centre. Return an array with the same shape as old_centres.
    """
    raise NotImplementedError("TODO: write update_centres")


def total_sse(X, labels, centres):
    """J: the sum, over all rows, of the squared distance from the row to the centre of its own group."""
    raise NotImplementedError("TODO: write total_sse")


def lloyd(X, start_centres, max_iter=100):
    """Lloyd's algorithm. Repeat step 1 and step 2 until the centres stop moving (np.allclose), or max_iter passes.

    Return (labels, centres, J), where labels come from the last step 1 and J = total_sse of those labels and centres.
    Hint: use the three functions above.
    """
    raise NotImplementedError("TODO: write lloyd")


def plus_plus_chances(X, chosen):
    """k-means++: the chance that each row of X becomes the next centre.

    chosen is an array of the centres picked so far. D2 of a row = its squared distance to the NEAREST chosen centre.
    The chance of a row is D2 divided by the sum of all D2. Return a 1-D array that adds up to 1.
    """
    raise NotImplementedError("TODO: write plus_plus_chances")


def silhouette_scores(X, labels):
    """The silhouette of every row: s = (b - a) / max(a, b).

    a = the mean distance to the OTHER rows of its own cluster. b = the smallest, over the other clusters,
    of the mean distance to the rows of that cluster. Distance = Euclidean (not squared).
    A row that is alone in its cluster gets 0. Return a 1-D array with one number for each row.
    """
    raise NotImplementedError("TODO: write silhouette_scores")


def best_k(ks, mean_silhouettes):
    """The k with the highest mean silhouette. On a tie, the smaller k."""
    raise NotImplementedError("TODO: write best_k")
