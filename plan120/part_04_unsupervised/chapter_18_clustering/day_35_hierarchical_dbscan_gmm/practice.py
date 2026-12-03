"""Day 35 practice: the adjusted Rand index, linkage, DBSCAN and the two steps of EM.

How to work:
  1. Write ONE function at a time (start with gaussian_pdf, it is short).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_04_unsupervised/chapter_18_clustering/day_35_hierarchical_dbscan_gmm -k test_gaussian_pdf

Do not call adjusted_rand_score, DBSCAN, GaussianMixture, scipy.stats or scipy.cluster here. That is the practice.
NumPy and math.comb are allowed.
"""

import numpy as np


def gaussian_pdf(x, mu, sigma):
    """The Gaussian density N(x | mu, sigma squared) = exp(-(x - mu)^2 / (2 sigma^2)) / sqrt(2 pi sigma^2).

    x, mu and sigma may be numbers or NumPy arrays that broadcast against each other. Return a NumPy array or a number.
    """
    raise NotImplementedError("TODO: write gaussian_pdf")


def responsibilities(x, mu, sigma, pi):
    """The E-step of EM for a mixture on one column.

    x has shape (n,). mu, sigma and pi have shape (k,): the mean, standard deviation and weight of each component.
    Return an array of shape (n, k): r[i, j] = pi[j] * N(x[i] | mu[j], sigma[j]) divided by the sum over j.
    Every row of the result adds up to 1. Hint: x[:, None] against mu[None, :].
    """
    raise NotImplementedError("TODO: write responsibilities")


def m_step(x, resp):
    """The M-step of EM for one column. resp is the (n, k) array of responsibilities.

    Return (pi, mu, sigma), three arrays of length k:
      weight_k = sum of resp[:, k];  pi = weight / n;  mu = sum(resp * x) / weight;
      sigma = square root of (sum(resp * (x - mu)^2) / weight).
    """
    raise NotImplementedError("TODO: write m_step")


def log_likelihood(x, mu, sigma, pi):
    """The sum over the rows of ln( sum over the components of pi_k * N(x_i | mu_k, sigma_k) )."""
    raise NotImplementedError("TODO: write log_likelihood")


def adjusted_rand(truth, found):
    """The adjusted Rand index of two groupings of the same rows (two lists of labels).

    Count the pairs of rows: N = all pairs, P = pairs together in the truth, Q = pairs together in found,
    A = pairs together in both. Then E = P * Q / N and ARI = (A - E) / ((P + Q) / 2 - E).
    Hint: for a group of m rows, m * (m - 1) / 2 pairs are together. np.unique with return_counts=True is useful.
    If both groupings put all rows in one group (the bottom would be 0), return 1.0.
    """
    raise NotImplementedError("TODO: write adjusted_rand")


def cluster_distance(A, B, linkage):
    """The distance between two clusters A and B, given as 2-D arrays (one row for each point).

    linkage "single": the smallest Euclidean distance between a point of A and a point of B.
    "complete": the largest. "average": the mean of all of them.
    "ward": len(A) * len(B) / (len(A) + len(B)) * (squared distance between the two cluster means).
    """
    raise NotImplementedError("TODO: write cluster_distance")


def dbscan(X, eps, min_pts):
    """DBSCAN. Return an integer array of labels: 0, 1, 2, ... for the clusters, and -1 for noise.

    The neighbourhood of a point holds all points within distance eps (<=), the point itself included.
    A core point has at least min_pts points in its neighbourhood. Go through the rows in order: an unused core point
    starts a new cluster (the next number); the cluster grows through the neighbours of its core points.
    A border point (not core, but near a core point) joins the first cluster that reaches it.
    """
    raise NotImplementedError("TODO: write dbscan")
