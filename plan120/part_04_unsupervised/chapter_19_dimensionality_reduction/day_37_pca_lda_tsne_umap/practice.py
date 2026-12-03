"""Day 37 practice: PCA and LDA from scratch, and the cost of t-SNE.

How to work:
  1. Write ONE function at a time (start with pca_fit).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_04_unsupervised/chapter_19_dimensionality_reduction/day_37_pca_lda_tsne_umap -k test_pca_fit

Do not call PCA, LinearDiscriminantAnalysis or reduce_tools here. That is the practice.
np.linalg.eigh, scipy.linalg.eigh, np.cumsum, np.argsort, np.unique and np.log are allowed.
"""

import numpy as np
from scipy.linalg import eigh as generalized_eigh


def pca_fit(X):
    """PCA by the eigenvectors of the covariance matrix (lesson section 3).

    X is a 2-D array with one row for each sample. Return (mean, vectors, values):
      mean    the mean of each column
      vectors the axes as COLUMNS, biggest variance first (shape: columns x columns)
      values  the variance on each axis, biggest first
    Use the covariance with n - 1 in the denominator.
    Sign rule: in each axis, the entry with the biggest absolute value must be positive.
    Hint: np.linalg.eigh gives the values from small to big, so reverse them: np.argsort(values)[::-1].
    """
    raise NotImplementedError("TODO: write pca_fit")


def pca_transform(X, mean, vectors, k):
    """The scores of the rows on the first k axes: centre with the GIVEN mean, then multiply.

    Learn nothing from X here. Return an array with k columns.
    """
    raise NotImplementedError("TODO: write pca_transform")


def pca_inverse(Z, mean, vectors):
    """Go back from the scores Z (k columns) to the original columns: Z times the first k axes (transposed), plus the mean.

    k is the number of columns of Z. Return an array with as many columns as the original data.
    """
    raise NotImplementedError("TODO: write pca_inverse")


def components_for(values, share):
    """The smallest number of axes whose variance adds up to at least `share` of the total (0 to 1).

    values are the variances, biggest first. Example: values 6, 3, 1 and share 0.8 give 2.
    Hint: np.cumsum(values) / np.sum(values), then find the first position at or above share.
    """
    raise NotImplementedError("TODO: write components_for")


def scatter_matrices(X, y):
    """Within-class scatter Sw and between-class scatter Sb (lesson section 7). Return (Sw, Sb).

    Sw = sum over classes of (rows - class mean)^T (rows - class mean)
    Sb = sum over classes of (rows in the class) * (class mean - overall mean)(class mean - overall mean)^T
    Both matrices are columns x columns. Do not divide by n.
    """
    raise NotImplementedError("TODO: write scatter_matrices")


def lda_fit(X, y, k):
    """The k best LDA axes. Return (vectors, values): the axes as COLUMNS and their values, biggest first.

    Solve Sb v = value * Sw v with scipy.linalg.eigh(Sb, Sw) (imported above as generalized_eigh).
    The value of an axis is its (between spread) / (within spread). Sw must be invertible.
    """
    raise NotImplementedError("TODO: write lda_fit")


def kl_divergence(p, q):
    """KL(P || Q) = sum of p * ln(p / q) (the cost of t-SNE, lesson section 8).

    p and q are lists of probabilities of the same length. A term with p = 0 counts as 0.
    Return a float.
    """
    raise NotImplementedError("TODO: write kl_divergence")
