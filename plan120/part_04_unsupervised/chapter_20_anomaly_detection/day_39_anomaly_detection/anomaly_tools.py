"""Shared code of Day 39: the network data, the Day 1 split, injected anomalies and two helpers.

The data is the KDD Cup 1999 "http" subset, loaded through scikit-learn (nothing is copied into the book).
The first call downloads a file of about 2 MB and scikit-learn keeps its own copy (about 100 MB on disk)
in the folder `scikit_learn_data` of your home folder. After that it works offline.

The labels (normal or an attack name) are used ONLY to measure. No detector reads them while fitting.
The test rows are returned by a separate function, http_test(), so that no earlier code can touch them.
"""

import numpy as np
from sklearn.datasets import fetch_kddcup99

RULE_LIMIT = 9.0      # the "src_bytes" column holds log(bytes + 0.1): 9.0 means about 8,100 bytes in the request
COLUMNS = ["duration", "src_bytes", "dst_bytes"]


def _load():
    data = fetch_kddcup99(subset="http", percent10=True, as_frame=True)
    X = data.data.astype(float).to_numpy()
    kind = data.target.astype(str).str.strip().str.rstrip(".").to_numpy()
    order = np.random.default_rng(42).permutation(len(kind))
    n_train, n_val = int(0.70 * len(kind)), int(0.15 * len(kind))
    return X, kind, order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


def http_split():
    """Return X_train, X_val, y_val, kind_val (y: 1 = attack). The training labels are NOT returned."""
    X, kind, train, val, test = _load()
    return X[train], X[val], (kind[val] != "normal").astype(int), kind[val]


def http_train_labels():
    """The training labels, only for the picture and the count of lesson section 2 (no detector may fit on them)."""
    X, kind, train, val, test = _load()
    return kind[train]


def http_test():
    """The test rows: X_test, y_test. Used once, at the end (lesson section 11)."""
    X, kind, train, val, test = _load()
    return X[test], (kind[test] != "normal").astype(int)


def inject(X_normal, seed=7, m=60):
    """Make 2 kinds of anomalies, m of each, from copies of normal rows. Return (rows, kind) with kind 0 = spike, 1 = corner.

    spike  : a big request (src_bytes between 8.0 and 8.9), below the rule limit of 9.0
    corner : a mild request AND a big answer: src_bytes 5.9 to 6.1, dst_bytes 10.3 to 11.3. Each column is
             inside the range of normal traffic, but this pair of values is very rare.
    These are MADE UP by us for the lesson.
    """
    rng = np.random.default_rng(seed)
    base = X_normal[rng.choice(len(X_normal), 2 * m, replace=False)].copy()
    spike, corner = base[:m], base[m:]
    spike[:, 1] = rng.uniform(8.0, 8.9, m)
    corner[:, 1] = rng.uniform(5.9, 6.1, m)
    corner[:, 2] = rng.uniform(10.3, 11.3, m)
    return np.vstack([spike, corner]), np.repeat([0, 1], m)


def precision_at_k(y_true, scores, k):
    """Share of true anomalies among the k rows with the biggest scores."""
    return float(np.mean(np.asarray(y_true)[np.argsort(-np.asarray(scores), kind="stable")[:k]]))


def recall_at_k(y_true, scores, k):
    """Share of all true anomalies that are among the k rows with the biggest scores."""
    y_true = np.asarray(y_true)
    return float(y_true[np.argsort(-np.asarray(scores), kind="stable")[:k]].sum() / y_true.sum())


class RobustZ:
    """Score = the biggest |x - median| / (1.4826 * MAD) over the columns (lesson section 3).

    It has the scikit-learn style: fit(X), score_samples(X) where a BIGGER value means MORE NORMAL
    (so the score is minus the robust z). A column with MAD 0 uses its standard deviation instead.
    """

    def fit(self, X):
        self.median_ = np.median(X, axis=0)
        mad = 1.4826 * np.median(np.abs(X - self.median_), axis=0)
        self.scale_ = np.where(mad == 0, X.std(axis=0), mad)
        return self

    def score_samples(self, X):
        return -np.abs((np.asarray(X, dtype=float) - self.median_) / self.scale_).max(axis=1)
