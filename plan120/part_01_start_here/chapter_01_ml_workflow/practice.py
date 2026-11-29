"""Day 1 practice: split, baseline and metrics from scratch.

Replace every `raise NotImplementedError` with your own code.
Use NumPy only. Do not use scikit-learn in this file.

Run the checks from the project folder:
    venv\\Scripts\\python.exe -m pytest plan120/part_01_start_here/chapter_01_ml_workflow -v
"""

import numpy as np


def split_indices(n, seed=42, train=0.70, val=0.15):
    """Return three arrays of row positions: (train, validation, test).

    Shuffle 0..n-1 with np.random.default_rng(seed).permutation.
    Train gets the first int(train * n) positions, validation gets the next
    int(val * n) positions, and test gets all the rest.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)

    n_train = int(train * n)
    n_val = int(val * n)

    train_i = order[:n_train]
    val_i = order[n_train:n_train + n_val]
    test_i = order[n_train + n_val:]

    return train_i, val_i, test_i


def mean_baseline(y_train):
    """Return the one number that the mean baseline learns."""
    return np.mean(y_train)


def mae(y_true, y_pred):
    """Mean absolute error. Lists and arrays must both work."""
    errors = np.asarray(y_true) - np.asarray(y_pred)
    sizes = np.abs(errors)
    return np.mean(sizes)


def mse(y_true, y_pred):
    """Mean squared error."""
    errors = np.asarray(y_true) - np.asarray(y_pred)
    return np.mean(errors ** 2)


def rmse(y_true, y_pred):
    """Root mean squared error."""
    return np.sqrt(mse(y_true, y_pred))


def biggest_errors(y_true, y_pred, k=10):
    """Return the positions of the k largest errors by size, largest first."""
    sizes = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    order = np.argsort(sizes)
    largest_first = order[::-1]
    return largest_first[:k]
