"""Helpers for Day 36: the penguin training rows and the grey flower picture."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_sample_image

HERE = Path(__file__).parent
PENGUIN_COLS = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]


def penguin_train():
    """The 239 training penguins (Day 1 split, seed 42, penguins without missing numbers). Validation and test rows are not loaded."""
    data = pd.read_csv(HERE / "datasets" / "penguins.csv").dropna(subset=PENGUIN_COLS).reset_index(drop=True)
    order = np.random.default_rng(42).permutation(len(data))
    return data.iloc[order[:int(0.70 * len(data))]].reset_index(drop=True)


def standardise(values):
    """Centre every column (mean 0) and divide by its standard deviation (ddof = 1). Returns a new array."""
    values = np.asarray(values, dtype=float)
    return (values - values.mean(axis=0)) / values.std(axis=0, ddof=1)


def flower_grey():
    """The scikit-learn sample picture flower.jpg as a grey 427 x 640 array of numbers from 0 to 255 (mean of the 3 colours)."""
    return load_sample_image("flower.jpg").astype(float).mean(axis=2)


def rank_k(U, s, Vt, k):
    """The best rank-k approximation of the matrix that has the SVD U, s, Vt."""
    return (U[:, :k] * s[:k]) @ Vt[:k]
