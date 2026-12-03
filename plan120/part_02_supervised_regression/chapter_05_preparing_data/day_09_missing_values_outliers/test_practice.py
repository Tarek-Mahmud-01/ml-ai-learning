"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import KNNImputer, SimpleImputer

spec = importlib.util.spec_from_file_location("day9_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

CARS = pd.read_csv(Path(__file__).with_name("datasets") / "automobile.csv", na_values=["?"]).dropna(subset=["price"])
TRAIN = CARS.iloc[np.random.default_rng(42).permutation(len(CARS))[:121]]
LOSSES = TRAIN["normalized_losses"].to_numpy()                 # 24 missing values


def test_learn_fill_value():
    tiny = np.array([2, 4, np.nan, 8, 100])
    assert np.isclose(practice.learn_fill_value(tiny, "mean"), 28.5)
    assert np.isclose(practice.learn_fill_value(tiny, "median"), 6)
    assert practice.learn_fill_value(np.array([3, 1, 3, np.nan, 1, 2]), "mode") == 1
    for name, library in [("mean", "mean"), ("median", "median"), ("mode", "most_frequent")]:
        expected = SimpleImputer(strategy=library).fit(LOSSES.reshape(-1, 1)).statistics_[0]
        assert np.isclose(practice.learn_fill_value(LOSSES, name), expected)
    with pytest.raises(ValueError):
        practice.learn_fill_value(tiny, "magic")


def test_fill_and_flag():
    values = np.array([65, np.nan, 80])
    filled, flag = practice.fill_and_flag(values, 72.5)
    assert np.array_equal(filled, [65, 72.5, 80])
    assert np.array_equal(flag, [0, 1, 0])
    assert np.isnan(values[1]), "do not change the caller's array"


def test_knn_fill_row():
    rows = np.array([[1, 2, 10], [2, 3, 12], [8, 9, 30]], dtype=float)
    row = np.array([1.5, 2.5, np.nan])
    result = practice.knn_fill_row(rows, row, 2)
    assert np.allclose(result, [1.5, 2.5, 11])
    assert np.isnan(row[2]), "do not change the caller's array"
    rng = np.random.default_rng(0)
    table = rng.normal(size=(60, 4))
    imputer = KNNImputer(n_neighbors=5).fit(table)
    for holes in ([1], [0, 3]):
        new = rng.normal(size=4)
        new[holes] = np.nan
        assert np.allclose(practice.knn_fill_row(table, new, 5), imputer.transform(new[None, :])[0])


def test_iqr_fences():
    low, high = practice.iqr_fences(np.array([1, 2, 3, 4, 100]))
    assert np.allclose([low, high], [-1, 7])
    q1, q3 = TRAIN["normalized_losses"].quantile([0.25, 0.75])
    assert np.allclose(practice.iqr_fences(LOSSES), [q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)])
    assert np.allclose(practice.iqr_fences(LOSSES, k=3), [q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)])


def test_modified_z_scores():
    result = practice.modified_z_scores(np.array([1, 2, 3, 4, 100]))
    assert np.allclose(result, 0.6745 * np.array([-2, -1, 0, 1, 97]))
    with pytest.raises(ValueError):
        practice.modified_z_scores(np.array([5, 5, 5, 5, 9]))


def test_learn_caps():
    assert np.allclose(practice.learn_caps(np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 100]), 10, 90), [2.9, 19])
    series = TRAIN["normalized_losses"]
    assert np.allclose(practice.learn_caps(LOSSES), series.quantile([0.01, 0.99]))


def test_apply_caps():
    values = np.array([1.0, 50.0, np.nan, 500.0])
    result = practice.apply_caps(values, (10, 100))
    assert np.allclose(result[[0, 1, 3]], [10, 50, 100]) and np.isnan(result[2])
    assert values[0] == 1.0 and values[3] == 500.0, "do not change the caller's array"
