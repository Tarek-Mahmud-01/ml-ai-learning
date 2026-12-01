"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from category_encoders import BinaryEncoder
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

spec = importlib.util.spec_from_file_location("day10_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

ORDER = ["Poor", "Fair", "Typical", "Good", "Excellent"]
rng = np.random.default_rng(0)
TRAIN = rng.choice(["ash", "birch", "cedar", "elm", "fir", "oak"], 300,
                   p=[0.35, 0.25, 0.2, 0.1, 0.07, 0.03])
NEW = np.array(["oak", "ash", "willow", "elm", "birch"])
TARGET = rng.normal(100, 20, 300) + (TRAIN == "oak") * 30


def column(values):
    return pd.DataFrame({"k": values})


def test_ordinal_encode():
    values = ["Good", "Poor", "Luxury", "Excellent", "Typical"]
    library = OrdinalEncoder(categories=[ORDER], handle_unknown="use_encoded_value", unknown_value=-1)
    library.fit(column(ORDER))
    expected = library.transform(column(values)).ravel().astype(int).tolist()
    assert list(practice.ordinal_encode(values, ORDER)) == expected


def test_one_hot():
    library = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(column(TRAIN))
    expected = library.transform(column(NEW))
    full = np.asarray(practice.one_hot(TRAIN, NEW))
    assert full.shape == expected.shape
    assert np.array_equal(full, expected)
    dropped = np.asarray(practice.one_hot(TRAIN, NEW, drop_first=True))
    assert np.array_equal(dropped, expected[:, 1:])


def test_frequency_encode():
    train = ["A", "A", "A", "B", "B", "C"]
    result = practice.frequency_encode(train, ["A", "B", "C", "D"])
    assert np.allclose(result, [3 / 6, 2 / 6, 1 / 6, 0])


def test_binary_encode():
    assert np.array_equal(practice.binary_encode([1, 5, 6, 0], 3),
                          [[0, 0, 1], [1, 0, 1], [1, 1, 0], [0, 0, 0]])
    train = pd.DataFrame({"k": [f"c{i}" for i in range(11)]})
    library = BinaryEncoder(cols=["k"]).fit(train).transform(train).to_numpy()
    codes = np.arange(1, 12)
    assert np.array_equal(practice.binary_encode(codes, library.shape[1]), library)


def test_smoothed_target_encode():
    for m in [1.0, 5.0, 20.0]:
        library = TargetEncoder(smooth=m, target_type="continuous").fit(column(TRAIN), TARGET)
        expected = library.transform(column(NEW))[:, 0]
        assert np.allclose(practice.smoothed_target_encode(TRAIN, TARGET, NEW, m), expected)


def test_out_of_fold_encode():
    keys = np.array(["A", "A", "A", "B", "B", "C"])
    y = np.array([10.0, 20, 30, 40, 60, 100])
    folds = [(np.array([1, 3, 5]), np.array([0, 2, 4])), (np.array([0, 2, 4]), np.array([1, 3, 5]))]
    result = practice.out_of_fold_encode(keys, y, 2.0, folds)
    assert np.allclose(result, [42.2222222, 26.6666667, 42.2222222, 42.2222222, 48.8888889, 33.3333333])

    # the only "C" row must not see its own target: change that target, its code must not move
    changed = y.copy()
    changed[5] = 5000.0
    assert np.isclose(practice.out_of_fold_encode(keys, changed, 2.0, folds)[5], result[5])

    splits = list(KFold(5, shuffle=True, random_state=42).split(TRAIN))
    library = TargetEncoder(smooth=4.0, target_type="continuous", cv=5, random_state=42)
    expected = library.fit_transform(column(TRAIN), TARGET)[:, 0]
    assert np.allclose(practice.out_of_fold_encode(TRAIN, TARGET, 4.0, splits), expected)
