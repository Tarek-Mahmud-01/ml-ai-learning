"""Checks for practice.py. Run this folder on its own with pytest (see lesson README)."""

from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
import pytest

# Load the practice.py that sits next to this file (other chapters also have a practice.py).
_spec = importlib.util.spec_from_file_location(
    "day2_practice", Path(__file__).with_name("practice.py")
)
p = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p)

SMALL = [2, 4, 4, 6, 9]
BILL = pd.read_csv(Path(__file__).with_name("datasets") / "tips.csv")["total_bill"]


def test_mean():
    assert p.mean(SMALL) == pytest.approx(5)
    assert p.mean(BILL.to_numpy()) == pytest.approx(BILL.mean())


def test_median():
    assert p.median([9, 2, 4, 6, 4]) == pytest.approx(4)      # odd count, not sorted
    assert p.median([10, 1, 3, 2]) == pytest.approx(2.5)      # even count
    assert p.median(BILL.to_numpy()) == pytest.approx(BILL.median())


def test_variance():
    assert p.variance(SMALL) == pytest.approx(7)
    assert p.variance(SMALL, ddof=0) == pytest.approx(5.6)
    assert p.variance(BILL.to_numpy()) == pytest.approx(BILL.var())


def test_std():
    assert p.std(SMALL) == pytest.approx(7 ** 0.5)
    assert p.std(BILL.to_numpy()) == pytest.approx(BILL.std())


def test_iqr():
    assert p.iqr([1, 2, 3, 4, 5, 6, 7, 8, 100]) == pytest.approx(4)
    expected = BILL.quantile(0.75) - BILL.quantile(0.25)
    assert p.iqr(BILL.to_numpy()) == pytest.approx(expected)


def test_z_scores():
    z = p.z_scores(SMALL)
    np.testing.assert_allclose(z, (np.array(SMALL) - 5) / 7 ** 0.5)


def test_iqr_outliers():
    flags = p.iqr_outliers([1, 2, 3, 4, 5, 6, 7, 8, 100])
    assert list(flags) == [False] * 8 + [True]
    assert int(np.sum(p.iqr_outliers(BILL.to_numpy()))) == 9


def test_missing_percent():
    assert p.missing_percent([1.0, np.nan, 3.0, np.nan]) == pytest.approx(50)
    assert p.missing_percent([1.0, 2.0]) == pytest.approx(0)
