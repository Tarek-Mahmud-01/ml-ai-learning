"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy import stats
from sklearn.datasets import load_diabetes
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson as library_dw

spec = importlib.util.spec_from_file_location("day8_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

DATA = load_diabetes(as_frame=True, scaled=False).frame
TRAIN = DATA.iloc[np.random.default_rng(42).permutation(442)[:309]]
X = TRAIN.drop(columns="target").to_numpy()
y = TRAIN["target"].to_numpy()
X1 = sm.add_constant(X)
RESULT = sm.OLS(y, X1).fit()

# the five students of the lesson
TINY_X1 = np.column_stack([np.ones(5), [1, 2, 3, 4, 5]])
TINY_Y = np.array([2, 4, 5, 4, 5])


def test_standard_errors():
    errors = practice.standard_errors(TINY_X1, TINY_Y, np.array([2.2, 0.6]))
    assert np.allclose(errors, [0.93808315, 0.28284271])
    assert np.allclose(practice.standard_errors(X1, y, RESULT.params), RESULT.bse, rtol=1e-6)


def test_t_and_p():
    t, p = practice.t_and_p(np.array([0.6, -0.6]), np.array([0.28284271, 0.28284271]), 3)
    assert np.allclose(t, [2.12132, -2.12132], atol=1e-4)
    assert np.allclose(p, [0.124027, 0.124027], atol=1e-5)
    t, p = practice.t_and_p(RESULT.params, RESULT.bse, RESULT.df_resid)
    assert np.allclose(t, RESULT.tvalues) and np.allclose(p, RESULT.pvalues, rtol=1e-6, atol=0)


def test_confidence_interval():
    low, high = practice.confidence_interval(0.6, 0.28284271, 3)
    assert np.allclose([low, high], [-0.300132, 1.500132], atol=1e-5)
    for level, alpha in [(0.95, 0.05), (0.90, 0.10)]:
        expected = RESULT.conf_int(alpha=alpha)[3]
        found = practice.confidence_interval(RESULT.params[3], RESULT.bse[3], RESULT.df_resid, level)
        assert np.allclose(found, expected)


def test_f_test():
    F, p = practice.f_test(TINY_Y, np.array([2.8, 3.4, 4.0, 4.6, 5.2]), 1)
    assert np.isclose(F, 4.5) and np.isclose(p, 0.124027, atol=1e-5)
    F, p = practice.f_test(y, RESULT.fittedvalues, 10)
    assert np.isclose(F, RESULT.fvalue) and np.isclose(p, RESULT.f_pvalue, rtol=1e-6, atol=0)


def test_vif():
    expected = [variance_inflation_factor(X1, i) for i in range(1, X1.shape[1])]
    assert np.allclose(practice.vif(X), expected, rtol=1e-6)


def test_durbin_watson():
    assert np.isclose(practice.durbin_watson(np.array([1, 1, 1, -1, -1, -1])), 4 / 6)
    assert np.isclose(practice.durbin_watson(RESULT.resid), library_dw(RESULT.resid))


def test_chi_square():
    statistic, expected = practice.chi_square(np.array([[30, 20], [20, 30]]))
    assert np.isclose(statistic, 4.0) and np.allclose(expected, 25)
    table = np.array([[80, 136], [97, 87], [372, 119]])
    library = stats.chi2_contingency(table, correction=False)
    statistic, expected = practice.chi_square(table)
    assert np.isclose(statistic, library.statistic)
    assert np.allclose(expected, library.expected_freq)
