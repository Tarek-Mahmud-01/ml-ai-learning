"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

spec = importlib.util.spec_from_file_location("day20_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)


def random_data(seed, n=300, rounded=False):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    scores = rng.normal(0, 1, n) + 1.2 * y
    return y, (np.round(scores, 1) if rounded else scores)       # rounding makes tied scores


def test_confusion_counts():
    y_true = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    y_pred = np.array([1, 0, 1, 0, 1, 0, 0, 1])
    result = practice.confusion_counts(y_true, y_pred)
    assert tuple(int(v) for v in result) == (3, 1, 1, 3)
    y, s = random_data(1)
    pred = (s > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    assert tuple(int(v) for v in practice.confusion_counts(y, pred)) == (tp, fp, fn, tn)


def test_precision_recall_f1():
    precision, recall, f1 = practice.precision_recall_f1(40, 10, 20)       # the lesson's 2x2 table
    assert np.isclose(precision, 0.8) and np.isclose(recall, 2 / 3) and np.isclose(f1, 8 / 11)
    y, s = random_data(2)
    pred = (s > 0.7).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    precision, recall, f1 = practice.precision_recall_f1(tp, fp, fn)
    assert np.isclose(precision, precision_score(y, pred))
    assert np.isclose(recall, recall_score(y, pred))
    assert np.isclose(f1, f1_score(y, pred))
    assert practice.precision_recall_f1(0, 0, 5) == (0.0, 0.0, 0.0)         # nothing predicted positive


def test_roc_points():
    for rounded in [False, True]:
        y, s = random_data(3, rounded=rounded)
        fpr, tpr = practice.roc_points(y, s)
        expected_fpr, expected_tpr, _ = roc_curve(y, s, drop_intermediate=False)
        assert np.allclose(fpr, expected_fpr) and np.allclose(tpr, expected_tpr)
    fpr, tpr = practice.roc_points(np.array([1, 0, 1, 0]), np.array([0.9, 0.6, 0.4, 0.1]))
    assert np.allclose(fpr, [0, 0, 0.5, 0.5, 1]) and np.allclose(tpr, [0, 0.5, 0.5, 1, 1])


def test_auc_from_pairs():
    assert np.isclose(practice.auc_from_pairs(np.array([1, 1, 1, 1, 0, 0, 0, 0]),
                                              np.array([0.9, 0.8, 0.6, 0.4, 0.7, 0.5, 0.3, 0.2])), 0.8125)
    for rounded in [False, True]:                                           # with ties, a pair counts 0.5
        y, s = random_data(4, rounded=rounded)
        assert np.isclose(practice.auc_from_pairs(y, s), roc_auc_score(y, s))


def test_average_precision():
    y = np.array([1, 0, 1, 0])
    s = np.array([0.9, 0.6, 0.4, 0.1])
    assert np.isclose(practice.average_precision(y, s), 0.5 * 1.0 + 0.5 * (2 / 3))
    for rounded in [False, True]:
        y, s = random_data(5, rounded=rounded)
        assert np.isclose(practice.average_precision(y, s), average_precision_score(y, s))


def test_averaged_f1():
    cm = np.array([[85, 4, 1], [3, 4, 1], [1, 1, 0]])                       # the lesson's made-up table
    macro, micro, weighted = practice.averaged_f1(cm)
    y_true = np.repeat([0, 1, 2], cm.sum(axis=1))
    y_pred = np.concatenate([np.repeat(np.arange(3), row) for row in cm])
    assert np.isclose(macro, f1_score(y_true, y_pred, average="macro"))
    assert np.isclose(micro, f1_score(y_true, y_pred, average="micro"))
    assert np.isclose(weighted, f1_score(y_true, y_pred, average="weighted"))
    assert np.isclose(micro, 0.89)
    macro, micro, weighted = practice.averaged_f1(np.array([[5, 0, 0], [0, 5, 0], [0, 0, 0]]))
    assert np.isclose(macro, 2 / 3) and np.isclose(micro, 1.0)               # class 2 never appears: F1 = 0
