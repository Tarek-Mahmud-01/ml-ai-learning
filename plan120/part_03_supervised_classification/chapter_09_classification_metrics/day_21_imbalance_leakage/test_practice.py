"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.utils.class_weight import compute_class_weight

spec = importlib.util.spec_from_file_location("day21_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)


def on_a_line(p, X_min, k):
    """True if p = X_min[a] + lam * (X_min[b] - X_min[a]) with 0 <= lam <= 1 and b one of the k nearest others of a."""
    for a in range(len(X_min)):
        d = np.linalg.norm(X_min - X_min[a], axis=1)
        d[a] = np.inf
        for b in np.argsort(d)[:k]:
            u = X_min[b] - X_min[a]
            lam = (p - X_min[a]) @ u / (u @ u)
            if -1e-9 <= lam <= 1 + 1e-9 and np.linalg.norm(X_min[a] + lam * u - p) < 1e-9:
                return True
    return False


def test_class_weights():
    w = practice.class_weights([0] * 980 + [1] * 20)
    assert np.isclose(w[0], 1000 / (2 * 980)) and np.isclose(w[1], 25.0)
    w = practice.class_weights(np.array([0] * 50 + [1] * 30 + [2] * 20))
    assert np.isclose(w[0], 100 / 150) and np.isclose(w[1], 100 / 90) and np.isclose(w[2], 100 / 60)
    y = np.random.default_rng(0).choice([0, 1, 2, 3], 500, p=[0.6, 0.25, 0.1, 0.05])
    theirs = compute_class_weight("balanced", classes=np.arange(4), y=y)
    assert np.allclose([practice.class_weights(y)[c] for c in range(4)], theirs)


def test_smote_lies_on_lines():
    X_min = np.random.default_rng(1).normal(size=(12, 3))
    for k in (1, 3, 5):
        new = np.asarray(practice.smote(X_min, 30, k=k, seed=0))
        assert new.shape == (30, 3)
        assert all(on_a_line(p, X_min, k) for p in new), f"a new point is not on a line to one of the {k} nearest rows"


def test_smote_details():
    X_min = np.random.default_rng(2).normal(size=(10, 2))
    before = X_min.copy()
    a = np.asarray(practice.smote(X_min, 8, k=3, seed=5))
    b = np.asarray(practice.smote(X_min, 8, k=3, seed=5))
    c = np.asarray(practice.smote(X_min, 8, k=3, seed=6))
    assert np.array_equal(X_min, before), "do not change the input"
    assert np.array_equal(a, b), "the same seed must give the same points"
    assert not np.allclose(a, c), "another seed must give other points"
    five = np.array([[1.0, 2.0], [2.0, 4.0], [4.0, 3.0], [5.0, 5.0], [8.0, 1.0]])
    far = np.asarray(practice.smote(five, 200, k=2, seed=0))
    assert all(on_a_line(p, five, 2) for p in far)


def test_random_oversample():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 2))
    y = np.array([0] * 50 + [1] * 10)
    X_new, y_new = practice.random_oversample(X, y, seed=0)
    assert np.bincount(y_new).tolist() == [50, 50]
    assert np.array_equal(X_new[:60], X) and np.array_equal(y_new[:60], y)
    extra = X_new[60:]
    assert all(any(np.array_equal(row, m) for m in X[y == 1]) for row in extra), "extra rows must be copies of minority rows"
    assert np.array_equal(X_new, practice.random_oversample(X, y, seed=0)[0])
    X2, y2 = practice.random_oversample(X[:20], np.array([0, 1] * 10), seed=0)
    assert len(y2) == 20
    # the minority can be class 0
    X3, y3 = practice.random_oversample(X, 1 - y, seed=0)
    assert np.bincount(y3).tolist() == [50, 50]


def test_tomek_links():
    line = np.array([[1.0], [2.0], [3.0], [7.0], [8.0], [3.4], [6.6], [9.5]])
    labels = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    assert practice.tomek_links(line, labels) == [(2, 5), (3, 6)]
    assert practice.tomek_links(line, np.zeros(8, int)) == []
    rng = np.random.default_rng(4)
    X = rng.normal(size=(80, 2))
    y = (X[:, 0] + rng.normal(0, 0.8, 80) > 0).astype(int)
    d = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(d, np.inf)
    nearest = d.argmin(axis=1)
    expected = [(i, int(j)) for i, j in enumerate(nearest) if i < j and nearest[j] == i and y[i] != y[j]]
    assert len(expected) > 0
    assert practice.tomek_links(X, y) == expected


def test_best_f1_cut():
    cut, f1 = practice.best_f1_cut([0, 0, 1, 1, 1], [0.1, 0.4, 0.35, 0.8, 0.9])
    assert np.isclose(cut, 0.35) and np.isclose(f1, 6 / 7)
    cut, f1 = practice.best_f1_cut([1, 0, 0, 1], [1, 2, 3, 4])           # cuts 1 and 4 both give F1 = 2/3: the smaller wins
    assert cut == 1 and np.isclose(f1, 2 / 3)
    rng = np.random.default_rng(5)
    y = (rng.random(300) < 0.1).astype(int)
    s = np.clip(0.25 * y + rng.random(300) * 0.8, 0, 1)
    p, r, cuts = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1])
    cut, f1 = practice.best_f1_cut(y, s)
    assert np.isclose(f1, np.nanmax(f)) and np.isclose(cut, cuts[np.nanargmax(f)])


def test_inside_folds():
    rng = np.random.default_rng(6)
    ids = np.arange(200, dtype=float)
    X = np.c_[ids, rng.normal(size=200)]
    y = np.zeros(200, int)
    y[rng.choice(200, 30, replace=False)] = 1
    folds = practice.inside_folds(X, y, n_splits=5, seed=0)
    assert len(folds) == 5
    seen = []
    for X_fit, y_fit, X_check, y_check in folds:
        fit_ids, check_ids = set(X_fit[:, 0]), set(X_check[:, 0])
        assert not fit_ids & check_ids, "a checking row must never be in the fitting rows"
        assert len(check_ids) == len(X_check) == len(y_check), "the checking rows must not be copied or resampled"
        assert np.array_equal(y_check, y[X_check[:, 0].astype(int)]) and np.array_equal(X_check[:, 1], X[X_check[:, 0].astype(int), 1])
        assert np.bincount(y_fit)[0] == np.bincount(y_fit)[1], "the fitting rows must have equal classes"
        assert abs(int(y_check.sum()) - 6) <= 1, "the checking rows must keep the real class share (stratified)"
        seen += list(check_ids)
    assert sorted(seen) == list(ids), "every row must be a checking row exactly once"


def test_leaky_columns():
    rng = np.random.default_rng(7)
    y = (rng.random(400) < 0.2).astype(int)
    noise = rng.normal(size=400)
    weak = y + rng.normal(0, 1.0, 400)                  # AUC about 0.76
    almost_the_label = y + rng.normal(0, 0.05, 400)     # AUC about 1.0
    upside_down = -y + rng.normal(0, 0.05, 400)         # AUC about 0.0, which is just as leaky
    X = np.c_[noise, weak, almost_the_label, upside_down]
    names = ["noise", "weak", "almost_the_label", "upside_down"]
    assert practice.leaky_columns(X, y, names) == ["almost_the_label", "upside_down"]
    assert practice.leaky_columns(X, y, names, limit=0.7) == ["weak", "almost_the_label", "upside_down"]
    assert practice.leaky_columns(X[:, :2], y, names[:2]) == []
