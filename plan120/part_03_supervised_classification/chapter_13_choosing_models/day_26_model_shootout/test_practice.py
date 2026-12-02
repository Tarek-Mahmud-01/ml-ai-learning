"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

spec = importlib.util.spec_from_file_location("day26_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

COLUMNS = ["word_freq_free", "char_freq_exclamation", "capital_run_length_total"]
GOOD = {"word_freq_free": 0.5, "char_freq_exclamation": 0.2, "capital_run_length_total": 120}


def test_stratified_folds():
    y = np.array([1] * 20 + [0] * 33 + [2] * 7)
    fold = practice.stratified_folds(y, 5)
    assert fold.shape == y.shape
    assert set(np.unique(fold)) == {0, 1, 2, 3, 4}
    for label in (0, 1, 2):
        sizes = np.bincount(fold[y == label], minlength=5)
        assert sizes.max() - sizes.min() <= 1                # the class is dealt evenly
        assert sizes.sum() == (y == label).sum()
    assert np.array_equal(fold, practice.stratified_folds(y, 5))                 # same seed, same folds
    assert not np.array_equal(fold, practice.stratified_folds(y, 5, seed=1))     # another seed, other folds
    assert not np.array_equal(fold[:20], np.arange(20) % 5)                      # the rows were shuffled first


def test_cv_summary():
    mean, std = practice.cv_summary([0.90, 0.92, 0.94, 0.88, 0.96])
    assert np.isclose(mean, 0.92)
    assert np.isclose(std, np.sqrt(0.0008))
    mean, std = practice.cv_summary(np.array([0.5, 0.5]))
    assert np.isclose(mean, 0.5) and np.isclose(std, 0.0)


def test_macro_f1():
    # lesson section 4: 6 spam found, 2 missed, 1 false alarm, 11 real mails passed
    y_true = np.array([1] * 8 + [0] * 12)
    y_pred = np.array([1] * 6 + [0] * 2 + [1] * 1 + [0] * 11)
    assert np.isclose(practice.macro_f1(y_true, y_pred), 0.84)
    rng = np.random.default_rng(3)
    a = rng.integers(0, 4, 200)
    b = np.where(rng.random(200) < 0.6, a, rng.integers(0, 4, 200))
    assert np.isclose(practice.macro_f1(a, b), f1_score(a, b, average="macro"))
    assert np.isclose(practice.macro_f1([0, 0, 1, 1], [1, 1, 0, 0]), 0.0)


def test_one_se_choice():
    names = ["simple", "middle", "complex"]
    best = [0.90, 0.92, 0.94, 0.88, 0.96]                    # mean 0.92, SE 0.0141, line 0.906
    assert practice.one_se_choice(names, [[0.91] * 5, [0.915] * 5, best]) == "simple"    # 0.91 is above the line
    assert practice.one_se_choice(names, [[0.90] * 5, [0.915] * 5, best]) == "middle"    # 0.90 is below it
    assert practice.one_se_choice(names, [[0.80] * 5, [0.70] * 5, best]) == "complex"
    assert practice.one_se_choice(names, [best, [0.80] * 5, [0.70] * 5]) == "simple"     # the best is simplest


def test_row_problem():
    assert practice.row_problem(GOOD, COLUMNS) is None
    assert practice.row_problem({**GOOD, "capital_run_length_total": 5000}, COLUMNS) is None   # not a percent
    missing = {k: v for k, v in GOOD.items() if k != "word_freq_free"}
    bad_values = [None, "0.5", True, False, [1], -1, float("nan"), float("inf"), 250]
    assert isinstance(practice.row_problem(missing, COLUMNS), str)
    for value in bad_values:
        problem = practice.row_problem({**GOOD, "word_freq_free": value}, COLUMNS)
        assert isinstance(problem, str) and problem, f"value {value!r} should be refused"
    assert isinstance(practice.row_problem({**GOOD, "capital_run_length_total": -3}, COLUMNS), str)


def make_client():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, size=(200, 3))
    y = (X[:, 0] + X[:, 1] + rng.normal(0, 2, 200) > 10).astype(int)
    model = LogisticRegression().fit(X, y)
    return TestClient(practice.create_app(model, COLUMNS)), model


def test_create_app_predicts():
    client, model = make_client()
    rows = [{"word_freq_free": 8, "char_freq_exclamation": 7, "capital_run_length_total": 1},
            {"word_freq_free": 1, "char_freq_exclamation": 0.5, "capital_run_length_total": 9}]
    answer = client.post("/predict", json={"rows": rows})
    assert answer.status_code == 200
    expected = model.predict_proba(np.array([[8, 7, 1], [1, 0.5, 9]], dtype=float))[:, 1]
    assert np.allclose(answer.json()["spam_probability"], expected, atol=1e-4)


def test_create_app_refuses():
    client, _ = make_client()
    assert client.post("/predict", json={"rows": []}).status_code == 422
    short = {k: v for k, v in GOOD.items() if k != "word_freq_free"}
    cases = [[short], [GOOD, short], [{**GOOD, "word_freq_free": None}], [{**GOOD, "word_freq_free": True}],
             [{**GOOD, "word_freq_free": "0.5"}], [{**GOOD, "char_freq_exclamation": 250}], [{**GOOD, "word_freq_free": -1}]]
    for rows in cases:
        assert client.post("/predict", json={"rows": rows}).status_code == 422
    assert client.post("/predict", json={"rows": [GOOD]}).status_code == 200
