"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

spec = importlib.util.spec_from_file_location("day39_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

LINE = np.array([[0.0], [1.0], [2.0], [3.0], [10.0]])                       # the five points of lesson section 5


def test_zscore_scores():
    train = np.array([[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]])               # mean (3, 30), std (1.633, 16.33)
    scores = practice.zscore_scores(train, np.array([[3.0, 30.0], [7.0, 30.0], [3.0, 70.0]]))
    assert np.allclose(scores, [0.0, 4 / np.std([1, 3, 5]), 40 / np.std([10, 30, 50])])
    rng = np.random.default_rng(0)
    big = rng.normal([5, 50], [1, 10], size=(200, 2))
    new = np.array([[5.0, 50.0], [8.0, 50.0], [5.0, 20.0]])
    expected = np.abs((new - big.mean(axis=0)) / big.std(axis=0)).max(axis=1)
    assert np.allclose(practice.zscore_scores(big, new), expected)


def test_c_factor():
    assert practice.c_factor(0) == 0 and practice.c_factor(1) == 0
    assert practice.c_factor(2) == 1
    assert np.isclose(practice.c_factor(6), 2.70664, atol=1e-4)
    assert np.isclose(practice.c_factor(256), 10.24477, atol=1e-4)


def test_isolation_score():
    assert np.isclose(practice.isolation_score(practice.c_factor(6), 6), 0.5)
    assert np.isclose(practice.isolation_score(1.0, 6), 0.774, atol=1e-3)
    assert np.isclose(practice.isolation_score(3.4, 6), 0.419, atol=1e-3)
    assert np.isclose(practice.isolation_score(0.0, 256), 1.0)
    assert np.allclose(practice.isolation_score(np.array([1.0, 3.4]), 6), [0.774, 0.419], atol=1e-3)


def test_precision_at_k():
    truth, scores = [1, 0, 1, 0, 1, 0], [0.9, 0.8, 0.7, 0.4, 0.3, 0.2]
    assert np.isclose(practice.precision_at_k(truth, scores, 3), 2 / 3)
    assert np.isclose(practice.precision_at_k(truth, scores, 1), 1.0)
    assert np.isclose(practice.precision_at_k(truth, scores, 6), 0.5)
    assert np.isclose(practice.precision_at_k([0, 1, 1], [0.5, 0.5, 0.1], 1), 0.0)       # a tie: the first row wins


def test_recall_at_k():
    truth, scores = [1, 0, 1, 0, 1, 0], [0.9, 0.8, 0.7, 0.4, 0.3, 0.2]
    assert np.isclose(practice.recall_at_k(truth, scores, 3), 2 / 3)
    assert np.isclose(practice.recall_at_k(truth, scores, 5), 1.0)
    assert np.isclose(practice.recall_at_k(truth, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 2), 1 / 3)


def test_local_outlier_factor():
    assert np.allclose(practice.local_outlier_factor(LINE, 2), [1, 1, 1, 1, 5])
    rng = np.random.default_rng(0)
    cloud = np.vstack([rng.normal(0, 1, (150, 2)), rng.uniform(5, 8, (4, 2))])
    expected = -LocalOutlierFactor(n_neighbors=15).fit(cloud).negative_outlier_factor_
    assert np.allclose(practice.local_outlier_factor(cloud, 15), expected)


def made_up_model():
    rng = np.random.default_rng(1)
    rows = rng.normal([5.0, 8.0], [0.3, 1.0], size=(500, 2))
    return IsolationForest(n_estimators=50, random_state=0).fit(rows)


def test_create_app():
    from fastapi.testclient import TestClient

    model = made_up_model()
    app = practice.create_app(model, ["small", "big"], threshold=0.6, limits={"small": 9.0})
    client = TestClient(app)
    rows = [{"small": 5.0, "big": 8.0}, {"small": 5.0, "big": 14.0}, {"small": 10.0, "big": 8.0}]
    answer = client.post("/score", json={"rows": rows})
    assert answer.status_code == 200
    body = answer.json()
    expected = -model.score_samples(np.array([[r["small"], r["big"]] for r in rows]))
    assert np.allclose(body["scores"], expected, atol=1e-4)
    assert body["rules"] == [[], [], ["small"]]
    assert body["alert"] == [bool(s >= 0.6) or i == 2 for i, s in enumerate(expected)]
    assert body["alert"][2] is True                                           # the rule alone is enough
    assert client.post("/score", json={"rows": []}).status_code == 422
    assert client.post("/score", json={"rows": [{"small": 5.0}]}).status_code == 422
    assert client.post("/score", json={"rows": [rows[0], {"big": 1.0}]}).status_code == 422       # check EVERY row
