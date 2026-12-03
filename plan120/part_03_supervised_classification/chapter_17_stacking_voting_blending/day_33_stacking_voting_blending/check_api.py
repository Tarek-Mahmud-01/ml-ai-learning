"""Tests of the spam API (checkpoint B3). They need no server: TestClient calls the app inside Python.

Run with pytest from the project folder:
    venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_17_stacking_voting_blending/day_33_stacking_voting_blending/check_api.py

The file is not called test_*.py on purpose: the command for test_practice.py then runs only your practice tests.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import build_app
from ens_tools import benchmark_models, spam_split

NAME = "extra trees"


@pytest.fixture(scope="module")
def setup():
    return make_client()


def make_client():
    """Fit the chosen model on the training rows and wrap it in the API. Return (client, model, columns, validation rows)."""
    X, y, X_val, y_val, columns = spam_split()
    model = {name: m for name, _, m in benchmark_models()}[NAME].fit(X, y)
    client = TestClient(build_app(model, columns, NAME, 0.9477))
    return client, model, columns, X_val


def row_of(values, columns):
    return {column: float(value) for column, value in zip(columns, values)}


def test_health(setup):
    client, _, columns, _ = setup
    answer = client.get("/health")
    assert answer.status_code == 200
    assert answer.json() == {"model": NAME, "columns": len(columns), "cv_accuracy": 0.9477}


def test_predict_matches_model(setup):
    client, model, columns, X_val = setup
    rows = [row_of(values, columns) for values in X_val[:5]]
    answer = client.post("/predict", json={"rows": rows})
    assert answer.status_code == 200
    assert np.allclose(answer.json()["spam_probability"], model.predict_proba(X_val[:5])[:, 1], atol=1e-4)
    assert answer.json()["label"] == ["spam" if p >= 0.5 else "not spam" for p in model.predict_proba(X_val[:5])[:, 1]]


def test_refuses_bad_input(setup):
    client, _, columns, X_val = setup
    good = row_of(X_val[0], columns)
    short = {k: v for k, v in good.items() if k != "word_freq_free"}
    extra = {**good, "unknown_column": 1.0}
    cases = [[], [short], [good, short], [extra], [{**good, "word_freq_free": "text"}], [{**good, "word_freq_free": -1.0}],
             [{**good, "word_freq_free": None}]]
    for rows in cases:
        assert client.post("/predict", json={"rows": rows}).status_code == 422
    assert client.post("/predict", json={"nothing": 1}).status_code == 422
    assert client.post("/predict", json={"rows": [good]}).status_code == 200
