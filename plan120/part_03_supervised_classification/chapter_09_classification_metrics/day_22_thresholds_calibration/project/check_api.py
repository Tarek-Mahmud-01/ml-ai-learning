"""Tests for the churn API (the checkpoint of Days 16 to 22).

Run from the project folder (h:\\ml&ai_learning):
    venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_22_thresholds_calibration/project/check_api.py

The file is not called test_*.py on purpose: the day's own tests (test_practice.py) must fail
until you write practice.py, and these tests do not depend on it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import app  # noqa: E402
from churn_model import THRESHOLD  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app)

QUIET = {"call_failures": 2, "complaints": 0, "subscription_length": 36, "charge_amount": 1, "seconds_of_use": 5000,
         "frequency_of_use": 80, "frequency_of_sms": 90, "distinct_called_numbers": 25, "age_group": 3,
         "tariff_plan": 1, "status": 1, "age": 30, "customer_value": 600.0}
AT_RISK = {**QUIET, "complaints": 1, "status": 2, "seconds_of_use": 300, "frequency_of_use": 6,
           "frequency_of_sms": 2, "distinct_called_numbers": 3, "customer_value": 20.0}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_predict_shape_and_range():
    response = client.post("/predict", json=QUIET)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"churn_probability", "threshold", "send_offer"}
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["threshold"] == round(THRESHOLD, 4)


def test_offer_follows_the_threshold():
    for customer in (QUIET, AT_RISK):
        body = client.post("/predict", json=customer).json()
        assert body["send_offer"] == (body["churn_probability"] >= THRESHOLD)


def test_at_risk_customer_scores_higher():
    quiet = client.post("/predict", json=QUIET).json()
    at_risk = client.post("/predict", json=AT_RISK).json()
    assert at_risk["churn_probability"] > quiet["churn_probability"]
    assert at_risk["send_offer"] is True


def test_every_real_row_is_accepted():
    from churn_model import FEATURES, load_split
    from pydantic import ValidationError

    from app import Customer

    train, validation, _ = load_split()                    # the test rows stay untouched
    for part in (train, validation):
        for _, row in part[FEATURES].iterrows():
            try:
                Customer(**row.to_dict())
            except ValidationError as error:
                raise AssertionError(f"a real customer was rejected: {row.to_dict()}") from error


def test_bad_input_is_rejected():
    assert client.post("/predict", json={**QUIET, "seconds_of_use": -5}).status_code == 422
    assert client.post("/predict", json={**QUIET, "complaints": 2}).status_code == 422
    missing = {key: value for key, value in QUIET.items() if key != "age"}
    assert client.post("/predict", json=missing).status_code == 422
