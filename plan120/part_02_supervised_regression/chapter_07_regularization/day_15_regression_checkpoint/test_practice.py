"""Checks for practice.py. Run with pytest, not with the Run button."""

import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

spec = importlib.util.spec_from_file_location("day15_practice", Path(__file__).with_name("practice.py"))
practice = importlib.util.module_from_spec(spec)
spec.loader.exec_module(practice)

TINY = np.array([[10.0, 1.0], [20.0, np.nan], [30.0, 3.0], [np.nan, 5.0]])


def made_up_homes(n=60, seed=0):
    """Made-up noiseless data: price = exp(5 + 0.01*area + 0.5 if house)."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({"area": rng.uniform(50, 200, n), "kind": rng.choice(["flat", "house"], n)})
    price = np.exp(5 + 0.01 * table.area + 0.5 * (table.kind == "house"))
    return table, price.to_numpy()


def reference_model():
    """A fitted pipeline built here, so that two tests do not depend on your other functions."""
    columns = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["area"]),
        ("words", OneHotEncoder(handle_unknown="ignore"), ["kind"])])
    table, price = made_up_homes()
    return Pipeline([("columns", columns), ("model", Ridge(alpha=1.0))]).fit(table, price)


def test_fit_numeric_steps():
    medians, means, stds = practice.fit_numeric_steps(TINY)
    assert np.allclose(medians, [20, 3])
    assert np.allclose(means, [20, 3])
    assert np.allclose(stds, [np.sqrt(50), np.sqrt(2)])


def test_apply_numeric_steps():
    rng = np.random.default_rng(3)
    train, new = rng.normal(10, 3, (40, 3)), rng.normal(15, 5, (12, 3))
    train[rng.random(train.shape) < 0.15] = np.nan
    new[rng.random(new.shape) < 0.25] = np.nan
    library = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(train)
    steps = practice.fit_numeric_steps(train)
    assert np.allclose(practice.apply_numeric_steps(new, *steps), library.transform(new))
    # new data must not change what was learned: one row alone gives the same result
    assert np.allclose(practice.apply_numeric_steps(new[:1], *steps), library.transform(new[:1]))


def test_build_price_pipeline():
    table, price = made_up_homes()
    model = practice.build_price_pipeline(["area"], ["kind"], LinearRegression()).fit(table, price)
    assert np.allclose(model.predict(table), price, rtol=1e-6)
    gaps = pd.DataFrame({"area": [np.nan, 120.0], "kind": ["house", "boat"]})
    filled = pd.DataFrame({"area": [table.area.median()], "kind": ["house"]})
    result = model.predict(gaps)
    assert np.all(result > 0)
    assert np.isclose(result[0], model.predict(filled)[0])       # the TRAINING median fills the gap


def test_slice_report():
    report = practice.slice_report(np.array([10.0, 20.0, 30.0, 40.0]), np.array([12.0, 18.0, 33.0, 40.0]),
                                   np.array(["a", "a", "b", "b"]))
    assert list(report.columns) == ["count", "mae", "mean_residual"]
    assert list(report.index) == ["a", "b"]
    assert report.loc["a"].tolist() == [2, 2.0, 0.0]
    assert report.loc["b"].tolist() == [2, 1.5, -1.5]


def test_predict_csv(tmp_path):
    model = reference_model()
    joblib.dump({"model": model, "columns": ["area", "kind"]}, tmp_path / "model.joblib")
    new = pd.DataFrame({"shop": ["x", "y", "z"], "kind": ["house", "flat", "boat"], "area": [80.0, np.nan, 150.0]})
    new.to_csv(tmp_path / "new.csv", index=False)
    result = practice.predict_csv(tmp_path / "model.joblib", tmp_path / "new.csv")
    assert np.allclose(result, model.predict(new[["area", "kind"]]))
    new.drop(columns="kind").to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="kind"):
        practice.predict_csv(tmp_path / "model.joblib", tmp_path / "bad.csv")


def test_create_app():
    model = reference_model()
    app = practice.create_app(model, ["area", "kind"])
    from fastapi.testclient import TestClient

    client = TestClient(app)
    rows = [{"area": 80.0, "kind": "house"}, {"area": None, "kind": "flat"}, {"area": 120.0, "kind": "flat"}]
    answer = client.post("/predict", json={"rows": rows})
    assert answer.status_code == 200
    assert np.allclose(answer.json()["predictions"], model.predict(pd.DataFrame(rows)), atol=0.01)
    assert answer.json()["rows_with_gaps"] == [1]
    assert client.post("/predict", json={"rows": []}).status_code == 422
    assert client.post("/predict", json={"rows": [{"area": 80.0}]}).status_code == 422
