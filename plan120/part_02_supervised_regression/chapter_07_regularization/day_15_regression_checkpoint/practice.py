"""Day 15 practice: your own pipeline, saved model and API.

How to work:
  1. Write ONE function at a time (start with fit_numeric_steps).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_02_supervised_regression/chapter_07_regularization/day_15_regression_checkpoint -k test_fit_numeric

In fit_numeric_steps and apply_numeric_steps, use only NumPy (no SimpleImputer,
no StandardScaler). That is the "from scratch" part.
The other functions use the libraries.
"""

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def fit_numeric_steps(X_train):
    """Learn (medians, means, stds) from a 2-D array that may contain NaN.

    medians: the median of the known values in each column.
    means and stds: of each column AFTER filling the NaN with its median.
    Use np.std's default (divide by n), like StandardScaler.
    Hint: np.nanmedian(X_train, axis=0) and np.where(np.isnan(X_train), medians, X_train).
    """
    raise NotImplementedError("TODO: write fit_numeric_steps")


def apply_numeric_steps(X, medians, means, stds):
    """Fill NaN with the given medians, then return (value - mean) / std.

    Learn nothing from X here: use only the three arrays you were given.
    """
    raise NotImplementedError("TODO: write apply_numeric_steps")


def build_price_pipeline(numeric_columns, text_columns, model):
    """Return an UNFITTED model that learns log(price) and predicts in money.

    Inside: a Pipeline with
      1. a ColumnTransformer:
           numeric_columns -> SimpleImputer("median"), then StandardScaler
           text_columns    -> SimpleImputer("most_frequent"), then
                              OneHotEncoder(handle_unknown="ignore")
      2. the given model.
    Around it: TransformedTargetRegressor(..., func=np.log, inverse_func=np.exp).
    Hint: make_pipeline(...) for each column group.
    """
    raise NotImplementedError("TODO: write build_price_pipeline")


def slice_report(y_true, y_pred, groups):
    """Error by group. Return a DataFrame with one row for each group.

    Columns, in this order: "count", "mae", "mean_residual"
    (residual = true - predicted). The index is the group name.
    Sort by "mae", largest first.
    Hint: build a DataFrame with group, residual and absolute residual, then
    groupby("group").agg(...).
    """
    raise NotImplementedError("TODO: write slice_report")


def predict_csv(model_path, csv_path):
    """One call: a new CSV goes through the saved pipeline.

    model_path holds a dictionary saved with joblib:
        {"model": fitted pipeline, "columns": list of needed column names}
    Steps: load it; read the CSV; if a needed column is missing, raise ValueError
    with the missing names in the message; return model.predict on exactly those
    columns, in that order (extra columns are ignored).
    """
    raise NotImplementedError("TODO: write predict_csv")


def create_app(model, columns):
    """Return a FastAPI app with one endpoint: POST /predict.

    The request body is {"rows": [ {column: value, ...}, ... ]}.
    The answer is {"predictions": [numbers], "rows_with_gaps": [row positions]}
      - rows_with_gaps: positions (0, 1, ...) of rows where a needed value is null.
        The pipeline fills such gaps silently, so the API must say so.
    Answer with status 422 (raise HTTPException(422, ...)) when "rows" is empty
    or a needed column is missing.
    Hint: define a small class PredictRequest(BaseModel) with  rows: list[dict],
    and use table[columns].isna().any(axis=1) to find the gaps.
    """
    raise NotImplementedError("TODO: write create_app")
