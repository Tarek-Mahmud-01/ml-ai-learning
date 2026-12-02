"""The spam predictor web API (a learning server: no login, no rate limits).

From this day folder:
  1) train and save the model once:
         ..\\..\\..\\..\\venv\\Scripts\\python.exe train_model.py
  2) start the server:
         ..\\..\\..\\..\\venv\\Scripts\\python.exe -m uvicorn app:server --factory
  3) open http://127.0.0.1:8000/docs and try POST /predict

Loading a joblib file can run code. Load only model files that you made or trust.
"""

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

MAX_ROWS = 1000
MAX_VALUE = 1_000_000_000


class PredictRequest(BaseModel):
    rows: list[dict]


def row_problem(row, columns):
    """Return a short text that says what is wrong with ONE row, or None."""
    missing = [c for c in columns if c not in row]
    if missing:
        return f"{len(missing)} columns are missing, for example {missing[:3]}"
    for column in columns:
        value = row[column]
        # null, text and true/false are refused (Python counts True as the number 1)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{column} must be a number"
        top = 100 if column.startswith(("word_freq_", "char_freq_")) else MAX_VALUE   # percent columns
        if not 0 <= value <= top:                      # also False for NaN and infinity
            return f"{column} must be from 0 to {top}"
    return None


def build_app(model, columns):
    """Return a FastAPI app with POST /predict for a fitted classifier."""
    app = FastAPI(title="Spam predictor")

    @app.exception_handler(RequestValidationError)
    def wrong_shape(request, error):
        # The default answer repeats the input. NaN cannot be written as JSON,
        # so the default answer can crash with status 500.
        return JSONResponse(status_code=422, content={"detail": 'send {"rows": [ {...}, ... ]}'})

    @app.post("/predict")
    def predict(request: PredictRequest):
        if not 1 <= len(request.rows) <= MAX_ROWS:
            raise HTTPException(422, f"send 1 to {MAX_ROWS} rows")
        # Check EVERY row before the model sees anything.
        for position, row in enumerate(request.rows):
            problem = row_problem(row, columns)
            if problem:
                raise HTTPException(422, f"row {position}: {problem}")
        table = pd.DataFrame(request.rows)[columns].to_numpy(float)
        chance = model.predict_proba(table)[:, 1]      # column 1 = class 1 = spam
        return {"spam_probability": [round(float(p), 4) for p in chance],
                "label": ["spam" if p >= 0.5 else "not spam" for p in chance]}

    return app


def server():
    """Used by `uvicorn app:server --factory`. Loads the model once, at start-up."""
    path = Path(os.environ.get("MODEL_PATH", Path(__file__).with_name("spam_model.joblib")))
    saved = joblib.load(path)
    return build_app(saved["model"], saved["columns"])
