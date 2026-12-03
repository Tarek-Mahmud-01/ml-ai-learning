"""The spam API of the checkpoint (a learning server: no login, no rate limits).

From this day folder:
  1) train and save the model once:
         ..\\..\\..\\..\\venv\\Scripts\\python.exe train_model.py
  2) start the server:
         ..\\..\\..\\..\\venv\\Scripts\\python.exe -m uvicorn app:server --factory
  3) open http://127.0.0.1:8000/docs and try POST /predict

Loading a joblib file can run code. Load only model files that you made or trust.
Day 26 shows a stricter input check (booleans, NaN, percent columns). Here Pydantic checks the types.
"""

import os
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

MAX_ROWS = 1000


class PredictRequest(BaseModel):
    rows: list[dict[str, float]]          # a list of rows; each row maps a column name to a number


def row_problem(row, columns):
    """Return a short text that says what is wrong with ONE row, or None."""
    if set(row) != set(columns):
        wrong = sorted(set(row) ^ set(columns))
        return f"the columns must be exactly the {len(columns)} spambase columns; problem with {wrong[:3]}"
    if any(not np.isfinite(value) or value < 0 for value in row.values()):
        return "every value must be a finite number that is 0 or more"
    return None


def build_app(model, columns, name, cv_accuracy):
    """Return a FastAPI app with GET /health and POST /predict for a fitted two-class model."""
    app = FastAPI(title="Spam benchmark API")

    @app.exception_handler(RequestValidationError)
    def wrong_shape(request, error):
        return JSONResponse(status_code=422, content={"detail": 'send {"rows": [ {column: number, ...}, ... ]}'})

    @app.get("/health")
    def health():
        return {"model": name, "columns": len(columns), "cv_accuracy": cv_accuracy}

    @app.post("/predict")
    def predict(request: PredictRequest):
        if not 1 <= len(request.rows) <= MAX_ROWS:
            raise HTTPException(422, f"send 1 to {MAX_ROWS} rows")
        for position, row in enumerate(request.rows):          # check EVERY row before the model sees anything
            problem = row_problem(row, columns)
            if problem:
                raise HTTPException(422, f"row {position}: {problem}")
        table = np.array([[row[c] for c in columns] for row in request.rows], dtype=float)
        chance = model.predict_proba(table)[:, 1]              # column 1 = class 1 = spam
        return {"spam_probability": [round(float(p), 4) for p in chance],
                "label": ["spam" if p >= 0.5 else "not spam" for p in chance]}

    return app


def server():
    """Used by `uvicorn app:server --factory`. Loads the saved model once, at start-up."""
    path = Path(os.environ.get("MODEL_PATH", Path(__file__).with_name("spam_model.joblib")))
    saved = joblib.load(path)
    return build_app(saved["model"], saved["columns"], saved["name"], saved["cv_accuracy"])
