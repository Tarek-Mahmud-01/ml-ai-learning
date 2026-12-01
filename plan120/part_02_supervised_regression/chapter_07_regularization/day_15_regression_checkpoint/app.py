"""The Price predictor web API (a learning server, with no login or rate limits).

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
from pydantic import BaseModel


class PredictRequest(BaseModel):
    rows: list[dict]


def build_app(model, columns):
    """Return a FastAPI app with POST /predict for a fitted pipeline."""
    app = FastAPI(title="Price predictor")

    @app.post("/predict")
    def predict(request: PredictRequest):
        if not request.rows:
            raise HTTPException(422, "send at least one row")
        # Check EVERY row. A table has a column if any one row has it, so a
        # table-level check would let an incomplete row through.
        for position, row in enumerate(request.rows):
            missing = [c for c in columns if c not in row]
            if missing:
                raise HTTPException(422, f"row {position} is missing columns: {missing}")
        table = pd.DataFrame(request.rows)
        try:
            prices = model.predict(table[columns])
        except ValueError as problem:  # for example text in a number column
            raise HTTPException(422, f"bad value: {problem}")
        return {"predictions": [round(float(p), 2) for p in prices]}

    return app


def server():
    """Used by `uvicorn app:server --factory`. Loads the model once, at start-up."""
    path = Path(os.environ.get("MODEL_PATH", Path(__file__).with_name("price_model.joblib")))
    saved = joblib.load(path)
    return build_app(saved["model"], saved["columns"])
