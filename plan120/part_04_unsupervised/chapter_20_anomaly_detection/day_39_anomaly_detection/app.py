"""The Anomaly service: a learning server (no login, no rate limits).

From this day folder:
  1) train and save the model once:
         ..\\..\\..\\..\\venv\\Scripts\\python.exe train_model.py
  2) start the server:
         ..\\..\\..\\..\\venv\\Scripts\\python.exe -m uvicorn app:server --factory
  3) open http://127.0.0.1:8000/docs and try POST /score

Loading a joblib file can run code. Load only model files that you made or trust.
"""

import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class ScoreRequest(BaseModel):
    rows: list[dict]


def build_app(model, columns, threshold, limits=None):
    """Return a FastAPI app with POST /score for a fitted detector.

    model      has score_samples(X): a BIGGER value means MORE NORMAL (the scikit-learn way)
    threshold  an alert when the anomaly score (minus score_samples) is at or above it
    limits     {column: limit}: a rule fires when the value of the column is above the limit
    """
    limits = limits or {}
    app = FastAPI(title="Anomaly service")

    @app.post("/score")
    def score(request: ScoreRequest):
        if not request.rows:
            raise HTTPException(422, "send at least one row")
        for position, row in enumerate(request.rows):                  # check EVERY row
            missing = [c for c in columns if c not in row]
            if missing:
                raise HTTPException(422, f"row {position} is missing columns: {missing}")
        try:
            table = pd.DataFrame(request.rows)[columns].astype(float)
        except (TypeError, ValueError) as problem:                     # for example a word in a number column
            raise HTTPException(422, f"bad value: {problem}")
        if table.isna().any().any():
            raise HTTPException(422, "a value is empty (null)")
        scores = -model.score_samples(table.to_numpy())
        rules = [[c for c, limit in limits.items() if row[c] > limit] for row in table.to_dict("records")]
        return {
            "scores": [round(float(s), 4) for s in scores],
            "rules": rules,
            "alert": [bool(s >= threshold or fired) for s, fired in zip(scores, rules)],
        }

    return app


def server():
    """Used by `uvicorn app:server --factory`. Loads the model once, at start-up."""
    path = Path(os.environ.get("MODEL_PATH", Path(__file__).with_name("anomaly_model.joblib")))
    saved = joblib.load(path)
    return build_app(saved["model"], saved["columns"], saved["threshold"], saved["limits"])
