"""The churn API of the Day 22 mini-project.

Start it from this folder with:   uvicorn app:app --port 8000
Then open http://127.0.0.1:8000/docs in a browser.
The model is trained when the program starts (about a second).
"""

import pandas as pd
from churn_model import FEATURES, THRESHOLD, train
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Churn API", description="Probability that a phone customer leaves, and an offer decision.")
model = train()


class Customer(BaseModel):
    """One customer. The ranges follow the UCI description of the columns and the values in the file."""

    call_failures: int = Field(ge=0)
    complaints: int = Field(ge=0, le=1)
    subscription_length: int = Field(ge=0)
    charge_amount: int = Field(ge=0, le=10)       # the UCI page says 0 to 9, but 7 of the 3,150 rows have 10
    seconds_of_use: int = Field(ge=0)
    frequency_of_use: int = Field(ge=0)
    frequency_of_sms: int = Field(ge=0)
    distinct_called_numbers: int = Field(ge=0)
    age_group: int = Field(ge=1, le=5)
    tariff_plan: int = Field(ge=1, le=2)
    status: int = Field(ge=1, le=2)
    age: int = Field(ge=0)
    customer_value: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()])[FEATURES]
    probability = float(model.predict_proba(row)[0, 1])
    return {"churn_probability": round(probability, 4), "threshold": round(THRESHOLD, 4),
            "send_offer": probability >= THRESHOLD}
