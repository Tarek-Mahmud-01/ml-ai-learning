"""The churn model of the Day 22 mini-project.

One random forest, calibrated with isotonic regression, and one threshold
that comes from the costs. Everything is learned from the TRAINING rows.

Costs are made up for practice (lesson section 1):
    a retention offer to a customer who would have stayed costs 20
    a customer who leaves without an offer costs 200
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

DATA = Path(__file__).resolve().parent.parent / "datasets" / "churn.csv"
COST_OFFER = 20          # cost of a false alarm (FP)
COST_LOST = 200          # cost of a missed churner (FN)
THRESHOLD = COST_OFFER / (COST_OFFER + COST_LOST)      # 0.0909, valid for calibrated probabilities
FEATURES = ["call_failures", "complaints", "subscription_length", "charge_amount", "seconds_of_use",
            "frequency_of_use", "frequency_of_sms", "distinct_called_numbers", "age_group",
            "tariff_plan", "status", "age", "customer_value"]


def load_split():
    """The Day 1 split (seed 42): 70% train, 15% validation, the rest test."""
    data = pd.read_csv(DATA)
    order = np.random.default_rng(42).permutation(len(data))
    a = int(0.70 * len(data))
    b = a + int(0.15 * len(data))
    return data.iloc[order[:a]], data.iloc[order[a:b]], data.iloc[order[b:]]


def train():
    """Fit the calibrated forest on the training rows and return it."""
    train_rows, _, _ = load_split()
    forest = RandomForestClassifier(300, random_state=0)
    model = CalibratedClassifierCV(forest, method="isotonic", cv=5)
    return model.fit(train_rows[FEATURES], train_rows["churn"])
