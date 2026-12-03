"""Make the MADE-UP payments table of Day 21 (datasets/payments_sim.csv).

These are NOT real payments. Each row is drawn by a random number generator, with a fixed seed:
first the label (exactly 2% fraud), then each column from a different distribution for fraud and for
normal payments. The overlap between the two is large on purpose, so the problem is not easy.

Run from the project folder (it writes the same file every time):
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_21_imbalance_leakage/make_payments_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def make_payments(n=30000, fraud_share=0.02, seed=7):
    rng = np.random.default_rng(seed)
    n_fraud = int(round(n * fraud_share))
    fraud = np.r_[np.ones(n_fraud, int), np.zeros(n - n_fraud, int)]
    rng.shuffle(fraud)
    f = fraud == 1
    m = len(fraud)
    amount = np.where(f, rng.lognormal(4.7, 1.0, m), rng.lognormal(3.9, 1.0, m))
    day_hours = np.clip(rng.normal(14, 4.5, m), 0, 23.99)          # normal payments: mostly in the day
    night_hours = rng.uniform(0, 5.99, m)                           # some fraud: at night
    hour = np.where(f & (rng.random(m) < 0.38), night_hours, day_hours).astype(int) % 24
    distance = np.where(f, rng.exponential(36, m), rng.exponential(12, m))
    count = np.where(f, rng.poisson(2.2, m), rng.poisson(1.0, m))
    foreign = np.where(f, rng.random(m) < 0.25, rng.random(m) < 0.05).astype(int)
    online = np.where(f, rng.random(m) < 0.64, rng.random(m) < 0.40).astype(int)
    card_age = np.where(f, rng.gamma(2.0, 200, m), rng.gamma(3.0, 350, m))
    return pd.DataFrame({
        "amount": amount.round(2), "hour": hour, "distance_km": distance.round(1),
        "payments_last_hour": count, "foreign": foreign, "online": online,
        "card_age_days": card_age.round(0).astype(int), "fraud": fraud,
    })


if __name__ == "__main__":
    table = make_payments()
    table.to_csv(HERE / "datasets" / "payments_sim.csv", index=False)
    print(len(table), "rows,", int(table["fraud"].sum()), "fraud, saved in", HERE / "datasets")
