"""Day 1 report: print the baseline scores using the functions in practice.py.

Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_01_start_here/chapter_01_ml_workflow/report.py
"""

import numpy as np
from sklearn.datasets import load_diabetes

import practice as p

y = load_diabetes(as_frame=True, scaled=False).frame["target"].to_numpy()

# The test rows are not used here. Keep them for the one final check.
train_i, val_i, test_i = p.split_indices(len(y), seed=42)

guess = p.mean_baseline(y[train_i])        # learned from training data only

print("DAY 1 REPORT: mean baseline (diabetes data, seed 42)")
print("-" * 52)
print(f"Rows: train {len(train_i)}, validation {len(val_i)}, test {len(test_i)}")
print(f"Guess for every patient (training mean): {guess:.2f}")
print()
print(f"{'Data':<12}{'MAE':>10}{'MSE':>12}{'RMSE':>10}")
for name, rows in (("Training", train_i), ("Validation", val_i)):
    pred = np.full(len(rows), guess)
    print(
        f"{name:<12}{p.mae(y[rows], pred):>10.2f}"
        f"{p.mse(y[rows], pred):>12.2f}{p.rmse(y[rows], pred):>10.2f}"
    )

print()
print("10 biggest errors on validation data")
print(f"{'Row':>5}{'True':>8}{'Guess':>9}{'Error':>9}")
pred = np.full(len(val_i), guess)
for position in p.biggest_errors(y[val_i], pred, k=10):
    row = val_i[position]
    print(f"{row:>5}{y[row]:>8.0f}{guess:>9.2f}{y[row] - guess:>9.2f}")
