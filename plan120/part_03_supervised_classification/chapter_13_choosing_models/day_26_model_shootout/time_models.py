"""Measure training time and prediction time of the four models.

Run from this day folder:
    ..\\..\\..\\..\\venv\\Scripts\\python.exe time_models.py

Times change from run to run and from computer to computer, so the lesson shows
one run as an example. Compare the ORDER and the rough size, not the digits.
"""

import time

import numpy as np

from shootout_tools import CHOSEN_PREP, MODELS, new_model, train_and_validation, with_prep

REPEATS = 7


def median_ms(action):
    """Run action() several times and return the middle time in milliseconds."""
    seconds = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        action()
        seconds.append(time.perf_counter() - start)
    return 1000 * float(np.median(seconds))


def main():
    print(f"milliseconds, median of {REPEATS} runs: fit / predict 1000 rows (default settings)")
    print(f"{'dataset':14s}" + "".join(f"{m:>15s}" for m in MODELS))
    for data, prep in CHOSEN_PREP.items():
        X, y, X_val, _ = train_and_validation(data)
        many = np.resize(X_val, (1000, X.shape[1]))       # repeat validation rows up to 1000
        cells = []
        for model in MODELS:
            pipe = with_prep(prep, new_model(model))
            fit = median_ms(lambda: pipe.fit(X, y))
            predict = median_ms(lambda: pipe.predict(many))
            cells.append(f"{fit:.1f} / {predict:.1f}")
        print(f"{data:14s}" + "".join(f"{c:>15s}" for c in cells))


if __name__ == "__main__":
    main()
