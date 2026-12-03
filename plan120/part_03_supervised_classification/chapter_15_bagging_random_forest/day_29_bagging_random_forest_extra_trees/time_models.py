"""Measure the fit time of a random forest and of Extra Trees (lesson section 9).

The numbers change on every run and on every computer, so the lesson does not print them.
Run from the project folder:
    venv\\Scripts\\python.exe plan120/part_03_supervised_classification/chapter_15_bagging_random_forest/day_29_bagging_random_forest_extra_trees/time_models.py
"""

import sys
import time
from pathlib import Path

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

sys.path.insert(0, str(Path(__file__).parent))
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
print("300 trees, one process, best of 3 runs (seconds)")
print("model          m      fit    predict")
for name, make in [("random forest", RandomForestClassifier), ("extra trees", ExtraTreesClassifier)]:
    for m in ["sqrt", 57]:
        fits, predicts = [], []
        for _ in range(3):
            model = make(300, max_features=m, random_state=0, n_jobs=1)
            start = time.perf_counter()
            model.fit(X, y)
            fits.append(time.perf_counter() - start)
            start = time.perf_counter()
            model.predict(X_val)
            predicts.append(time.perf_counter() - start)
        print(f"{name:14s} {str(m):5s} {min(fits):6.2f} {min(predicts):9.3f}")
