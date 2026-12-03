"""Train the detector of the Anomaly service and save it (lesson section 12).

Run from this day folder:
    ..\\..\\..\\..\\venv\\Scripts\\python.exe train_model.py

It fits an Isolation Forest on the training rows below the rule limit, sets the alert threshold at
the 0.3% alert budget, and writes anomaly_model.joblib next to this file. The test rows are not used.
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from anomaly_tools import COLUMNS, RULE_LIMIT, http_split

CONTAMINATION = 0.003

if __name__ == "__main__":
    X, Xv, yv, kind_v = http_split()
    clean = X[X[:, 1] <= RULE_LIMIT]
    model = IsolationForest(n_estimators=300, random_state=0).fit(clean)
    threshold = float(np.quantile(-model.score_samples(clean), 1 - CONTAMINATION))
    path = Path(__file__).with_name("anomaly_model.joblib")
    joblib.dump({"model": model, "columns": COLUMNS, "threshold": threshold, "limits": {"src_bytes": RULE_LIMIT}}, path)
    print("saved", path.name, "| training rows:", len(clean), "| threshold:", round(threshold, 4))
