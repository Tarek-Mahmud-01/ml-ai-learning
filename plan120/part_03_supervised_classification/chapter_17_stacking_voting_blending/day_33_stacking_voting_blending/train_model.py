"""Train the model that the benchmark chose and save it for app.py.

Run from this day folder:
    ..\\..\\..\\..\\venv\\Scripts\\python.exe train_model.py

It fits on the training + validation rows (the test rows are not used) and writes
spam_model.joblib next to this file. You can give another output path as the first argument.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from ens_tools import HERE, benchmark_models, split_rows

NAME = "extra trees"                                  # chosen in lesson section 7


def main(output):
    table = pd.read_csv(HERE / "datasets" / "spambase.csv").drop_duplicates().reset_index(drop=True)
    X, y = table.drop(columns="spam"), table["spam"].to_numpy()
    train, val, _ = split_rows(len(y))
    rows = np.concatenate([train, val])
    model = {name: m for name, _, m in benchmark_models()}[NAME].fit(X.to_numpy(float)[rows], y[rows])
    joblib.dump({"model": model, "columns": list(X.columns), "name": NAME, "cv_accuracy": 0.9477,
                 "sklearn": sklearn.__version__}, output)
    print(f"saved {output} (fitted on {len(rows)} rows, scikit-learn {sklearn.__version__})")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("spam_model.joblib"))
