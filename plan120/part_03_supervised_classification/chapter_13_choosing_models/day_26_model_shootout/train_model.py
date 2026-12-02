"""Train the chosen spam model and save it.

Run from this day folder:
    ..\\..\\..\\..\\venv\\Scripts\\python.exe train_model.py

It fits on the training + validation rows (the test rows are not used) and writes
spam_model.joblib next to this file. You can give another output path as the
first argument.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn

from shootout_tools import load_dataset, new_model, split_rows, with_prep

HERE = Path(__file__).parent


def main(output):
    X, y = load_dataset("spambase")
    train, val, _ = split_rows(len(y))
    rows = np.concatenate([train, val])
    model = with_prep("log+scaled", new_model("logistic"))     # chosen in lesson section 8
    model.fit(X.to_numpy(float)[rows], y[rows])
    joblib.dump({"model": model, "columns": list(X.columns), "sklearn": sklearn.__version__}, output)
    print(f"saved {output} (fitted on {len(rows)} rows, scikit-learn {sklearn.__version__})")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "spam_model.joblib")
