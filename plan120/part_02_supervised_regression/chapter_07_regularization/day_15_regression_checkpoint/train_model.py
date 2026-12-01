"""Train the final Price predictor and save it.

Run from this day folder:
    ..\\..\\..\\..\\venv\\Scripts\\python.exe train_model.py

It fits on the training + validation rows (the test rows are not used) and writes
price_model.joblib next to this file. You can give another output path as the
first argument.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import ElasticNet

from price_tools import FEATURES, load_diamonds, price_model, split_rows

HERE = Path(__file__).parent


def main(output):
    table = load_diamonds(HERE / "datasets" / "diamonds_sample.csv")
    train, val, _ = split_rows(len(table))
    rows = np.concatenate([train, val])
    model = price_model(ElasticNet(alpha=0.001, l1_ratio=0.8, max_iter=20000), degree=2)
    model.fit(table[FEATURES].iloc[rows], table.price.iloc[rows])
    joblib.dump({"model": model, "columns": FEATURES, "sklearn": sklearn.__version__}, output)
    print(f"saved {output} (fitted on {len(rows)} rows, scikit-learn {sklearn.__version__})")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "price_model.joblib")
