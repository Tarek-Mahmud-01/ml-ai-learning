"""Day 39 practice: the pieces of an anomaly detector, and the Anomaly service.

How to work:
  1. Write ONE function at a time (start with zscore_scores).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_04_unsupervised/chapter_20_anomaly_detection/day_39_anomaly_detection -k test_zscore_scores

Do not call IsolationForest, LocalOutlierFactor or anomaly_tools here. That is the practice.
NumPy is enough for the first six functions. create_app uses FastAPI and pandas.
"""

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


def zscore_scores(train, X):
    """The anomaly score of each row of X: the biggest |z| over the columns (lesson section 3).

    z = (x - mean) / std, where the mean and the std (np.std, dividing by n) of each column
    come from the TRAINING rows only. Return one number for each row of X.
    """
    raise NotImplementedError("TODO: write zscore_scores")


def c_factor(n):
    """The average path length c(n) of lesson section 4.

    c(n) = 2 * (ln(n - 1) + 0.5772156649) - 2 * (n - 1) / n   for n > 2
    c(2) = 1, and c(n) = 0 for n <= 1. Return a float.
    """
    raise NotImplementedError("TODO: write c_factor")


def isolation_score(mean_path, n):
    """The Isolation Forest score s = 2 ** (-mean_path / c(n)).

    mean_path is the average path length of a row (a number, or a NumPy array of numbers),
    n is the number of rows in each tree's sample. Use your c_factor. Near 1 = anomaly.
    """
    raise NotImplementedError("TODO: write isolation_score")


def precision_at_k(y_true, scores, k):
    """Among the k rows with the biggest scores, the share that are true anomalies (y_true is 1 for an anomaly).

    On a tie, keep the original order of the rows (np.argsort(-scores, kind="stable")). Return a float.
    """
    raise NotImplementedError("TODO: write precision_at_k")


def recall_at_k(y_true, scores, k):
    """Among all true anomalies, the share that are inside the k rows with the biggest scores. Return a float."""
    raise NotImplementedError("TODO: write recall_at_k")


def local_outlier_factor(X, k):
    """The LOF of each row of X (a 2-D array), with k neighbours (lesson section 5).

    D = the distances between all pairs of rows (a row is not its own neighbour).
    k_dist(p) = the distance from p to its k-th nearest neighbour.
    reach(p, o) = max(k_dist(o), D(p, o)).   lrd(p) = 1 / (mean of reach(p, o) over the k neighbours o of p).
    LOF(p) = (mean of lrd(o) over the k neighbours o of p) / lrd(p). Return one number for each row.
    Hint: np.argsort(D, axis=1)[:, :k] gives the neighbours. Put np.inf on the diagonal of D first.
    """
    raise NotImplementedError("TODO: write local_outlier_factor")


def create_app(model, columns, threshold, limits=None):
    """Return a FastAPI app with one endpoint: POST /score (lesson section 12).

    model has score_samples(X) (a 2-D array): a BIGGER value means MORE NORMAL, so the anomaly score is minus it.
    The request body is {"rows": [ {column: value, ...}, ... ]}.
    The answer is {"scores": [...], "rules": [...], "alert": [...]} with one entry for each row:
      scores  the anomaly score, rounded to 4 decimals
      rules   the list of column names whose value is ABOVE its limit in `limits` ({column: limit}); [] if none
      alert   True when the score is at or above `threshold`, OR a rule fired
    Answer with status 422 (raise HTTPException(422, ...)) when "rows" is empty or a row misses a column.
    Hint: define class ScoreRequest(BaseModel) with rows: list[dict]; build pd.DataFrame(request.rows)[columns].
    """
    raise NotImplementedError("TODO: write create_app")
