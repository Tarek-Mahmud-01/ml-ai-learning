"""Day 20 practice: classification metrics from scratch.

How to work:
  1. Write ONE function at a time (start with confusion_counts).
  2. Replace its `raise` line with your code. Keep 4 spaces at the start.
  3. Save with Ctrl+S.
  4. Test only that function, from the project folder (h:\\ml&ai_learning):
     venv\\Scripts\\python.exe -m pytest plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_20_classification_metrics -k test_confusion

Use only NumPy. Do not call sklearn.metrics here. That is the practice.
In all functions, y_true holds 0 and 1, and class 1 is the POSITIVE class.
"""

import numpy as np


def confusion_counts(y_true, y_pred):
    """Return the four counts (tp, fp, fn, tn) as plain Python integers.

    tp: truth 1, predicted 1.   fp: truth 0, predicted 1.
    fn: truth 1, predicted 0.   tn: truth 0, predicted 0.
    Hint: np.sum((y_true == 1) & (y_pred == 1)) counts the first one.
    """
    raise NotImplementedError("TODO: write confusion_counts")


def precision_recall_f1(tp, fp, fn):
    """Return (precision, recall, f1).

    precision = tp / (tp + fp)     recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    If a denominator is 0, use 0.0 for that number.
    """
    raise NotImplementedError("TODO: write precision_recall_f1")


def roc_points(y_true, scores):
    """Return (fpr, tpr): two arrays, one point for each DISTINCT score.

    Move the threshold from above the highest score down to the lowest score.
    At each distinct score value, count the rows with score >= threshold.
    The first point is (0, 0), then one point for each distinct score from the
    highest to the lowest, so the last point is (1, 1).
    tpr = tp / (all positives)     fpr = fp / (all negatives)
    Hint: sort the scores from high to low, use np.cumsum on y_true and on
    1 - y_true, and keep only the last row of each group of equal scores
    (np.diff on the sorted scores finds where the score changes).
    """
    raise NotImplementedError("TODO: write roc_points")


def auc_from_pairs(y_true, scores):
    """ROC-AUC as the share of (positive, negative) pairs ranked correctly.

    A pair counts 1 if the positive row has the higher score, 0.5 if the two
    scores are equal, and 0 otherwise. Return the mean over ALL such pairs.
    Hint: positive = scores[y_true == 1], negative = scores[y_true == 0], then
    compare positive[:, None] with negative[None, :].
    """
    raise NotImplementedError("TODO: write auc_from_pairs")


def average_precision(y_true, scores):
    """Average precision (the usual PR-AUC): the sum of (R_n - R_(n-1)) * P_n.

    Use one threshold for each DISTINCT score, from high to low.
    P_n and R_n are the precision and recall at that threshold, and R_0 = 0.
    Hint: it is the same cumulative-sum idea as roc_points. Precision is
    tp / (tp + fp) at the last row of each group of equal scores.
    """
    raise NotImplementedError("TODO: write average_precision")


def averaged_f1(cm):
    """Return (macro, micro, weighted) F1 from a confusion matrix.

    cm is a square array, rows = truth, columns = prediction.
    macro    = the plain mean of the F1 of each class
    micro    = F1 from the summed tp, fp, fn of all classes
    weighted = the mean of the F1 of each class, weighted by the number of true rows
    A class with F1 = 0/0 gets 0.0. Return three plain floats.
    Hint: tp = the diagonal, fp = column sums - tp, fn = row sums - tp.
    """
    raise NotImplementedError("TODO: write averaged_f1")
