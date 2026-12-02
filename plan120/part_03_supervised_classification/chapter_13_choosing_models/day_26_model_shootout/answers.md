# Day 26 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | Not much. The two models did not get the same effort, so the contest was not fair. Maybe KNN would also win after two days of tuning. Give both the same kind of search, then compare. |
| 2 | After the split, a row and its twin can be on **different sides** (one in the training part, one in the part that is scored). The leak has already happened, and removing copies inside each part does not remove it. Before the split, only one copy exists. |
| 3 | (0.80 + 0.90 + 1.00) ÷ 3 = **0.90**. |
| 4 | F1 = 2·TP ÷ (2·TP + FP + FN) = 6 ÷ (6 + 1 + 1) = **0.75**. |
| 5 | **Logistic regression**: 0.921 raw and 0.920 scaled. Naive Bayes changes by 0.008, KNN by 0.115 and SVM by 0.220. |
| 6 | Not necessarily. All columns already share one unit, so scaling is not needed to make them comparable. Test raw and scaled with CV, as the lesson did on `digits`, where scaling made KNN and SVM worse. |
| 7 | You keep the **best** of many scores, and each score has some luck in it. The best one is often a lucky one. The same score on new rows is usually a bit lower. |
| 8 | The line is 0.900 − 0.010 = **0.890**. The score 0.885 is below it, so **no**. |
| 9 | **KNN**. It stores every training row, so its stored size doubles. (SVM keeps only its support vectors, which need not double. Logistic regression and Naive Bayes keep a fixed number of values.) |
| 10 | The word is a sign of **whose mail** it was (the dataset's own notes say so), not a sign of spam. Another customer's real e-mails will not contain "george", so the model has learned something that is false for them. |
| 11 | **Logistic regression**: a prediction is a short sum, so it is very fast; the model is small; the weights are readable. KNN would store and search a million rows. An RBF SVM is slow to train on a million rows. Then test it fairly against a second model. |
| 12 | A table built from many rows can hide a gap: a missing value in one row turns into an empty cell and the table looks complete. We must check **each row**. |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. I test **logistic regression** first: it predicts in far less than 5 ms, it is small, and its weights give an explanation for each decision.
2. I expect **KNN** to be a poor fit: it must compare every new row with 50,000 stored rows, which is slow, and "these neighbours" is a weak explanation. An RBF SVM is also slow to train at this size and hard to explain.
3. Same stratified folds, a metric chosen before I start, the preparation inside each fold, a similar tuning effort, and the test rows locked.
4. If a more complex model is clearly better on the validation rows (more than about one standard error), and the speed limit can be met, I would reconsider. I would also change my mind if the cost of a mistake pointed to a different metric.

## Checkpoint tasks
- **Your API:** `create_app` passes `test_create_app_predicts` and `test_create_app_refuses`.
- **20 questions:** answer them in your own words in a new file, `plan120/interview_classification_16_26.md`. Use [interview_notes.md](interview_notes.md) to compare.
- **One-page guide:** write it in [results_log.md](results_log.md).

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
