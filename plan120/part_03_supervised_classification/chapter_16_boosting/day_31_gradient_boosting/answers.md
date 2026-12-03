# Day 31 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | The **residuals**: the truth minus the answer of the model so far (the start plus the 5 trees, each times the learning rate). |
| 2 | The model has **already moved**: round 1 added the mean residual of each side. If the tree learned −4, −2, ... again, the same correction would be added twice. The new residuals show only what is **still wrong**. |
| 3 | `y − p` = 1 − 0.5 = **+0.5**. The model must push the log-odds of this spam e-mail up. |
| 4 | The negative gradient: `residual = y - F`. The small step: `F = F + self.learning_rate * tree.predict(X)`. |
| 5 | **Worse** (it underfits). The total movement is about `ν × trees`: 0.1 × 30 = 3 before, 0.01 × 30 = 0.3 now. With `ν = 0.01` you need about 300 trees to get the same movement. |
| 6 | The test rows must not help to choose anything: they stay locked for a final check. Early stopping takes its rows from the **training** rows (`validation_fraction`). |
| 7 | **Overfitting**: the training error is very low, but the error on rows the model has not seen (the CV error) is high. |
| 8 | Accuracy counts only the side of 0.5: a confident wrong answer costs the same as a nearly right one. The log loss punishes a confident wrong answer a lot, so it **rises** when the model becomes over-confident, even when the accuracy still rises. |
| 9 | Any of these makes it stronger: fewer trees (stopping early), a smaller learning rate, a noisier target, a larger minimum leaf size. The model then trusts the average more than any single row. |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. The training error keeps falling as the trees grow (with rate 1 and 100 trees it was almost 0), but the validation error falls and then **rises**, so "more trees can only help" is false.
2. I would use a small learning rate such as 0.1 or 0.05, and choose the number of trees with cross-validation or early stopping (on diabetes: about 30 trees at 0.1).
3. Before I call it the best, I would compare it with a baseline (always the mean) and with a simple model such as linear regression: on diabetes the linear model was as good.
4. After the scores, I would read the biggest mistakes, check that the errors are not all on one side (the model pulls answers toward the mean), and look at whether the validation rows agree with the CV score.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
