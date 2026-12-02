# Day 19 — Answers

[← Day page](README.md)

**Open this only after you try.**

## Quick checks

| Check | Answer |
|---|---|
| 1 | 784 × 10 = 7,840 weights and 10 intercepts: **7,850** numbers. |
| 2 | **0.25** for each of the four. All scores are equal. |
| 3 | **0**, for the largest score itself. All others are negative. |
| 4 | **Sigmoids**, one for each topic. Several topics can be true at once. |
| 5 | **0**, because ln 1 = 0. |
| 6 | **All zeros.** Then p equals y. (With finite scores, softmax comes very close to 1 but never reaches it exactly.) |
| 7 | With W = 0 and b = 0, all scores are 0, so each class gets 1/3. The loss is −ln(1/3) = **ln 3**. |
| 8 | 5 × 4 ÷ 2 = **10**. |
| 9 | `C` acts on the **size of the weights**, and that size depends on the scale of the features. After scaling, the same C is a different penalty. |
| 10 | 8 ÷ (8 + 2 + 0) = **0.80**. |
| 11 | The model has learned those rows, so its errors on them are too few. Our final model makes **0** errors on its own training pictures, so there would be nothing to study. Out-of-fold predictions come from models that did not see the row. |

## Final task (example answer)
1. The final model reads 97.4% of the 269 validation digits correctly; always guessing the most common digit gets 7.8%.
2. In the matrix, each row is the true digit and each column is the model's answer, so row 8, column 1 counts true 8s that were read as 1.
3. In out-of-fold predictions on the training pictures, the most confused pair is 1 and 8 (7 errors), mostly a true 8 read as 1 (5 errors).
4. The wrong 8s have little ink (tiny or filled-in holes), and one of the two wrong 1s is an unusually thick bar. The model only adds pixel × weight, so it cannot check for two holes.
5. I would try a model with curved boundaries, which can use pixels together (for example an SVM with an RBF kernel, Day 25), and compare it with the same 5 folds on the training rows, not on the test rows.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
