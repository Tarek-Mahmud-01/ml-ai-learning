# Day 14 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | **Lasso** and **ElasticNet**, because they can set a weight to exactly 0. |
| 2 | 4 originals + 4 squares + 6 pairs = **14**. |
| 3 | `total` is the money paid, known only **after** the trip. It also depends on the trip itself. Using it is **leakage**. |
| 4 | L1 = 1 + 2 + 2 = **5**. L2 = √(1 + 4 + 4) = **3**. |
| 5 | 2 − 3 is below 0, so the Lasso weight is **0**. |
| 6 | They go **close to 0**. The model then predicts close to the training mean. |
| 7 | `w_j` becomes **exactly 0**. |
| 8 | **No.** The weight rescales and the predictions stay the same (apart from tiny computer rounding). |
| 9 | The **underfitting** side (too much penalty): the training error is high, and there is no large positive gap. |
| 10 | Then the test rows have helped to choose the model. The test score is no longer an honest estimate; it is usually too good. |
| 11 | **Widen the grid** to smaller values and look at the CV scores again. If CV keeps asking for less penalty, little penalty is needed. |
| 12 | The inputs explain only part of the target. When unsure, the model predicts closer to the middle. Reaching high values needs **more informative inputs**. |

## Final task (example answer)
1. The 65-column model with ElasticNet is much better than the 65-column model **without** a penalty (validation RMSE 49.02 against 69.04).
2. It is **not** better than the plain 10-column linear model on validation (49.02 against 48.53). Its CV score is a little better (55.85 against 56.23).
3. Small. Both differences against the linear model are below 0.5 RMSE, while the score changes by about 6 from fold to fold. Differences this small are too small to matter here.
4. I would keep the **plain linear model**: it is simpler, easier to explain, and no worse in a way that matters here.

**Coefficient path:** With Ridge, the total size of the weights shrinks as λ grows, and none of them is exactly 0. With Lasso, more and more weights become exactly 0, until all are 0.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
