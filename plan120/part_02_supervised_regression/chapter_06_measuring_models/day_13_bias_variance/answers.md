# Day 13 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | **Overfitting.** |
| 2 | The gap is 9.0 − 2.0 = **7.0**. Suspect **overfitting**. Also check that the validation rows are the same kind of data as the training rows. |
| 3 | **16** weights: w0 to w15. |
| 4 | With least squares, training error falls or stays equal when you add flexibility. So it would pick the most flexible model. |
| 5 | **Very unlikely.** The lines are high and flat: high bias. Improve the features or use a more flexible model. |
| 6 | bias = 12 − 10 = 2, so **bias² = 4**. Every model predicts the same value, so **variance = 0**. |
| 7 | **Bias²** (0.0296) is bigger than variance (0.0084). |
| 8 | The wins hide the bad cases. Its 90th percentile is 54.692: in some splits it fails very badly. Its median is also worse than degree 2. |
| 9 | Add **model_year** as a feature (weight is also worth trying). Then measure on validation rows. |
| 10 | **Overfitting** (high variance). |
| 11 | More rows alone are unlikely to fix a high training error. Show a learning curve. Then add useful features or use a more flexible model. |

## Final task (example answers)

**Model A: high bias.**
- Training RMSE (3.9, then 4.0) is far above the target 2.0. The gap is small (0.4, then 0.2).
- More rows: not useful. The lines are already close and almost flat.
- First step: add useful features, or use a more flexible model.

**Model B: high variance.**
- Training RMSE is below the target (0.4, then 0.9). The gap is large: 5.6 at 300 rows and 2.2 at 1,000 rows.
- More rows: likely to help. The gap is still large, and it shrinks as rows are added.
- First step: collect more rows if you can. If not, make the model simpler or add regularization (Day 14).

**Model C: good fit at 1,000 rows.**
- At 1,000 rows, training RMSE is 1.7 and validation is 1.9. It meets the target, and the gap is 0.2.
- At 300 rows the validation RMSE (2.1) was a little above the target. The gap (0.5) was not **above** 0.5.
- More rows: probably only a small gain.
- First step: stop adding complexity. Study the error groups. Then do the one final test check.

**Before you believe the curves, check:**
1. The **baseline** score on the same rows. Is 2.0 hard or easy?
2. There is **no leakage**: the validation rows did not help to train or to prepare the model.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
