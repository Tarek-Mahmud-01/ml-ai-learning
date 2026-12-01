# Day 7 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | **11:** 10 weights and 1 intercept. |
| 2 | 1×4 + 2×0 + 3×2 = **10**. Xᵀ has shape **10 × 309**. |
| 3 | Yes. The inner sizes are 11 and 11. The result is **309 × 1**. |
| 4 | The gradient is **all zeros**: there is no direction to move. |
| 5 | 1×4 − 2×2 = **0**. The matrix is **singular**: it has no inverse. (Row 2 is 2 × row 1.) |
| 6 | About **8 times** (2³). |
| 7 | 24 ÷ 4 = **6** per BMI point. |
| 8 | With the other features the same, a flat that is one year older is predicted to cost **500 less** (in the price unit). It is not proof that age causes the change. |
| 9 | **No.** `x2` is built exactly from `x1`, so the columns are collinear. |
| 10 | Test rows are kept for **one final check** (Day 15). If we look at them while we study, that check is no longer honest. |
| 11 | error = actual − predicted = 77 − 180 = **−103**. It is **negative**: the prediction was too high. |
| 12 | **No.** In least squares, training error does not go up when you add a column, even a useless one. Check validation data. |

## On paper: 2 × 3 times 3 × 2
Make your own two matrices, multiply them on paper, then check with `@`.

## Final task (example answer)
1. With the other 9 features the same, one more BMI point goes with a prediction about 5.45 higher.
2. The two features have different units and spreads. One unit of `s5` is a much bigger step than one unit of BMI.
3. I could compare "weight × training standard deviation" (the effect of a typical step), check how the validation score changes without each feature, and check how stable each weight is.
4. Neither weight shows a cause: it does not say what happens if we change a patient's `s5` or BMI.

Note for part 3: "weight × standard deviation" is also not a perfect measure of importance, especially when features are collinear.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
