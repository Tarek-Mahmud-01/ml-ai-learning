# Day 4 — Answers

**Open this only after you try.**

## Quick checks

| Check | Answer |
|---|---|
| 1 | x is the **size**, y is the **price**. The price is a number, so it is **regression**. |
| 2 | For one more study hour, the **predicted** mark is **4 points higher**. At 3 hours: 50 + 4 × 3 = **62**. |
| 3 | 40 − 46 = **−6**. The prediction was **too high**. |
| 4 | `Σ\|e\|` is **6** for both. SSE is 9 + 9 = **18** for A and 36 + 0 = **36** for B. SSE punishes the one big miss more. |
| 5 | x̄ = 2, ȳ = 5. Products: (−1)(−3) = 3, 0 × (−1) = 0, (1)(4) = 4, total 7. Squares of (x − x̄): 1, 0, 1, total 2. **w = 3.5**, **b = 5 − 3.5 × 2 = −2**. |
| 6 | sklearn wants `X` as a table of **rows × features**. `reshape(-1, 1)` makes 10 rows and 1 column. |
| 7 | "With an intercept, any least-squares line has `Σe = 0` on its training rows, even a flat line. Let's compare the validation RMSE with the baseline, and look at the residual plot." |
| 8 | The line was fitted to the **training** rows only. `Σe = 0` is a property of the rows used to fit it. |
| 9 | The straight line is the **wrong shape**: the relationship bends. A curve term could help. |
| 10 | We chose the rule (largest training \|r\|) **before** seeing validation. The 0.17 difference is far smaller than the changes between random splits, and bmi was better on MAE. |
| 11 | 50 mm is **far outside** the training range. This is extrapolation: nothing shows that the straight line continues there. |

## Final task (example answer)
1. Patients whose BMI is one unit higher have, on average, a predicted score about 9.8 points higher.
2. This compares **different patients**. It does not show what happens when **one** patient loses weight.
3. Other things may differ between these patients, such as diet, exercise, age or blood values.
4. To test the claim, we would need a well-designed study, for example a randomised trial of a weight-loss programme, run by medical experts.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
