# Day 12 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | The model predicted **too high**: the prediction is bigger than the true value. |
| 3 | MAE = **3** and RMSE = **3**, because all errors have the same size. |
| 4 | 1 − 200 / 800 = **0.75**. |
| 5 | For example, **predicting the mean** of those rows (R² = 0). It would have a smaller squared error. But in real life you do not know this mean before. So also test an honest baseline: the **training** mean. |
| 6 | **No.** The factor (n − 1) / (n − p − 1) is above 1 when p ≥ 1, so adjusted R² is below R² (when R² is below 1). |
| 7 | True 10, predicted 30: **200 %**. True 30, predicted 10: **66.7 %**. The same two numbers give very different percentages. |
| 8 | RSE divides by the **degrees of freedom** to estimate the noise after fitting p weights and an intercept. MSE is the plain average squared error. |
| 9 | **V3** (32.21). |
| 10 | The **median absolute error**. (Also check whether the values are real errors.) |
| 11 | The **0.5** quantile: the **median**. |
| 12 | The true values are very small, so even a small miss is a large **percent** of them. |
| 13 | **No, not always.** The function treats the first argument as the true values, and SST comes from them. So swapping can change the result. |

## Final task (example answers)

| Case | Main metric | Helper | Baseline | Reason |
|---|---|---|---|---|
| 1. Water use | **MAPE** (or WAPE) | MAE in litres | the same day last week, or the training mean | All values are large, so percentages are stable, and the director can read them. |
| 2. Shop products | **WAPE** (and MAE per product) | bias: total forecast minus total sales | last week's sales or a recent average | MAPE breaks on weeks with 0 sales. WAPE divides by total sales. It gives large sellers more weight, so also look at slow products. |
| 3. Delivery times | **asymmetric cost** (pinball loss at a high quantile) | share of parcels that arrive later than promised, MAE | the current promise rule | Lateness costs more. If y is the real delivery time, a prediction that is **too low** means "late", so that side gets the higher cost. |

Other choices can be right, if you explain the cost and name a baseline.

**For the manager:** R² = 0.58 does not mean 58 % of predictions are correct. It means the model's squared error is 58 % smaller than that of always predicting the average of those patients. In our validation set, only 30 of 66 predictions were within 20 % of the true value.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
