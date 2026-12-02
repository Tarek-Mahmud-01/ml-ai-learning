# Day 22 — Answers

[← Day page](README.md)

**Open this only after you try.**

## Quick checks

| Check | Answer |
|---|---|
| 1 | At threshold 0.9, customers #9 and #10 are called positive, and both really leave: FP = 0. Customers #4, #6 and #7 leave but are not called: FN = 3. Cost = 20 × 0 + 200 × 3 = **600**. |
| 2 | 5 ÷ (5 + 1) = **0.833**. A false alarm is five times as costly as a miss, so we call a customer positive only when the probability is above 0.83. |
| 3 | We choose the threshold because it has the **lowest cost on those rows**. That is a minimum over many tries, so the cost is better than what we will see on new data. The test rows must stay untouched to give an honest number. |
| 4 | (0.9 − 0)² = **0.81**. A confident mistake is punished hard. |
| 5 | **No.** Among the rows where the model says 0.9, 100% leave, and among the rows where it says 0.8, 0% leave. The ranking is perfect (AUC = 1), but 0.9 and 0.8 do not mean 90% and 80%. |
| 6 | If the map is learned on the training rows, the model is too sure about rows it has seen. The map would learn this overconfidence as "normal". Out-of-fold predictions show how the model behaves on **new** rows. |
| 7 | 50 ÷ (50 + 100) = **0.333**. |
| 8 | At least 20 ÷ 220 = **0.091**, about **1 in 11**. Below that share the alarms cost more than they save. |
| 9 | The `complaints` field must be 0 or 1 (`Field(ge=0, le=1)` in `Customer`). Pydantic rejects 2 before the model runs, and FastAPI answers 422. |

## Final task (example answer)
1. I call every customer whose calibrated churn probability is at least 0.0909, which is 20 ÷ (20 + 200), the cost of a wasted offer divided by the sum of the two costs.
2. On the 473 test customers (69 churners) it finds 66 of the 69 and misses 3; it sends 106 offers, of which 40 are wasted. The cost is 1,400, against 13,800 if we did nothing.
3. One extra alarm in the grey zone (scores between 0.1 and 0.5) had a real churner in about 26% of the cases on the validation rows, so it has a positive expected gain of about 38 per offer. We only see this at these costs.
4. If an offer costs twice as much (40), the threshold becomes 40 ÷ 240 = 0.167, so we would send fewer offers.
5. I would draw a reliability diagram of the calibrated forest on the validation rows, and check its Brier score (0.0414, against 0.1365 for always saying the base rate). If the bins lie near the diagonal, "0.3" means about 30%, with a margin of several points because each bin has few customers.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
