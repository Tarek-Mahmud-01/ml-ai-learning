# Day 21 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | Accuracy = 9,950 ÷ 10,000 = **0.995**. Recall = 0 ÷ 50 = **0**: the model finds no fraud at all. |
| 2 | n = 1,000 and k = 2. Class A: 1,000 ÷ (2 × 900) = **0.556**. Class B: 1,000 ÷ (2 × 100) = **5**. The total weight of each class is 500. |
| 3 | x_new = A + λ (B − A) = (2, 2) + 0.25 × (4, 2) = (2 + 1, 2 + 0.5) = **(3, 2.5)**. |
| 4 | The copies of one row can land in the training rows **and** in the test rows, so the model can score by memory. The test rows are also balanced, so precision and F1 describe a world that does not exist. Fix: split first, then over-sample the **training rows only** (inside every fold in CV), and score on untouched rows. |
| 5 | The validation rows are for **checking** the choice. If they also make the choice, they are no longer a fair judge, and the score is a little too good (dataset practice, lesson 5: 0.653 against 0.644). The out-of-fold scores come from the training rows, so the validation rows stay clean. |
| 6 | **A is better.** Compare for 100 real positives. A: recall 0.9 gives 10 misses and 90 hits. Precision 0.2 gives 90 × 4 = 360 false alarms. Cost = 10 × 100 + 360 = **1,360**. B: 50 misses, 50 hits, 50 × 0.3 ÷ 0.7 ≈ 21 false alarms. Cost = 50 × 100 + 21 = **5,021**. A has the lower cost, although its precision is poor, because a miss costs 100 times more. |
| 7 | Examples: "is this shop new for this card?", "number of different shops in the last hour", "is the device new?", "distance to the place of the last payment". Each one must be known **at the moment of the payment**. |
| 8 | **Target leakage.** The days in hospital are only known at the **end** of the stay, so the column contains the answer. At prediction time (at the start) it does not exist. Remove the column, or use only what is known at the start. |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. 98% is almost what a model that always says "no fraud" gets (0.9796 on the validation rows). The logistic regression had 98.56%, and it found only 33 of 92 fraud rows (recall 0.359). So the number says very little.
2. I would ask for **recall and precision** (or PR-AUC, whose random baseline is the fraud share, 0.02), and for the cost of a missed fraud and of a false alarm.
3. I can lower the cut (chosen on out-of-fold scores) or use class weights or SMOTE inside the folds. Recall goes from about 0.36 up to 0.5 or even 0.89. The price is more alarms: from 39 flagged payments (recall 0.36) to 74 (recall 0.51) or to about 560 (recall 0.89) among 4,500 payments, and each alarm needs a person or a phone call.
4. I split first. I put scaling, selection and re-sampling in a pipeline, and choose with cross-validation. I ask for every column when it is known, and I scan the columns for a suspiciously high single-column AUC. The test rows are used once, at the end.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
