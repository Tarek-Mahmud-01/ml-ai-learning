# Day 9 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | **No.** It may be a real large house. Check it first. |
| 2 | `keep_default_na=False` (together with `na_values=[""]`, so that empty cells are still missing). |
| 3 | **MNAR:** even among similar people, the chance of missing depends on the missing value itself. |
| 4 | The training mean: (1 + 2 + 9) / 3 = **4**. |
| 5 | It uses **distances**. A column with large numbers would decide almost the whole distance. |
| 6 | **No.** By default the indicator is added only for columns that had missing values during `fit`. |
| 7 | **No.** The largest possible value is (10 − 1)/√10 = **2.85**. |
| 8 | **No.** The model did not change. You removed hard cases from the test of the model. |
| 9 | Training rows can be dropped, but a **new** row (here, a validation row) with a missing value still needs a prediction. |
| 10 | **MNAR.** Being missing itself tells the model that the house is probably large. |
| 11 | The fill values are then calculated with **validation and test rows** too, so information leaks into training. |
| 12 | **No.** The group may simply be easier to predict. |
| 13 | They are scored on **different rows**: 172 easier rows against all 219. |

## Final task (example answer)
1. Deleting hard validation rows changes the exam. The score looks better although the model may not be better, and the limits were also learned from data the model should not see.
2. At prediction time you cannot delete the row: the new house still needs a price, so the pipeline needs a fill rule.
3. Under MAR or MNAR the remaining rows can be a biased picture, so the model learns from the wrong mix of cases.
4. Split first. Learn fill values and outlier limits on training rows only, apply them to all rows, and score every validation row.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
