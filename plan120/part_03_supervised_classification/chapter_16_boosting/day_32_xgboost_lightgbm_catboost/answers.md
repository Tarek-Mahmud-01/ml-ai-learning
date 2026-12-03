# Day 32 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | Any two of: the **second derivative** (a Newton step for each leaf), a **penalty** on the leaves (`γ`, `λ`), **histograms** for a fast split search, built-in **missing values** and **categories**, **early stopping**, column sampling. |
| 2 | `w* = −G ÷ (H + λ) = −(−6) ÷ (4 + 2) = 6 ÷ 6 =` **1.0**. |
| 3 | The early-stopping rows **help to choose** the number of trees, so the score on them is a little hopeful. If they were the validation rows, you would have no clean look left. We take them from the training rows, and keep the validation rows for the check. |
| 4 | 5 million rows without text: **LightGBM** first (very fast on big tables), or XGBoost with `hist`. 20,000 rows with many text columns: **CatBoost** first (the data is small, so its slow training does not hurt, and its categories are safe). |
| 5 | A tree with 31 leaves can be up to **30 questions deep** (a chain). In our run the depth was 8 to 20. It is a risk on small data: deep, lopsided trees fit noise. Set `max_depth` or a larger `min_child_samples`. |
| 6 | The **plain target mean** of each value, which includes the row's own target: a value that appears twice almost shows its own answer. Native categories in XGBoost can also overfit (section 6), because a group of 2 rows decides a question. |
| 7 | Suspect that the column is only an **identifier**. A column with many values is used in many questions, each for a small gain. Look at the gain or the permutation importance, and try dropping it. |
| 8 | Any three of: lower `learning_rate` (with early stopping), smaller `max_depth` or `num_leaves`, bigger `reg_lambda`, bigger `min_child_weight` or `min_child_samples`, smaller `subsample` or `colsample_bytree`. |
| 9 | **No.** The error rate is lower because these rows are mostly "at most 50K" (11.5% over 50K against 24.8%), so they are easier. A different class balance is not a better model. |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. I would check the label (how many customers did not repay, and how it was defined), duplicates, columns that are known only after the loan (leakage), the number of values and the missing values in the 12 text columns, and whether the rows have dates (then I split by time).
2. First **LightGBM**: it is the fastest on 2 million rows (on our table CatBoost was about 160 times slower with text columns, in one run) and its categories have safe defaults. Second **CatBoost** on a part of the rows, because it is strong with 5,000-value columns and predicts fastest, which helps the 5 ms limit.
3. I would take a part of the training rows to watch the early stopping (by date if the data has dates), use a small learning rate such as 0.05 to 0.1 and a large limit on the trees, and look at the validation rows once at the end.
4. I would measure the time to predict one customer, the size of the model, the log loss and the calibration (the bank will use the probability), the results by group, and how the score changes over time.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
