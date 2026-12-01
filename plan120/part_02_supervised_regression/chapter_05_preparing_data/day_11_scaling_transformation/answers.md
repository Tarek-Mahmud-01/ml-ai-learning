# Day 11 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | The **grams** feature, because its differences are far bigger numbers. |
| 2 | (10 − 6) / 4 = **1.0**. |
| 3 | **0**, because ln(1) = 0. |
| 4 | 3 gets position **0.50**. 100 gets position **1.0** in both cases, because only the order matters. |
| 5 | **0, 25, 50, 75, 100**. |
| 6 | The model learned from the training mean and std. With its own mean, the test rows are changed in a different way. It also uses information from the test set. |
| 7 | A tree asks "is x > t?". Standardization keeps the order of the values, so the same groups can be made. Only the threshold number changes. |
| 8 | The **tree** (0.6252) and **linear regression** (0.7133). Plain linear regression gives the same predictions, apart from rounding. A tree's predictions can change in tiny details. |
| 9 | KNN predicts the **average** of 10 neighbours. For a very expensive area, many neighbours are cheaper, so the average is lower. The capped top value makes this harder to judge. (When you group by the true value, other imperfect models show this pattern too.) |
| 10 | **`Normalizer`**. |
| 11 | **`ColumnTransformer`**. |

## Final task (example answers)
1. **KNN:** scale all numeric features (standard or robust). If price has a long right tail, try a log first. Compare on validation data.
2. **Tree:** no scaling is needed. I still check that the data is clean.
3. **Lasso:** standardise, because the penalty compares weight sizes (Day 14).
4. **Linear regression:** try `log1p` of the visits. The predictions of plain linear regression do not change with linear scaling, but a log changes the shape of the relationship. Check the residual plot (Day 8) and validation error.

**For the manager:** On raw data, one feature, population, made almost the whole distance, so KNN compared areas by size only. Scaling let location and income count too, and a log of the skewed columns gave a further, smaller gain. This does not prove that scaling always helps: a tree on the same data hardly changed.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
