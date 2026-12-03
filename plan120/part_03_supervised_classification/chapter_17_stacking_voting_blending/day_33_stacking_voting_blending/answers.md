# Day 33 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | **More**: 0.6826. With independent errors, the majority of five voters who are each right 60% of the time is right 68.3% of the time. With voters who make the same mistakes it would stay at 60%. |
| 2 | Hard vote: two models say spam (0.55 and 0.55 are above 0.5), so **spam**. Soft vote: (0.55 + 0.55 + 0.10) ÷ 3 = 0.40, so **not spam**. The third model is very sure, and the soft vote hears it. |
| 3 | The error correlation is **1.0**: the two models are wrong on the same rows and right on all the others, so they always give the same answer. Combining them gives **nothing**. |
| 4 | The out-of-fold copies saw only 4 folds out of 5. They were needed only to give the meta-learner honest inputs. For new rows we want the best members, so we refit them on **all** the training rows. (The members are then a little stronger than the copies that taught the weights. This small mismatch is accepted.) |
| 5 | The members and the weights each use only **part** of the rows (here 70% and 30%), and the weights learned on a small part are noisy (dataset practice, lesson 6). |
| 6 | Is the gain **real** (compare it with the spread between folds, 0.01), and is it worth 20 times the time, the memory and the work of keeping 5 models alive? Could a better single model, tuning or more data give the same? Can I still explain the decisions? |
| 7 | The table is in the order of the days, not of the scores. Stacking is in the **top group** (0.9488, inside one standard error of the best), so the work was not wasted: it showed that the gain is small and what it costs. We chose the simpler extra trees. |
| 8 | An unknown or missing column usually means that the caller sends the **wrong table** (a changed format, other columns). If the API ignored it, the model would get wrong inputs without any sign. It is safer to refuse at once and say which row and column. |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. I would remove exact duplicates, fix the split (70 / 15 / 15, test rows locked), say which class is positive (the 8% "yes"), choose the metric from the cost of each mistake (with 8% positives I would not use accuracy: PR-AUC or recall at a precision, and the log loss), and compute the baseline "always no".
2. I would take a logistic regression (baseline and probabilities), a scaled SVM or KNN, a random forest or extra trees, a gradient boosting model such as LightGBM, and CatBoost or XGBoost, plus a soft vote or a stack of three different ones. They cover the main families.
3. I would write the metric and the order of "simple" before the table, use the same stratified folds for everyone, and take the simplest model within one standard error of the best, as on Day 26.
4. I would give her the table with the spread between folds, a small API with a test that refuses bad input, the time to answer one request, and one limit of the data (for example: the rows may come from one period or one source, so the score may be lower on other customers).

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
