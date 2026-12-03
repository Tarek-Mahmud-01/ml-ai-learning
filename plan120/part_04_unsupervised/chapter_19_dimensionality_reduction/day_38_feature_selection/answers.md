# Day 38 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | **Extraction (creation).** BMI is a new column built from two old ones. Dropping weight and height afterwards keeps only the new column. Selection would keep one of the old columns as it is. |
| 2 | The AUC needs no threshold and uses the predicted probabilities, so it changes smoothly. With 398 rows, one row moves the accuracy by 0.25 points, so small differences between column sets would be hidden in the steps. |
| 3 | The variance changes (it is multiplied by 1,000,000 when metres become millimetres). The `|r|` with the target does **not** change: r has no unit. |
| 4 | `p(1,1) = 0.5`, `p(0,0) = 0.5`, the other cells are 0, and each `p(x) = p(y) = 0.5`. `I = 2 × 0.5 × ln(0.5 ÷ 0.25) = ln 2 = 0.693`. |
| 5 | O for class 1 is 3 and for class 0 is 0. E is 1.5 for both. `chi² = (3 − 1.5)² ÷ 1.5 + (0 − 1.5)² ÷ 1.5 = 1.5 + 1.5 = 3`. |
| 6 | The other columns **cannot predict** this column with a straight-line model: R² is 0, so it is not a copy or a mix of the others. |
| 7 | About `(100 + 99 + 98 + 97 + 96) × 5 = 2,450` model fits. |
| 8 | **Fewer.** A small C is a strong penalty, so more weights are pushed to 0. |
| 9 | The one with Jaccard 0.95: it picks the same columns whatever the rows, so I can name them with more confidence. (A set of 0.5 means that about half of the columns change from fold to fold.) |
| 10 | **No.** The VIF recipe does not read the labels, so the held-out rows cannot leak the answer through it. It still uses the other rows' values, but it is a small effect. The labels are what makes selection dangerous. |
| 11 | **No.** Each PCA column is a mixture of all 30 measurements. A selection method gives a list of names. |

## Final task (example answer)
1. The 20 columns are chosen using the labels of **all** the customers, and then cross-validation is run. The validation parts of the folds have helped to pick the columns, so the score is too good (section 10). With 2,000 columns and 800 rows, some columns look good by chance.
2. I would put the selection step **inside** the pipeline, so that it is fitted on the training part of each fold only, and keep a final set of rows for one last check.
3. Correlation sees one column at a time and straight lines only, so I would add mutual information or a model-based method (L1 or a forest), and I would remove copies with a VIF filter. I would also look at the stability of the chosen columns.
4. I would report the score of the whole pipeline (selection included), the number of columns kept, how stable the set is, and the score on the final rows.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
