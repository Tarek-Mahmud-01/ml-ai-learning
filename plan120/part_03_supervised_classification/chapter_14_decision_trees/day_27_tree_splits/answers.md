# Day 27 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | **5 leaves** (overcast, sunny-high, sunny-normal, rain-weak, rain-strong). The depth is **2**: the longest path meets two questions (outlook, then humidity or wind). |
| 2 | Group A (all "yes"): Gini = 1 − 1² = **0**. Group B (5 and 5): 1 − (0.5² + 0.5²) = **0.5**. |
| 3 | **0.** The child is the same as the parent, so its impurity is the same, and the weighted average equals the parent's impurity. The question did not help. |
| 4 | The columns have only the values 0 and 1. "≤ 0.50" is true for 0 (**not** overcast) and false for 1 (overcast). scikit-learn always writes a binary question as "column ≤ number". |
| 5 | The different values are 1, 2 and 3, so there are **2** cuts: **1.5** and **2.5**. (No cut between the two 2s.) |
| 6 | **No.** Two questions can have very close gains, or equal gains, and the deeper choices can then differ. Both trees can be right. Compare them on validation rows or with cross-validation. |
| 7 | Each row has its own value, so every group has one row and is pure. The gain is the highest possible. But a new day has a new number, so the tree learned nothing it can use. It only memorised the table. |
| 8 | The mean of the values: (10 + 12 + 14) ÷ 3 = **12**. |
| 9 | Each new question splits a group into smaller groups, which can be purer. With enough questions, the tree can fit the training rows more and more exactly. |
| 10 | **Nothing changes** in who goes left or right. The cut points become 1000 times bigger. The tree gives the same answers. |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. The first question, "worst radius ≤ 16.8", sends 265 of the 398 training rows to the left (only 23 of them malignant) and 133 to the right (129 of them malignant).
2. The tree tried a cut for every column and scored each one with the Gini gain (or the information gain). This question had the highest score, 0.347 with Gini.
3. It does **not** show that a large radius causes cancer. It only shows that, in these rows, the radius separates the two groups well. Other columns that measure size carry similar information.
4. I would look at the mistakes on validation rows, especially the missed malignant tumours. I would also check with cross-validation that the tree is stable, and I would compare it with other models.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
