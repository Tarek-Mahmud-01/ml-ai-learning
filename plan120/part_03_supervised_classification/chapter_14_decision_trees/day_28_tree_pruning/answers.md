# Day 28 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | **Yes**, this is overfitting: the gap is 18 points. I would limit the depth or the leaf size, or prune the tree, and choose the size with cross-validation. More training rows or removing noisy columns can also help. |
| 2 | The node "hours 4, 5" memorises: two more questions are used only to put the one student with 5 hours (who failed) into a leaf of his own. With `min_leaf = 2`, a leaf may not hold one row, so this node stays a leaf [1, 1], and the tree gets 3 leaves. |
| 3 | The training score rises with every question, so it would always choose the biggest tree. CV scores rows that the tree did not use for fitting. |
| 4 | **No.** Every leaf must keep at least 50 training rows. |
| 5 | **Fewer leaves.** A bigger alpha makes each leaf more expensive, so more branches are cut. |
| 7 | **Not necessarily.** Both can be reasonable. A tree has high variance: other rows can make another question the best one. Compare the trees with validation rows or CV. |
| 8 | **No more than 500,000**, and usually less. Each leaf predicts the mean of its own training prices, so every prediction lies between the lowest and the highest training price. A tree cannot go beyond the range it has seen. A straight-line model can. |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. This is **overfitting**: 100% on the training rows and 78% on new rows is a big gap. The tree memorised the training rows.
2. **Pre-pruning** (a limit such as `max_depth` or `min_samples_leaf`) is simple and fast, and best when you already know the right size or the labels are noisy. **Post-pruning** (`ccp_alpha`) grows the full tree and cuts it back, and it is best when you can afford the time and want the cut to look at the whole tree.
3. I choose the size, or alpha, with cross-validation on the training rows. I look at the validation rows once, to check the choice. The test rows stay locked.
4. I would check for noisy labels, useless columns, leakage and a score that is too different between CV and validation. I would also try a forest (Day 29) or another model, because one tree has a high variance.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
