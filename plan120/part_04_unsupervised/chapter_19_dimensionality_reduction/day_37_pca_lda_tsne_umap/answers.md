# Day 37 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | About **5** axes. The 45 copies add almost no new direction, so 5 axes (or a few more for the small differences) hold nearly all the variance. |
| 2 | **One eigenvalue is 2 × the variance of x, the other is 0.** All the points lie on one line, so the second axis has no spread. (The covariance matrix is `[[s, s], [s, s]]`; its eigenvalues are `2s` and `0`.) |
| 3 | So that the covariance matrix describes the **spread around the centre**. Without centring, the first axis would tend to point from the origin towards the mean of the data (when the mean is far from 0), and the variance would be measured from the origin. |
| 4 | PC2 holds `3 ÷ 10 = 0.3`. For 80%: PC1 alone is 0.6, PC1 + PC2 is 0.9, so **k = 2**. |
| 5 | **`income`.** Its numbers spread over thousands of dollars and its variance is huge compared with the variance of the age in years. Scale first. |
| 6 | So that in each fold PCA is fitted on the **training part of the fold only**. If PCA is fitted before CV, the validation part of each fold has helped to make the axes (leakage), and the CV score cannot be trusted. |
| 7 | **2** axes (classes − 1). |
| 8 | **No.** The distance between islands is not meaningful in t-SNE or UMAP. You may say only that rows inside an island are neighbours. Check the claim in the original table. |
| 9 | **No.** It shows that scaling did not help **on this data**: all 64 pixels share one unit. A likely reason is that scaling makes the rarely dark pixels count as much as the busy ones (dataset practice lesson 7 shows that this explains only part of the loss). It helped on the breast cancer data (section 5), where the units differ. |
| 10 | **No.** One row in 269 is 0.37 points, and the fold spread is about 1 point. We can say that PCA with 28 columns keeps the score of 64 columns, but not that it is more accurate. |

## Final task (example answer)
1. No. t-SNE has no `transform`: it cannot place the new customers that arrive tomorrow, and each run makes a new picture.
2. I would use the original columns, or PCA (fitted on the training rows, inside the pipeline), because PCA gives a fixed formula that also works for new rows.
3. t-SNE is good for **looking**: it shows which customers are neighbours and whether groups exist.
4. I would try two or three perplexities, colour the picture by the label after the fact, and check that a group I see is also a group in the original table.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
