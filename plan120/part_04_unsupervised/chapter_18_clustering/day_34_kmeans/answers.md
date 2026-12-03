# Day 34 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | The bank task is **classification**: a label exists, and we want to predict it for new customers. The shop task is **clustering**: there is no label, so we look for groups. |
| 2 | The centre is the mean, (2 + 4 + 9) ÷ 3 = **5**. J = (2−5)² + (4−5)² + (9−5)² = 9 + 1 + 16 = **26**. |
| 3 | After pass 1 the centre of group 1 moved towards the far points D, E and F, to (5.75, 4.75). B (2, 1) is then 28.125 away from it (squared), but only 2 from the new centre (1, 2) of group 0. Each row simply goes to its nearest **current** centre. |
| 4 | Every step lowers J, but a step only moves a centre to the mean of its **own** rows. No step can move a centre across a gap to the blob that has no centre. Lloyd stops at a **local minimum**. We need several starts (`n_init`) and a better start (k-means++). |
| 5 | **9 times** as likely, because the chance is proportional to the **squared** distance, and 3² = 9. |
| 6 | **Column A** (grams). Its differences are about 100 times larger, so in the squared distance it counts about 10,000 times more. |
| 7 | s = (2 − 2) ÷ 2 = **0**. The row is on the border: it is as far from its own cluster as from the nearest other cluster. |
| 8 | Apply the same `np.log1p` and the **same scaler** (the means and standard deviations come from the **training** rows), then give the row the segment of the nearest centre (`km.predict`). The scaler and the centres must come from the training rows. |
| 9 | The line **x = 3** (halfway between the centres, at a right angle to the line that joins them). |
| 10 | The silhouette uses distances in the feature space, and the space changed. In V3 the raw columns are in money units and one column dominates. In V4 the columns are in log units and scaled. A silhouette is only comparable between clusterings **in the same space**. |
| 11 | Without the log, 9 is only about 1 standard deviation below the mean, because the column has a few huge values. After the log, the typical customer is near 8.8 and this one is near 2.3, which is about **4.3 standard deviations** below the mean. The log stretches small values. |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. I recommend **two segments**. The silhouette is highest at k = 2 (0.283 on the training rows, 0.308 on the validation rows), and there is no clear elbow.
2. With k = 2 the runs from 20 different seeds mostly agree (mean ARI 0.858), and the validation rows fall in the two segments in nearly the same shares as the training rows (53% and 47%, against 57% and 43%).
3. Segment 0 (175 customers) buys little milk, grocery and detergents and paper, and about the same fresh and frozen food: it looks like hotels, restaurants and cafés. Segment 1 (133 customers) buys about 5 times more milk and grocery and 11 times more detergents and paper: it looks like shops.
4. I would not say these are the only customer types: the silhouette (0.28) shows that the groups are not clearly separate, and more clusters are not stable. I would not treat the segment numbers as facts, and I would check the odd customers by hand.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
