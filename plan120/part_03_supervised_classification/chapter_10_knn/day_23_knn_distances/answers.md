# Day 23 — Answers

[← Day page](README.md)

**Open this only after you try.**

## Quick checks

| Check | Answer |
|---|---|
| 1 | **Nothing is calculated.** KNN only **stores** the training rows. All the work (distances, sorting, voting) happens at prediction time. |
| 2 | **Malignant** is the positive class. In our `y` it is **1** (we wrote `y = (data.target == 0).astype(int)`, because scikit-learn itself codes malignant as 0). |
| 3 | The gaps are 3 and 4. Manhattan = 3 + 4 = **7**. Euclidean = √(3² + 4²) = √25 = **5**. |
| 4 | **1.0**. b points in exactly the same direction as a, and cosine ignores length. |
| 5 | The 4 nearest are red, blue, blue, red: **2 against 2**, a tie. sklearn takes the first class in `classes_`, so with red = class 0 it answers **red**. (I checked this with a small run.) This is why we use an odd k with two classes. |
| 6 | The last step of the loop: the two lines that count `votes` and the line `answers.append(classes[np.argmax(votes)])`. For regression, replace them with `answers.append(ytr[near].mean())` (or `np.average(ytr[near], weights=w)` for weighted). The distance and sort lines stay the same. |
| 7 | `worst area` almost **disappears** from the distance: its share of the squared distance falls from 73 % to about 0.0003 %, and `mean area` takes over (26 % before, **97 %** after). KNN is now almost "KNN on mean area". In a separate run (not in the lesson), raw KNN with k = 5 made 7 validation errors before the change and 9 after. The lesson: raw KNN depends on the **unit** you happen to use. |
| 8 | Each training row is its own nearest neighbour, at distance 0. So 1-NN copies the true answer and the training error is 0 for any data (unless two equal rows have different labels). It says nothing about **new** rows. Use validation rows. |
| 9 | **No.** The answer is a mean (or a positive-weighted mean) of neighbour targets, so it lies between the smallest and the largest of them, and inside the training range. |
| 10 | side = 0.25^(1/2) = **0.5**. Half of the width of each column is needed to hold a quarter of the points. |
| 11 | **No.** The tree finds the same neighbours as brute force. It only changes how much work is needed. (When two rows have exactly the same distance, the order between them can differ.) |
| 12 | Row 297 has **0** malignant neighbours out of 13. A rule "malignant if at least 1 vote" still says benign, because 0 votes is below 1. Only the rule "at least 0 votes" would catch it, and that calls every row malignant. |
| 13 | They have the **same number of errors**, and V3 is **simpler**: no weights, the default distance, one setting less to fit to noise. A more complex model needs a clear gain to earn its place. |
| 14 | **No.** It is the position inside the array you gave to `fit`, that is the training rows. To get the row of the original table, use `train[5]` (the positions of the training rows). |

## Done when
- Your `knn_classify` equals scikit-learn on 4 values of k, 3 values of p and plain and weighted votes: the tests do exactly this.
- **Euclidean, Manhattan or cosine?** Euclidean for numeric columns on one scale. Manhattan when one big gap should not decide, or with many columns. Cosine when only the **mix** counts and not the length (word counts, embeddings).
- **Why does KNN suffer in high dimensions?** With many columns the points are far from each other, the nearest and the farthest points are almost equally far (ratio 0.89 at 1,000 columns in our simulation), and useless columns add noise to every distance.

## Final task (example answer)
1. The 97.6 % is **83 right out of 85** validation rows (2 wrong). One row is 1.2 points. A rough 95 % range for such a score is about **92 % to 99 %** (the Wilson interval; I calculated it separately), and because we tried many settings on the same 85 rows, the number is probably a little optimistic. The baseline "always benign" gets 65.9 %.
2. KNN stores **all** training rows and, for each new patient, calculates a distance to **every** stored row. With 10 million stored rows and 30 columns, that is about 300 million numbers per prediction, and about 2.4 GB just to hold the table as 8-byte numbers (10 million × 30 × 8 bytes). A KD-tree does not help much with 30 columns (lesson section 11), so we would need approximate search or another model.
3. The data has only 29 malignant validation rows: we found 28 of them, so the recall (96.6 %) has a wide range (about 83 % to 99 %). I would also look at the missed row (row 297 looks benign to all its neighbours), choose a threshold from costs (Day 22), check the probabilities, and open the **test** rows once at the end. Other hospitals use other machines, so I would also test on data from a different place.
4. Next: compare with logistic regression (Days 17 and 18) and the other models on the same rows, use cross-validation for steadier scores (Day 40), try removing useless columns, and measure the real prediction time on the expected data size.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
