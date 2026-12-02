# Day 25 — Answers

[← Day page](README.md)

**Open this only after you try.**

## Quick checks

| Check | Answer |
|---|---|
| 1 | Only **some**: the **support vectors**, the rows on the edge of the street, inside it, or on the wrong side. Rows that are correct and far from the street have hinge loss 0 and do not change the line. |
| 2 | **1** means malignant (we made `yb = (target == 0)`, because scikit-learn codes malignant as 0). "Always benign" is right for 56 of 85 rows: accuracy **0.659** (29 errors). |
| 3 | `‖(3, 4)‖ = √(9 + 16) = 5`, so the margin is `2 ÷ 5 =` **0.4**. |
| 4 | `y × score = 0.3` is above 0, so the row is on the **correct** side, but below 1, so it is **inside the street**. The hinge loss is `1 − 0.3 =` **0.7**. |
| 5 | Only the rows with `y × score < 1` (inside the street or on the wrong side) add their `y × x` to the gradient. Rows outside the street add nothing (the `w` term acts on the whole vector). |
| 6 | Close to **1** for two rows that are very near each other (or the same row). Close to **0** for rows far apart: for (1, 2) and (10, 10), with `γ = 0.5`, it was 3.3e-32. How near is "near" depends on `γ`. |
| 7 | **Nothing changes.** The boundary depends only on the support vectors. If we delete the other rows and train again, we get the same boundary. |
| 8 | `C = 1000` with `γ = 30`: 0 training errors and 245 support vectors, but 10 validation errors. This is **overfitting**: it follows single training rows. |
| 9 | Inside the tube the loss is 0, and the loss stays 0 if the row moves a little. So the row has **no influence** on the curve, and it is not a support vector. |
| 10 | The RBF kernel is built from **distances**. In the raw table two columns have huge numbers and make almost all of the distance, so the other 28 columns are almost ignored. The raw RBF model made 13 errors; after scaling, 2. |
| 11 | The score is a signed number that grows with the distance from the boundary (for example −2.06). It can be any real number and it is not calibrated. To get a probability, fit a sigmoid on the scores (`probability=True`, Platt scaling) or use `CalibratedClassifierCV` (Day 22). |
| 12 | The table of kernel values has `n × n = 10¹²` numbers (8,000 GB as 8-byte numbers). It cannot be kept, so values are calculated again and again, and the training time grows at least like `n²`. Use `LinearSVC`, a tree model, or a neural network. |

## Done when (paper exercise)
Take the six rows of lesson section 3. **Draw:** the line `x₁ = 2` (`w = (1, 0)`, `b = −2`), two dashed lines at `x₁ = 1` and `x₁ = 3` (the edges
of the street, where `y × (w · x + b) = 1`), and circle the support vectors (1, 1), (1, 3) and (3, 2). The street is `2 ÷ ‖w‖ = 2` wide.
**`C`:** the price of a row inside the street. Big `C` gives a narrow street and few mistakes, small `C` a wide street.
**`γ`:** the width of the RBF bell. Big `γ` gives a wiggly boundary (overfit), small `γ` a smooth boundary (underfit).

## Final task (example answer)
1. The kernel table for 2 million rows would have `2,000,000² = 4 × 10¹²` numbers, about 32,000 GB if each is 8 bytes. SVC does not keep all of it, but the training time still grows at least like `n²` (in our test it became 3 to 4 times longer each time the rows doubled), so it is not a good first choice.
2. I would start with a scaled logistic regression as a baseline, then a gradient boosting model, which is usually the best on tables, and `LinearSVC` if a linear model is enough. I could train an RBF SVC on a sample of, for example, 20,000 rows to see whether the curved boundary helps at all.
3. The 40 columns must be scaled (fitting the scaler on the training rows only) and categories must be encoded. If we forget, a few columns with big numbers decide all the distances: in our breast cancer test the raw RBF model made 13 errors and the scaled one 2.
4. An SVM gives a score, not a probability. I could use `probability=True` (slow, and it adds an internal cross-validation) or `CalibratedClassifierCV`, then check the calibration (Day 22). Or I would choose logistic regression or gradient boosting, which give probabilities more directly.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
