# Day 25 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is a support vector machine?**
A classifier that draws the separating line (a hyperplane in many columns) with the widest margin between the classes. Only the rows closest to the margin decide the line.

**2. What are support vectors?**
The training rows on the edge of the margin, inside it, or on the wrong side. They are the only rows with a non-zero weight in the model. If you delete the other rows and train again, you get the same boundary.

**3. What is the margin and how is it calculated?**
With the scale rule `y × (w · x + b) ≥ 1`, the closest rows are at distance `1 ÷ ‖w‖` from the line, so the margin is `2 ÷ ‖w‖`. A wider margin means a smaller `‖w‖`, so we minimise `½‖w‖²`.

**4. What is the hinge loss?**
`max(0, 1 − y × score)`. It is 0 for rows that are correct and outside the margin, between 0 and 1 for correct rows inside the margin, and above 1 for wrong rows.

**5. What does the parameter C do?**
It is the price of a mistake in `½‖w‖² + C × Σ hinge`. A large C gives a narrow margin that fits the training data closely and can overfit. A small C gives a wide margin that accepts mistakes and can underfit.

**6. What does gamma do in the RBF kernel?**
`exp(−γ‖x − z‖²)`: gamma sets how far the influence of one support vector reaches. A large gamma gives a small reach and a wiggly boundary that overfits. A small gamma gives a smooth, almost linear boundary.

**7. What is the kernel trick?**
The SVM only uses dot products between rows. A kernel function gives the dot product in a bigger feature space without building the new columns. So a linear boundary there becomes a curved boundary in the original columns.

**8. Which kernels do you know and when do you use them?**
Linear for large, sparse or almost linearly separable data. Polynomial for curves of a fixed degree, though it is used less. RBF as the usual first choice for non-linear data. I always scale first.

**9. Why must you scale the features for an SVM?**
Kernels like RBF are based on distances, so columns with big numbers dominate. On breast cancer the RBF SVM made 13 errors on raw columns and 2 on scaled ones. I fit the scaler on the training rows only.

**10. Do SVMs give probabilities?**
Not directly. They give a score, the signed distance-like number from the boundary. `probability=True` fits a sigmoid on the scores with an internal cross-validation, which is slow. I check the calibration if I need good probabilities.

**11. What is SVR and what does epsilon do?**
Support vector regression fits a tube of half-width epsilon around the prediction. Errors inside the tube cost nothing, and errors outside cost `|y − ŷ| − ε`. Only rows on or outside the tube are support vectors, so a bigger epsilon gives fewer support vectors and a simpler curve.

**12. SVR against linear regression?**
SVR uses an epsilon-insensitive loss, linear instead of squared outside the tube. So a few wrong rows have a bounded pull: in our test five wrong rows moved linear regression's slope from 2.01 to 1.33 but did not move the SVR slope. With a kernel it can also fit curves. On the diabetes data, a tuned SVR was not clearly better than linear regression.

**13. Why is SVM training slow on big data?**
It needs an n by n table of kernel values. It cannot keep all of it for big data, so it keeps a cache and recomputes values, and the training time grows at least like n squared. It is fine for small and medium data. For very big data I use a linear SVM, a tree ensemble or a neural network.

**14. How do you choose C and gamma?**
By a search on validation data (or cross-validation) over a grid, usually on a log scale such as 0.1, 1, 10, 100. I check that a gain of one or two rows is not just noise, and I never use the test rows.

**15. How do you handle more than two classes with an SVM?**
SVC trains one SVM for each pair of classes (one-vs-one, 45 for 10 classes) and the classes vote. `LinearSVC` uses one-vs-rest.

**16. How does an SVM differ from logistic regression?**
Logistic regression minimises log loss over all rows and gives probabilities. The SVM minimises hinge loss, so only the rows near the margin matter, and it gives a score. With a kernel the SVM can make curved boundaries.

## Last-minute card
```text
margin = 2/||w||        support vectors = rows with y(w.x+b) <= 1
hinge = max(0, 1 - y*score)        J = 1/2 ||w||^2 + C * sum(hinge)
big C: narrow street, fits train | small C: wide street
RBF k = exp(-gamma ||x-z||^2)   big gamma: wiggly, overfit | small gamma: smooth
SVR loss = max(0, |y - yhat| - eps)   rows inside the tube: not support vectors
SCALE first (RBF on raw columns = bad)   score is not a probability   n x n table: small/medium data
```
