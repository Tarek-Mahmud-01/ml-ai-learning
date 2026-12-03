# Day 37 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What does PCA maximise?**
The variance of the data projected on each new axis. The first axis has the most variance, the second has the most of what is left, and the axes are at right angles.

**2. What are the steps of PCA?**
Centre the columns (and scale them if the units differ), compute the covariance matrix, take its eigenvectors and eigenvalues, sort them from the biggest eigenvalue, keep the first k eigenvectors, and multiply the centred data by them.

**3. What are the eigenvalues and eigenvectors in PCA?**
The eigenvectors of the covariance matrix are the new axes. The eigenvalue of an axis is the variance of the data along it. The explained variance ratio is the eigenvalue divided by the sum of all eigenvalues.

**4. Why do we centre the data, and why do we often scale it?**
Centring makes the covariance describe the spread around the mean. Scaling stops a column with big numbers from winning the first axis only because of its unit.

**5. How many components do you keep?**
I look at the scree plot and the cumulative explained variance (90 or 95 percent is common). When PCA feeds a model, I choose k by cross-validation, because the best score matters more than the variance.

**6. What is the difference between `np.linalg.eig` and `np.linalg.eigh`, and between our PCA and scikit-learn's?**
`eigh` is for symmetric matrices such as a covariance matrix: it returns real values, sorted. scikit-learn chooses by the shape of the table: for few columns and many rows it also uses the covariance matrix and `eigh`; for wide or big tables it uses the SVD of the centred data, which has better numerical behaviour. The axes are the same up to sign.

**7. Why is the sign of a principal component not fixed?**
If `v` is an eigenvector, then `−v` is one too. Both describe the same axis, so signs can differ between libraries and computers.

**8. PCA or LDA?**
PCA is unsupervised: it keeps the most variance. LDA is supervised: it keeps the axes where the class means are far apart compared with the spread inside the classes. LDA is better for a classification with few axes, but it needs labels and gives at most classes minus one axes.

**9. Why does LDA give at most classes − 1 axes?**
The between-class scatter is built from the class means, and the means are tied by the overall mean. So its rank is at most classes minus one, and only that many axes have a non-zero value.

**10. Can PCA make a classifier worse?**
Yes. PCA ignores the labels, so the axes with the most variance may not be the axes that separate the classes. I check the score of the model on k components with cross-validation.

**11. Why not use t-SNE for features?**
t-SNE has no `transform` for new rows, its result changes with the perplexity and the seed, and its distances and group sizes are not meaningful. I use it to look at the data. For features I use PCA, LDA or the original columns.

**12. What is perplexity in t-SNE?**
Roughly, how many neighbours each point pays attention to. A small value gives many small broken groups. A large one merges groups. I try two or three values.

**13. What does t-SNE minimise?**
The KL divergence between the neighbour probabilities in the original space (P) and in the picture (Q). It is big when two rows that are neighbours in the data are far apart in the picture.

**14. t-SNE or UMAP?**
Both draw neighbours. UMAP scales better to big tables, often keeps a bit more of the global structure, and has a `transform` for new rows. Both are only for looking, and both depend on settings and on the seed.

**15. Why must PCA be fitted on the training rows only?**
The axes are learned from data, so they are part of the model. If validation or test rows help to make them, the score is no longer an honest estimate. A `Pipeline` fits PCA on the training part of each fold.

**16. What are the weaknesses of PCA?**
It is linear (it cannot unroll a curved shape), it is sensitive to scale and to outliers, and the new columns are mixtures of the old ones, so they are hard to explain.

**17. What is the reconstruction error?**
The difference between the data and its rebuilt version from k axes. On the training rows, the total squared error is (n − 1) times the sum of the eigenvalues that were dropped.

**18. PCA or feature selection?**
PCA builds new columns from all the old ones. Feature selection keeps some of the old columns, so the model stays easy to explain. Day 38 compares them.

## Last-minute card
```text
PCA: centre (scale) → covariance → eigh → sort → keep k → Z = Xc W_k
explained ratio = λ_i / Σλ        reconstruction error = (n-1) × dropped λ
PCA = most variance, no labels     LDA = classes apart, labels, ≤ classes-1 axes
t-SNE / UMAP = pictures of neighbours, never features, never read distances
fit on TRAINING rows only (Pipeline)
```
