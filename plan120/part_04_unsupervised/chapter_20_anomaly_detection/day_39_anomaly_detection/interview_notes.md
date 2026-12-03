# Day 39 — Interview notes: the 20 questions of Part 4 (Days 34 to 39)

[← Day page](README.md)

Cover the answer, say yours aloud, then compare. Questions 1 to 6 are about clustering (Days 34, 35), 7 to 12 about reducing and choosing columns (Days 36, 37, 38), and 13 to 20 about anomaly detection (Day 39).

**1. How does K-Means work, and what does it minimise?**
It picks k centres, assigns each row to the nearest centre, moves each centre to the mean of its rows, and repeats until nothing changes. It minimises the within-cluster sum of squares (the inertia): the squared distance of each row to its centre. K-means++ chooses the first centres far apart, so the result is steadier.

**2. How do you choose k?**
I look at the inertia against k (the elbow), at the silhouette score, and at how stable the clusters are across seeds. I also ask which k is useful for the business. No label says which k is right.

**3. What are the weaknesses of K-Means, and why scale the features?**
It needs k, finds round clusters of similar size, is pulled by outliers, and can end in a local minimum. It uses distances, so a column with big numbers would decide the clusters: I scale the features first. It fails on moons or rings.

**4. When would you choose DBSCAN or a hierarchical method instead of K-Means?**
DBSCAN when the clusters have any shape and there is noise: it needs `eps` and `minPts` but not k, and it marks noise points. Hierarchical clustering when the table is small and I want the dendrogram, to cut the tree at any level.

**5. What is the difference between hard and soft clustering, and what does EM do?**
Hard: each row belongs to one cluster (K-Means). Soft: each row has a probability for each cluster (a Gaussian mixture). EM alternates two steps: the E-step finds the probability of each part for each row, and the M-step updates the means, covariances and weights using those probabilities, until the likelihood stops rising.

**6. How do you evaluate a clustering?**
Without labels: the silhouette score, the inertia, and the stability across seeds. With labels held back, only to measure: the adjusted Rand index. The cluster numbers are not ground truth, and a good score does not prove that the clusters are useful.

**7. What is an eigenvector in plain words, and how is SVD related to PCA?**
An eigenvector of a matrix is a direction that the matrix only stretches, and the eigenvalue is the stretch. The SVD splits any matrix into a rotation, a scaling and a rotation. PCA is the SVD of the centred data: the right singular vectors are the principal axes, and the squared singular values divided by n − 1 are the variances.

**8. What does PCA maximise, and why do we centre (and often scale) the data first?**
It maximises the variance of the data projected on each axis, with all axes at right angles. Without centring, the first axis would tend to point towards the mean. Without scaling, a column with big numbers wins only because of its unit.

**9. How many components do you keep, and what is the difference between PCA and LDA?**
I keep enough components for 90 or 95 percent of the variance, or I choose k by the cross-validated score of the model that uses them. PCA is unsupervised and keeps the most variance. LDA uses the labels and keeps the axes where the classes are far apart compared with their spread, at most classes minus one.

**10. Why not use t-SNE for features?**
t-SNE has no transform for new rows, depends on the perplexity and the seed, and its distances and group sizes mean nothing. It is a picture of neighbours. For features I use PCA, LDA or the original columns.

**11. What is the difference between feature selection and feature extraction, and between filter, wrapper and embedded methods?**
Selection keeps some of the original columns, extraction builds new mixed columns (PCA). A filter scores each column without a model (variance, correlation, mutual information, chi-square). A wrapper tries sets of columns with the model (forward, backward, RFE). An embedded method selects while training (L1, tree importance).

**12. What is multicollinearity, and why must selection happen inside cross-validation?**
Multicollinearity means that input columns are strongly related, so linear weights become unstable. VIF measures it. Selection uses the labels, so if it is done on all the data before cross-validation, the held-out rows influence the choice and the score is too good. I put it in a pipeline.

**13. What is the difference between supervised and unsupervised anomaly detection?**
Supervised: I have labelled anomalies and train a classifier, which works for kinds I have seen. Unsupervised: no labels, the model learns what is usual and flags the rest, which can find new kinds but is harder to judge. Semi-supervised: I train on rows known to be normal.

**14. How does Isolation Forest work?**
It builds trees with random cuts on random columns. Anomalies are few and different, so they are isolated in fewer cuts. The score is two to the power of minus the average path length divided by c of n, so short paths give a score near one. It needs no distances.

**15. What does Local Outlier Factor measure, and when does it fail?**
It compares the local density of a point with the density of its neighbours. A value near one is normal and a much bigger value is an outlier. It finds local outliers, but a dense group of anomalies looks normal to it, and duplicates give unreliable densities.

**16. How do you evaluate an anomaly detector with no labels?**
I inject made-up anomalies of the kinds I fear into held-out normal rows and measure how many are in the top alerts (precision@k and recall@k). I look at the false alarms to see what they have in common, and I use real labels for the kinds I do have. I do not use accuracy.

**17. What is the `contamination` parameter?**
It is the share of rows that the detector flags, so it sets the threshold. It is not learned. I choose it as an alert budget (how many alerts a person can read, and how costly a miss is), and I do not trust the default.

**18. What happens if the training data already contains anomalies?**
A frequent anomaly looks normal: K-Means gives it a centre, a mixture a component, and LOF sees a dense group. I remove the known patterns with a rule and use robust statistics (median and MAD). Even then, I test the detector with injected anomalies.

**19. How do you build an anomaly service, and what do you monitor?**
I load the trained model once, validate every row, score it, apply the rules, and return the score, the rules that fired and the alert. A test with the FastAPI test client checks the numbers and the bad input. In production I monitor the alert rate and the share of false alarms: a jump means that the data or the world has changed.

**20. Why is accuracy a bad metric for anomaly detection, and what do you use instead?**
If 1 row in 100 is an anomaly, always answering "normal" has 99% accuracy. I use precision and recall of the alerts, precision@k for a fixed number of alerts, and average precision, which summarises the whole precision–recall curve.

## Last-minute card
```text
K-Means: centres, inertia, scale, elbow/silhouette   DBSCAN: eps, minPts, noise   GMM: soft, EM
PCA: max variance, centre+scale, SVD   LDA: labels, ≤ classes-1   t-SNE/UMAP: pictures only
selection: filter / wrapper / embedded, inside CV   VIF = 1/(1-R²)
anomaly: IF = short path = anomaly (2^(-E[h]/c(n)))   LOF = density ratio   OCSVM = boundary, nu
no labels → inject anomalies, precision@k   contamination = alert budget   rules for the known, a model for the unknown
```
