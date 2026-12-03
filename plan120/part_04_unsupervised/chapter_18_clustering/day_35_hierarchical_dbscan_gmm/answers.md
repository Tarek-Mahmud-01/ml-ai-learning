# Day 35 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | Blobs: K-Means, Ward or a mixture (single linkage and DBSCAN fail here, because two of the blobs touch). Tilted blobs: a Gaussian mixture with full covariance. Moons: DBSCAN or single linkage (they follow a curve). Rings: DBSCAN or single linkage. Methods that use centres or ellipses cannot split rings. (Section 6 shows the numbers.) |
| 2 | **No.** The adjusted Rand index only looks at which rows are together. The names of the groups do not matter. |
| 3 | Single linkage uses the **smallest** distance between a point of one cluster and a point of the other (|2 − 4| = 2). Complete linkage uses the **largest** (|1 − 4| = 3). The smallest of several distances is never larger than the largest. |
| 4 | **No.** With ε = 10, the point 20.0 has 10, 10.4, 11 and itself within 10, so 4 points, which is at least 3. It becomes a **core** point, and everything joins one cluster. A very large ε removes the noise and also the clusters. |
| 5 | `predict` returns the component with the largest probability: with a tie, the first one (index 0). `predict_proba` returns both probabilities, `[0.5, 0.5]`. |
| 6 | **K-Means** or a **Gaussian mixture**, because they do not need a gap. DBSCAN and single linkage need a region of low density between the clusters. A mixture is better when the clusters have different shapes. |
| 7 | K-Means and `GaussianMixture` have a `predict` method: they can give a new row to a cluster. `AgglomerativeClustering` only has `fit_predict`: it clusters the rows it is given, and has no rule for new rows. |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
- **A (two tilted, overlapping clouds):** a **Gaussian mixture with `full` covariance**, because it has a tilted ellipse for each cloud and gives probabilities. I choose k and the covariance type with the BIC (lower is better) and with `n_init` several starts.
- **B (a ring with mistakes):** **DBSCAN**, because the ring is curved and the far points should be marked as noise. I scale the columns and choose ε from the k-distance curve and the plateau of the cluster count, with no labels.
- **C (three round groups, new customers):** **K-Means** with k-means++, because it is fast and `predict` labels new customers. I choose k with the silhouette, the stability across seeds and the business need, and I scale the columns first.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
