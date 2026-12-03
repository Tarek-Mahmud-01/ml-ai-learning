# Day 35 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. How does hierarchical (agglomerative) clustering work?**
Every row starts as its own cluster. The two closest clusters are merged again and again, until one cluster is left. The merges make a tree, the dendrogram. I cut the tree at a height, or at k clusters.

**2. What are single, complete, average and Ward linkage?**
They are ways to measure the distance between two clusters. Single uses the smallest distance between two points, one from each. Complete uses the largest. Average uses the mean of all pair distances. Ward merges the pair that raises the total within-cluster squared distance the least. Single can follow chains and curves, but can chain through strays. Complete and Ward give compact groups.

**3. How do you read a dendrogram?**
The height of a bridge is the distance at which two clusters merged. A horizontal cut gives the clusters it crosses. I cut in a long gap with no merges.

**4. What are the limits of hierarchical clustering?**
It needs all pair distances, so memory grows with n². A merge cannot be undone. It cannot label new rows. The result depends on the linkage.

**5. How does DBSCAN work?**
A point is a core point if at least minPts points (itself included) are within ε of it. Clusters grow through core points that are close to each other. Border points join a cluster but do not spread it. Points that nothing reaches are noise.

**6. When do you use DBSCAN instead of K-Means?**
When clusters are curved or have different shapes, when I do not know k, and when I want strays marked as noise. Not when clusters have very different densities, when they touch with no gap, or in many columns.

**7. How do you choose ε and minPts?**
minPts is at least the number of columns plus one, often twice the number of columns. For ε I sort every point's distance to its (minPts − 1)-th neighbour and look for the knee, or I look for a plateau where the number of clusters stays the same as ε grows. I scale the columns first, and I do not tune on labels.

**8. What is hard against soft clustering?**
Hard clustering gives every row exactly one cluster (K-Means, DBSCAN, hierarchical). Soft clustering gives a probability for each cluster (Gaussian mixture), so I can see which rows are uncertain.

**9. What is a Gaussian mixture model?**
The data are modelled as a weighted sum of Gaussian bell-shaped clouds: p(x) = Σ π_k N(x | μ_k, Σ_k). Each cloud has a weight, a mean and a covariance matrix.

**10. What does the EM algorithm do?**
It fits a model with hidden groups. The E-step computes, for each row, the probability (responsibility) that each component produced it. The M-step recomputes the weights, means and covariances, with the rows weighted by those responsibilities. It repeats until the likelihood stops growing. It never lowers the likelihood, but it can stop at a local maximum, so I use several starts.

**11. How is a Gaussian mixture related to K-Means?**
K-Means behaves like a mixture with round clouds of the same size, and with hard labels. A mixture with full covariances can follow tilted clusters, and it gives probabilities.

**12. What do the covariance types mean, and how do you choose?**
`spherical`: round clouds of different sizes. `diag`: ellipses along the axes. `tied`: one tilted shape for all. `full`: its own tilted ellipse for each cloud. I compare them, and different k, with the BIC (lower is better), and I look at the validation data. On my penguin data the BIC chose `tied`, and `full` came second.

**13. What is the adjusted Rand index?**
It compares two groupings by counting the pairs of rows that are together in both or apart in both, and it subtracts the agreement that random groups would give. It is 1 for the same grouping, near 0 for random, and it ignores the cluster names. It needs labels, so it is a test tool.

**14. Can you trust the silhouette to compare these methods?**
Not for curved clusters. In my rings test the perfect answer had the lowest silhouette. It likes round, separated clouds.

**15. How do you pick a method from a scatter plot?**
Round blobs: K-Means or Ward. Tilted overlapping clouds: a Gaussian mixture. Curves or rings with gaps and strays: DBSCAN. Small data where I want to see a tree: Ward and a dendrogram. Touching groups: K-Means or a mixture, because density has no gap to follow.

## Last-minute card
```text
hierarchical: merge the 2 closest clusters, repeat -> dendrogram -> cut.   single=chains  complete=compact  ward=min rise of J
DBSCAN: core = >= minPts within eps; clusters grow via core points; rest = noise (-1)
        choose eps: knee of the k-distance curve, or plateau of the cluster count (no labels)
GMM: p(x) = sum pi_k N(x | mu_k, Sigma_k); soft labels; EM: E = responsibilities, M = weighted mean/var/weight
     likelihood never falls, local maximum -> n_init;  BIC to choose k and covariance type
ARI: pairs together/apart, minus chance; 1 = same, 0 = random
shape -> method: blobs: KMeans/Ward | tilted: GMM full | curves+strays: DBSCAN | touching: KMeans/GMM
```
