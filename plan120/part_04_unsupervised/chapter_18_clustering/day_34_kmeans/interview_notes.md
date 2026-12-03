# Day 34 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is the difference between classification and clustering?**
Classification is supervised: it learns from rows with a label to predict the label of new rows. Clustering is unsupervised: there is no label, so the algorithm finds groups of similar rows.

**2. Explain K-Means.**
Choose k and k start centres. Give every row to its nearest centre, then move each centre to the mean of its rows. Repeat until nothing changes. The result is k groups with small distances to their own centres.

**3. What does K-Means minimise?**
The sum of squared distances from each row to the centre of its cluster. It is called inertia, SSE or J.

**4. Why is the centre the mean?**
For a fixed group, the mean is the point that makes the sum of squared distances smallest. You can see it from the slope of the sum: it is zero at the mean.

**5. Does K-Means always find the best answer?**
No. Each step lowers or keeps J, so it stops, but at a local minimum that depends on the start. I use k-means++ and several starts (`n_init`), and keep the run with the lowest inertia.

**6. What is k-means++?**
A way to choose the start centres. The first one is a random row. Each next one is chosen with a chance proportional to its squared distance from the nearest centre chosen so far. The centres start spread out, so the result is better and more stable.

**7. How do you choose k?**
I look at the elbow of the inertia curve (inertia always falls with k, so I look for the bend), at the silhouette score for each k, at the stability across seeds, and at what is useful for the business. I do not choose by eye alone.

**8. What is the silhouette score?**
For one row, s = (b − a) ÷ max(a, b). Here a is the mean distance to the other rows of its cluster, and b is the mean distance to the nearest other cluster. It is between −1 and 1. Near 1 is good, near 0 is on the border, below 0 is probably the wrong cluster.

**9. Why do you scale the features for K-Means?**
K-Means uses Euclidean distance, so a column with big numbers dominates it. Without scaling, the clusters just follow that column. I fit the scaler on the training rows.

**10. What are the weaknesses of K-Means?**
You must give k. The start matters. It needs scaled columns. It finds only round clusters of similar size, because the borders are straight lines. Outliers pull the centres. Every row gets exactly one cluster, and there is no noise label.

**11. Why does K-Means fail on moon-shaped data?**
A row goes to its nearest centre, so the border between two clusters is a straight line. Two crescents cannot be split by a line. K-Means even finds a smaller J than the true grouping has, so it did its job, and the job is wrong for the shape. DBSCAN or a Gaussian mixture can help (Day 35).

**12. How do you check that your clusters are stable?**
I run K-Means with many seeds and compare the groupings with the adjusted Rand index. A high average means the groups do not depend on luck. For too large a k, the stability falls.

**13. How do you check clusters on new rows, and why is no test set needed?**
I fit the scaler and K-Means on the training rows, assign the validation rows to the nearest training centre, and compare cluster sizes and silhouette. There is no "right answer" to score, so I do not need a test score.

**14. Can you use labels in clustering?**
I do not use them to fit. If I have hidden labels, I use them afterwards as an outside check, for example with the adjusted Rand index. A cluster that does not match the labels may still be useful.

**15. How do outliers affect K-Means, and what can you do?**
A mean is not robust, and the distance is squared, so an extreme row can pull a centre or form a cluster of its own. I log or clip skewed columns, check for errors, and look at tiny clusters.

**16. K-Means or MiniBatchKMeans?**
MiniBatchKMeans uses small random batches. It is much faster for millions of rows, with a slightly worse J.

## Last-minute card
```text
J = sum of ||x - mu_k||^2         centre = mean of the group
Lloyd: assign to nearest centre -> move to the mean -> repeat   (local minimum)
k-means++: next centre with chance ~ D^2     n_init = several starts
scale first (distance!)         silhouette s = (b - a) / max(a, b)
choose k: elbow + silhouette + stability + business need
fails on: moons (straight borders), different spreads, outliers
labels (if any) = outside check only; cluster numbers are not facts
```
