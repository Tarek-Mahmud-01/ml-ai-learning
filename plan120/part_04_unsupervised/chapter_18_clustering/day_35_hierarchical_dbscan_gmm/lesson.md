# Day 35 — Hierarchical clustering, DBSCAN and Gaussian mixtures

[← Day page](README.md)

Yesterday's K-Means needs **k**, finds only **round** groups, gives every row **one** group, and has **no place for strays**. Today we meet three other answers: a **tree** of merges (hierarchical), **crowded regions** (DBSCAN), and **soft probabilities** with bell-shaped groups (Gaussian mixture). The real skill is to **choose the method from the shape of the data**.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [shape_tools.py](shape_tools.py): it holds four simulated shapes, the penguin split and the rule that chooses ε.
**Your class notes** only name hierarchical and density-based clustering in a list. Here they are in full.

**Two rules for Part 4 (as on Day 34).**
1. **Hidden labels.** The simulations have true groups, and the penguins have a species. We **never** use them to fit. We use them **afterwards, to measure**.
2. **The split.** The four **simulated shapes** are drawn whole: nothing is predicted, so they need **no split and no test rows**. The **penguins** use the Day 1 split: the scaler and the models are fitted on the **239 training rows**, and the **51 validation rows** check them. No test rows are used.

| Symbol | Meaning |
|---|---|
| `d(a, b)` | the distance between two points; `ε` ("epsilon") and `minPts` are the two settings of DBSCAN |
| `π_k`, `μ_k`, `Σ_k` | the weight, the mean and the covariance matrix (Day 24) of component k of a Gaussian mixture |
| `N(x ∣ μ, Σ)` | the bell-shaped density of a Gaussian with mean μ and spread Σ |
| `r_ik` | the **responsibility**: the probability that row i belongs to component k |

---

## 1. The idea: four ways to group

**A story.** Four friends sort a pile of photos. The first makes k piles around k "typical" photos (K-Means, Day 34). The second keeps merging the two **most similar** photos or piles, until there is one big pile: a **family tree** (hierarchical). The third looks for **crowded places** in the pile and calls the lonely photos "strays" (**DBSCAN**). The fourth says "this photo is 70% beach and 30% city" (**Gaussian mixture**).

| Method | A cluster is... | You give | Strays (noise)? | Soft labels? |
|---|---|---|---|---|
| K-Means (Day 34) | the rows nearest to one centre | k | no | no |
| Hierarchical | one branch of a tree of merges | k, or a cut height | no | no |
| DBSCAN | a crowded region, joined through close neighbours | ε and minPts | **yes** | no |
| Gaussian mixture | one bell-shaped cloud | k and a shape type | no | **yes** |

We test them on four simulated shapes (fixed seeds, 300 rows each). Round blobs are easy. The tilted blobs overlap and are stretched. The moons and the rings (`make_circles`, called "circles" in the code) are curved, with a gap between the groups.

![The four simulated shapes](plots/shapes.png)

**Quick check 1:** For each shape of the picture, say which of the four methods you expect to work, before you read on.

**Interview answer:**
> "K-Means finds round clusters around centres. Hierarchical clustering builds a tree of merges. DBSCAN finds dense regions and marks the rest as noise. A Gaussian mixture models each cluster as a bell-shaped cloud and gives probabilities. I choose by the shape of the data."

---

## 2. The measure: adjusted Rand index (ARI)

**Why we need it.** When true groups exist (hidden while fitting), we want one number that says how well a clustering agrees with them. The cluster **numbers do not matter** ("group 0" may be "group 1"), so we compare **pairs of rows**.

**Definition:** the **Rand index** is the share of **pairs of rows** on which the two groupings agree: both put the pair **together**, or both put it **apart**. The **adjusted** Rand index (ARI) subtracts the agreement you would get from **random** groups:

```text
ARI = (A − E) ÷ (M − E)       A = pairs together in both     P = pairs together in the truth     Q = pairs together in the result
                              E = P × Q ÷ N  (by chance)     M = (P + Q) ÷ 2     N = all pairs
```

**By hand.** Six rows, truth `0 0 0 1 1 1`, result `0 0 1 1 1 1`. There are N = 15 pairs. Together in the truth: P = 3 + 3 = 6. Together in the result: Q = 1 + 6 = 7. Together in both: A = 1 + 3 = 4. Apart in both: 6. So the Rand index is (4 + 6) ÷ 15 = 0.667, E = 6 × 7 ÷ 15 = 2.8, M = 6.5, and ARI = (4 − 2.8) ÷ (6.5 − 2.8) = **0.324**.

```python
from itertools import combinations
import numpy as np
from sklearn.metrics import adjusted_rand_score, rand_score

truth = [0, 0, 0, 1, 1, 1]                      # made for practice: the hidden groups of 6 rows
found = [0, 0, 1, 1, 1, 1]                      # what a clustering returned
pairs = list(combinations(range(6), 2))
both_same = sum(truth[i] == truth[j] and found[i] == found[j] for i, j in pairs)
both_apart = sum(truth[i] != truth[j] and found[i] != found[j] for i, j in pairs)
same_truth = sum(truth[i] == truth[j] for i, j in pairs)
same_found = sum(found[i] == found[j] for i, j in pairs)
print(f"{len(pairs)} pairs | same in both {both_same} | apart in both {both_apart} | Rand index {(both_same + both_apart) / len(pairs):.4f}")
expected = same_truth * same_found / len(pairs)             # pairs that agree by chance
ari = (both_same - expected) / ((same_truth + same_found) / 2 - expected)
print(f"expected by chance {expected:.2f} | ARI = ({both_same} - {expected:.2f}) / ({(same_truth + same_found) / 2} - {expected:.2f}) = {ari:.4f}")
print("sklearn:", round(rand_score(truth, found), 4), round(adjusted_rand_score(truth, found), 4),
      "| names swapped:", round(adjusted_rand_score(truth, [1, 1, 0, 0, 0, 0]), 4))
rng = np.random.default_rng(0)
print("random labels for 300 rows, 3 groups: ARI", round(adjusted_rand_score(np.repeat([0, 1, 2], 100), rng.integers(0, 3, 300)), 4))
```
```output
15 pairs | same in both 4 | apart in both 6 | Rand index 0.6667
expected by chance 2.80 | ARI = (4 - 2.80) / (6.5 - 2.80) = 0.3243
sklearn: 0.6667 0.3243 | names swapped: 0.3243
random labels for 300 rows, 3 groups: ARI -0.0007
```

**How to read it:** **1** = the same grouping, about **0** = no better than chance (random labels give −0.0007), **below 0** = worse than chance. DBSCAN noise (−1) counts as one more group. ARI **needs labels**, so it is a test tool, not something we can use on real unlabelled data. Now K-Means (Day 34) on our four shapes, with k = the true number of groups:

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from shape_tools import shapes

# simulations: no prediction is needed, so we draw each data set whole and use no split and no test rows
for name, (X, truth) in shapes().items():
    km = KMeans(len(set(truth)), n_init=10, random_state=0).fit(X)
    print(f"{name:13s} rows {len(X)}, true groups {len(set(truth))}, K-Means ARI {adjusted_rand_score(truth, km.labels_):6.3f}")
```
```output
blobs         rows 300, true groups 3, K-Means ARI  0.931
tilted blobs  rows 300, true groups 3, K-Means ARI  0.481
moons         rows 300, true groups 2, K-Means ARI  0.234
circles       rows 300, true groups 2, K-Means ARI -0.002
```

K-Means is fine on round blobs (0.931) and bad on the others, and **worst on the rings (about 0)**.

**Quick check 2:** A clustering gets ARI = 1.0 but uses the names 1, 2 for groups that the truth calls 0, 1. Is this a mistake?

**Interview answer:**
> "The adjusted Rand index compares two groupings by looking at pairs of rows: does each method put the pair together or apart? It is 1 for the same grouping, near 0 for random, and it ignores the cluster names. I use it when I have hidden labels to test a method."

---

## 3. Hierarchical clustering: a tree of merges

**Definition:** **agglomerative** (bottom-up) hierarchical clustering starts with **every row alone** and repeatedly **merges the two closest clusters**, until one cluster is left. The record of the merges is a tree, a **dendrogram**.

| Step | What happens | Who decides |
|---|---|---|
| 1 | every row is its own cluster | computer |
| 2 | find the two clusters with the smallest **distance between clusters** | the **linkage** you choose |
| 3 | merge them, and note the **height** (that distance) | computer |
| 4 | repeat 2 and 3 until one cluster is left; then **cut** the tree | you choose k, or a height |

**Distance between two clusters (linkage)** — you must choose it:

| Linkage | Distance between cluster A and cluster B | Tends to find | Careful |
|---|---|---|---|
| single | the **smallest** distance between a point of A and a point of B | long chains, curved shapes | **chaining**: a few points between two groups join them |
| complete | the **largest** distance | compact groups | one far point decides |
| average | the **mean** of all pair distances | in between | |
| ward | the merge that **raises J the least**: `n_A·n_B ÷ (n_A + n_B) · ‖μ_A − μ_B‖²` | round groups of similar size, like K-Means | the usual first choice; Euclidean distance only |

**By hand.** Five points on a line: **1, 2, 4, 9, 13**. Merge 1 and 2 first (distance 1) in every linkage. Next: {1, 2} and 4 are at distance **2** for single (|2 − 4|) and **3** for complete (|1 − 4|). The pair 9 and 13 is at 4. So single merges {1,2} + 4 at height 2, and complete at height 3. Then 9 + 13 merge at height 4. The last merge joins {1,2,4} and {9,13}: single uses |4 − 9| = **5**, complete uses |1 − 13| = **12**.

```python
import numpy as np
from scipy.cluster.hierarchy import linkage

x = np.array([[1.0], [2.0], [4.0], [9.0], [13.0]])           # five points on a line (made for practice)
for method in ["single", "complete", "ward"]:
    print(method)
    for a, b, height, size in linkage(x, method):
        print(f"  merge cluster {int(a)} and cluster {int(b)} at height {height:.3f} (new cluster of {int(size)} points)")
```
```output
single
  merge cluster 0 and cluster 1 at height 1.000 (new cluster of 2 points)
  merge cluster 2 and cluster 5 at height 2.000 (new cluster of 3 points)
  merge cluster 3 and cluster 4 at height 4.000 (new cluster of 2 points)
  merge cluster 6 and cluster 7 at height 5.000 (new cluster of 5 points)
complete
  merge cluster 0 and cluster 1 at height 1.000 (new cluster of 2 points)
  merge cluster 2 and cluster 5 at height 3.000 (new cluster of 3 points)
  merge cluster 3 and cluster 4 at height 4.000 (new cluster of 2 points)
  merge cluster 6 and cluster 7 at height 12.000 (new cluster of 5 points)
ward
  merge cluster 0 and cluster 1 at height 1.000 (new cluster of 2 points)
  merge cluster 2 and cluster 5 at height 2.887 (new cluster of 3 points)
  merge cluster 3 and cluster 4 at height 4.000 (new cluster of 2 points)
  merge cluster 6 and cluster 7 at height 13.426 (new cluster of 5 points)
```

The heights are the same as ours: single 1, 2, 4, 5 and complete 1, 3, 4, 12. (Ward: scipy writes the height as `√(2·ΔJ)`: 1.000, 2.887, 4.000, 13.426.)

**Reading a dendrogram.** The x axis holds the rows. The **height** of a bridge is the distance at which its two clusters merged. **Cut** with a horizontal line: the number of vertical lines it crosses is the number of clusters. A good cut sits in a **long gap** with no merges, like the elbow of Day 34.

![Two dendrograms: five points, and 36 training penguins](plots/dendrograms.png)

In the right picture, the last merge (height 13.5) is far above the one before it (5.85): the longest gap says **2 clusters** (Gentoo, and the rest). The next gap is short (5.85 down to 4.88), which means a weaker split, but a cut at about 5.4 gives **3 clusters** that follow the species. The letters at the bottom show the hidden species; we added them after the fit.

**Good and bad.** Good: no k in advance, a tree to look at, and many shapes with the right linkage. Bad: it needs all pair distances (**n² memory**, so no more than a few thousand rows), it has **no `predict` for new rows**, and a merge can never be undone. On the 239 training penguins, Ward gets ARI **0.924** against 0.810 for K-Means (section 7).

**Quick check 3:** Why does the single linkage merge {1,2} and 4 at a lower height (2) than complete linkage (3)?

**Interview answer:**
> "Hierarchical clustering starts with every row alone and keeps merging the two closest clusters, which gives a dendrogram. I cut it at a height or at k clusters. The linkage defines the distance between clusters: single can follow chains, complete and Ward give compact groups. It is slow for big data and cannot predict new rows."

---

## 4. DBSCAN: clusters are crowded regions

**A story.** From a plane at night you see **bright crowded areas** (towns) and **a few lonely lights** in the dark. A town can have any shape. The lonely lights are not part of any town.

**Definitions** (two settings, **ε** = a distance and **minPts** = a number of points):
- The **ε-neighbourhood** of a point = all points within distance ε of it (itself included).
- A **core point** has **at least minPts** points in its ε-neighbourhood: it sits in a crowd.
- A **border point** is not core, but lies in the neighbourhood of a core point: it is at the edge of a crowd.
- **Noise** is every other point.

A **cluster** is a set of core points that are linked through their neighbourhoods, plus their border points.

| Step | What happens |
|---|---|
| 1 | for every point, find its ε-neighbourhood, and mark the **core** points |
| 2 | take an unused core point: start a **new cluster** |
| 3 | add its neighbours. Every new **core** point adds its own neighbours too. Border points join, but spread nothing |
| 4 | repeat from step 2. The points that no cluster reached are **noise** (label −1) |

**By hand.** Ten points on a line, ε = 1.0, minPts = 3 (the point counts itself):

```python
import numpy as np
from sklearn.cluster import DBSCAN

x = np.array([1, 1.5, 2, 3, 3.8, 9, 10, 10.4, 11, 20]).reshape(-1, 1)   # ten points on a line (made for practice)
eps, min_pts = 1.0, 3
near = (np.abs(x - x.T) <= eps).sum(axis=1)                              # points within eps, the point itself included
core = near >= min_pts
model = DBSCAN(eps=eps, min_samples=min_pts).fit(x)
for value, count, is_core, label in zip(x.ravel(), near, core, model.labels_):
    kind = "core" if is_core else ("border" if label != -1 else "noise")
    print(f"point {value:5.1f}: {count} points within {eps} -> {kind:6s} cluster {label}")
```
```output
point   1.0: 3 points within 1.0 -> core   cluster 0
point   1.5: 3 points within 1.0 -> core   cluster 0
point   2.0: 4 points within 1.0 -> core   cluster 0
point   3.0: 3 points within 1.0 -> core   cluster 0
point   3.8: 2 points within 1.0 -> border cluster 0
point   9.0: 2 points within 1.0 -> border cluster 1
point  10.0: 4 points within 1.0 -> core   cluster 1
point  10.4: 3 points within 1.0 -> core   cluster 1
point  11.0: 3 points within 1.0 -> core   cluster 1
point  20.0: 1 points within 1.0 -> noise  cluster -1
```

The points 1, 1.5, 2 and 3 are core (they have 3 or 4 points within 1.0). **3.8** is a **border** point: only 2 points, but it is within 1.0 of the core point 3. The same for **9.0**, which reaches the core point 10 at exactly 1.0. **20.0** is **noise**. The two crowds are separate clusters (0 and 1).

**From scratch,** on the moons, next to scikit-learn. **How do we choose ε without labels?** First look at the **k-distance** of every point: the distance to its (minPts − 1)-th nearest other point. A point is core exactly when this distance is at most ε. We sort them (left picture below). A classical rule takes the **knee** of the curve. A second rule, used here, runs DBSCAN for many ε values and takes the **middle of the longest plateau** where the number of clusters stays the same and is at least 2 (right picture). Both are in `shape_tools.py`.

```python
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from shape_tools import plateau_eps


def my_dbscan(X, eps, min_pts):
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    near = [np.flatnonzero(d[i] <= eps) for i in range(len(X))]          # the eps-neighbourhood of every row (itself included)
    core = np.array([len(n) >= min_pts for n in near])
    labels = np.full(len(X), -1)                                          # -1 means noise
    cluster = 0
    for i in range(len(X)):
        if labels[i] != -1 or not core[i]:
            continue
        labels[i] = cluster                                               # a new cluster starts at an unused core point
        stack = [i]
        while stack:
            j = stack.pop()
            if not core[j]:
                continue                                                  # a border point joins the cluster but does not spread it
            for m in near[j]:
                if labels[m] == -1:
                    labels[m] = cluster
                    stack.append(m)
        cluster += 1
    return labels, core


X, truth = make_moons(300, noise=0.07, random_state=0)                    # a simulation
eps = plateau_eps(X, 5)
mine, core = my_dbscan(X, eps, 5)
theirs = DBSCAN(eps=eps, min_samples=5).fit(X)
print(f"epsilon from the plateau of the cluster count: {eps:.3f}")
print(f"mine: {len(set(mine) - {-1})} clusters, {(mine == -1).sum()} noise, {core.sum()} core points | sklearn: {len(set(theirs.labels_) - {-1})} clusters, {(theirs.labels_ == -1).sum()} noise")
print("same labels:", np.array_equal(mine, theirs.labels_), "| ARI of mine with the moons:", round(adjusted_rand_score(truth, mine), 3))
```
```output
epsilon from the plateau of the cluster count: 0.183
mine: 2 clusters, 1 noise, 297 core points | sklearn: 2 clusters, 1 noise
same labels: True | ARI of mine with the moons: 0.993
```

![The k-distance curve of the two rings, and the number of clusters for each epsilon](plots/k_distance.png)

**ε matters a lot.** On the rings (the labels are only printed to show how much):

```python
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_circles
from sklearn.metrics import adjusted_rand_score
from shape_tools import knee_eps, plateau_eps

X, truth = make_circles(300, noise=0.05, factor=0.4, random_state=0)       # a simulation: two rings
print(f"knee of the k-distance curve: {knee_eps(X, 5):.3f} | middle of the plateau: {plateau_eps(X, 5):.3f}")
print("eps    clusters  noise  ARI (the labels only show how much eps matters)")
for eps in [0.08, knee_eps(X, 5), 0.20, plateau_eps(X, 5), 0.40]:
    labels = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    print(f"{eps:.3f}  {len(set(labels) - {-1}):7d}  {(labels == -1).sum():5d}  {adjusted_rand_score(truth, labels):6.3f}")
```
```output
knee of the k-distance curve: 0.136 | middle of the plateau: 0.265
eps    clusters  noise  ARI (the labels only show how much eps matters)
0.080       11    119   0.379
0.136       11      6   0.569
0.200        2      0   1.000
0.265        2      0   1.000
0.400        1      0   0.000
```

A tiny ε (0.08) makes 11 clusters and 119 noise points. The knee (0.136) is **too small** here: 11 clusters. From 0.2 to 0.265 the answer is perfect, and at 0.4 the two rings join into one. The plateau rule picked 0.265 without labels. **Scale the columns first** (distance!), and take minPts at least `columns + 1` (often 2 × columns).

**Does it find strays?** We add 20 random points to the moons (made for practice) and see which ones DBSCAN flags:

```python
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from shape_tools import plateau_eps

X, truth = make_moons(300, noise=0.07, random_state=0)                    # a simulation
rng = np.random.default_rng(5)
injected = np.column_stack([rng.uniform(-1.5, 2.5, 20), rng.uniform(-1.0, 1.5, 20)])   # 20 random points, made for practice
A = np.vstack([X, injected])
is_injected = np.r_[np.zeros(300, bool), np.ones(20, bool)]
eps = plateau_eps(A, 5)
labels = DBSCAN(eps=eps, min_samples=5).fit_predict(A)
noise = labels == -1
print(f"epsilon {eps:.3f} | DBSCAN found {len(set(labels) - {-1})} clusters and {noise.sum()} noise points")
print(f"injected points flagged: {(noise & is_injected).sum()} of 20 | real moon points flagged: {(noise & ~is_injected).sum()} of 300")
```
```output
epsilon 0.181 | DBSCAN found 2 clusters and 13 noise points
injected points flagged: 12 of 20 | real moon points flagged: 1 of 300
```

It flags **12 of the 20** injected points and only **1 of 300** real points. The other 8 landed right next to a moon (within 0.14 of a real point): 7 of them are core points and 1 is a border point, so by density they are not strays. This is the idea behind Day 39.

**Good choice:** curved shapes, strays that you want to find, and no need to give k. **Bad choice:** clusters of **different density** (one ε for all), clusters that **touch** with no gap (section 6), and many columns (distances all look alike, Day 23). It has no `predict` for new rows.

**Quick check 4:** In the ten-point example, we raise ε from 1 to 10 and keep minPts = 3. Is the point 20.0 still noise?

**Interview answer:**
> "DBSCAN calls a point core if at least minPts points lie within ε of it, and it grows clusters through core points. Points that no cluster reaches are noise. I choose it over K-Means when clusters are curved, when I want strays marked, and when I do not know k. It fails when densities differ or clusters touch."

---

## 5. Gaussian mixtures and the EM algorithm

**The idea.** Many real clusters look like a **bell-shaped cloud**: dense in the middle, thinner at the edges. A **Gaussian mixture model (GMM)** says that the data come from **k such clouds**, and each row came from one of them. We do not know which one, so we give a **probability** for each (**soft** assignment).

**New maths: the Gaussian density.** In one column, with mean μ and standard deviation σ:

```text
N(x | μ, σ²) = 1 ÷ √(2πσ²) · exp( −(x − μ)² ÷ (2σ²) )          a bell curve of width σ, centred at μ
p(x) = Σ over components k  of  π_k · N(x | μ_k, Σ_k)            π_k = the share of component k (they add up to 1)
                                                                   (the first Σ is a sum; Σ_k is the covariance matrix of component k)
```

In many columns, `Σ_k` is the **covariance matrix** of Day 24: it holds the spread **and the tilt** of the cloud.

**The EM algorithm** (expectation – maximisation) fits π, μ and Σ. It is Lloyd's idea with **soft** steps:

| Step | What it computes |
|---|---|
| start | choose π, μ, σ (for example from the data range) |
| **E-step** (expectation) | the **responsibility** of each component for each row: `r_ik = π_k N(x_i ∣ μ_k, σ_k²) ÷ Σ_j π_j N(x_i ∣ μ_j, σ_j²)` |
| **M-step** (maximisation) | new values with the rows weighted by `r_ik`: `μ_k = Σ r_ik x_i ÷ Σ r_ik`, `σ_k² = Σ r_ik (x_i − μ_k)² ÷ Σ r_ik`, `π_k = Σ r_ik ÷ n` |
| repeat | until the log-likelihood `Σ ln p(x_i)` stops growing |

EM **never lowers** the log-likelihood, but it can stop at a **local** maximum, so the start matters (`n_init`), as in K-Means.

**By hand.** Five points: 0, 1, 2.5, 4, 5. Start: μ = 1 and 4, σ = 1 for both, π = 0.5. The point 2.5 is exactly in the middle, so both components give it the same density: **r = 0.5**. For the point 1, the densities are in the ratio `exp(0) : exp(−4.5)`, so `r = 1 ÷ (1 + 0.0111) = 0.989`. The M-step: `μ_1 = (0·0.9994 + 1·0.989 + 2.5·0.5 + 4·0.011 + 5·0.0006) ÷ 2.5 = 0.914`.

```python
import numpy as np

x = np.array([0.0, 1.0, 2.5, 4.0, 5.0])               # five points on a line (made for practice)
mu, sigma, pi = np.array([1.0, 4.0]), np.array([1.0, 1.0]), np.array([0.5, 0.5])
density = np.exp(-(x[:, None] - mu) ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))   # N(x | mu_k, sigma_k)
resp = pi * density / (pi * density).sum(axis=1, keepdims=True)                          # E-step: responsibilities
print("responsibility of component 1:", resp[:, 0].round(4).tolist())
weight = resp.sum(axis=0)                                                                # M-step: weighted means and spreads
mu_new = (resp * x[:, None]).sum(axis=0) / weight
sigma_new = np.sqrt((resp * (x[:, None] - mu_new) ** 2).sum(axis=0) / weight)
print("weights:", weight.round(3).tolist(), "| new pi:", (weight / len(x)).round(3).tolist())
print("new means:", mu_new.round(4).tolist(), "| new sigmas:", sigma_new.round(4).tolist())
```
```output
responsibility of component 1: [0.9994, 0.989, 0.5, 0.011, 0.0006]
weights: [2.5, 2.5] | new pi: [0.5, 0.5]
new means: [0.9143, 4.0857] | new sigmas: [0.941, 0.941]
```

The middle point is **shared** between the two components: this is soft assignment. **From scratch** on 400 simulated points from two bells, next to scikit-learn:

```python
import numpy as np
from sklearn.mixture import GaussianMixture

rng = np.random.default_rng(0)                          # a simulation: two bell-shaped groups on a line
x = np.r_[rng.normal(0, 1.0, 240), rng.normal(4, 1.5, 160)]
mu, var, pi = np.array([x.min(), x.max()]), np.array([1.0, 1.0]), np.array([0.5, 0.5])
log_likelihood = []
for step in range(200):
    density = np.exp(-(x[:, None] - mu) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)
    total = (pi * density).sum(axis=1)
    resp = pi * density / total[:, None]                                       # E-step
    log_likelihood.append(np.log(total).sum())
    weight = resp.sum(axis=0)                                                  # M-step
    mu = (resp * x[:, None]).sum(axis=0) / weight
    var = (resp * (x[:, None] - mu) ** 2).sum(axis=0) / weight
    pi = weight / len(x)
    if step > 0 and log_likelihood[-1] - log_likelihood[-2] < 1e-9:
        break
print("steps:", len(log_likelihood), "| the log-likelihood never falls:", bool(np.all(np.diff(log_likelihood) >= -1e-9)))
print("mine:    pi", pi.round(3).tolist(), "mu", mu.round(3).tolist(), "sigma", np.sqrt(var).round(3).tolist())
g = GaussianMixture(2, tol=1e-9, max_iter=500, means_init=[[x.min()], [x.max()]], random_state=0).fit(x.reshape(-1, 1))
print("sklearn: pi", g.weights_.round(3).tolist(), "mu", g.means_.ravel().round(3).tolist(), "sigma", np.sqrt(g.covariances_.ravel()).round(3).tolist())
```
```output
steps: 142 | the log-likelihood never falls: True
mine:    pi [0.549, 0.451] mu [-0.128, 3.593] sigma [0.984, 1.645]
sklearn: pi [0.549, 0.451] mu [-0.128, 3.593] sigma [0.984, 1.645]
```

My EM and `GaussianMixture` find the same weights, means and spreads, and the log-likelihood never fell.

**In many columns** the shape of each component is set by `covariance_type`:

| `covariance_type` | The cloud of each component | Parameters |
|---|---|---|
| `spherical` | a round ball, with its own size | fewest |
| `diag` | an ellipse along the axes | few |
| `tied` | all components share one tilted ellipse | medium |
| `full` | its **own tilted ellipse** | most |

K-Means behaves like a GMM with **round, equal** clouds and **hard** (0 or 1) labels. The `full` type can follow tilted clusters (the picture draws the ellipse of each component; its axes are the eigenvectors of Σ, Day 36).

![K-Means and a full Gaussian mixture on the tilted blobs](plots/gmm_ellipses.png)

**Choosing k for a mixture: BIC.** `BIC = ln(n) · (number of parameters) − 2 · ln L`, where L is the maximum likelihood. **Lower is better**: a better fit raises L, and more parameters are punished. Like the silhouette, it is a hint and not a verdict.

**Quick check 5:** A row has responsibilities 0.5 and 0.5 for two components. What does `GaussianMixture.predict` return, and what does `predict_proba` return?

**Interview answer:**
> "A Gaussian mixture models the data as a sum of bell-shaped clouds and gives each row a probability for each cloud: soft clustering. EM fits it: the E-step computes how responsible each cloud is for each row, and the M-step recomputes each cloud from the rows, weighted by those responsibilities. It never lowers the likelihood, and it can stop at a local maximum."

---

## 6. Compare: five methods on four shapes

For each method we give the true number of groups (DBSCAN gets ε from the plateau rule instead). We print the ARI, and the **silhouette** of the result in brackets (for DBSCAN, without the noise points, and "n/a" when there is only one cluster). The last column shows the ε and the number of noise points.

```python
import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from shape_tools import plateau_eps, shapes

print("ARI with the true groups (silhouette of the result in brackets), k = the true number of groups")
print(f"{'data':13s} {'K-Means':>14s} {'Ward':>14s} {'single':>14s} {'DBSCAN':>14s} {'GMM full':>14s}  DBSCAN: eps, noise")
for name, (X, truth) in shapes().items():
    k, eps = len(set(truth)), plateau_eps(X, 5)
    found = [KMeans(k, n_init=10, random_state=0).fit_predict(X),
             AgglomerativeClustering(k, linkage="ward").fit_predict(X),
             AgglomerativeClustering(k, linkage="single").fit_predict(X),
             DBSCAN(eps=eps, min_samples=5).fit_predict(X),
             GaussianMixture(k, covariance_type="full", n_init=5, random_state=0).fit(X).predict(X)]
    cells = []
    for labels in found:
        kept = labels != -1                                  # DBSCAN noise has no cluster: leave it out of the silhouette
        sil = f"{silhouette_score(X[kept], labels[kept]):5.2f}" if len(set(labels[kept])) > 1 else "  n/a"     # one cluster has no silhouette
        cells.append(f"{adjusted_rand_score(truth, labels):6.3f} ({sil})")
    print(f"{name:13s} " + " ".join(f"{c:>14s}" for c in cells) + f"  {eps:.2f}, {(found[3] == -1).sum()}")
```
```output
ARI with the true groups (silhouette of the result in brackets), k = the true number of groups
data                 K-Means           Ward         single         DBSCAN       GMM full  DBSCAN: eps, noise
blobs          0.931 ( 0.63)  0.931 ( 0.63)  0.554 ( 0.34)  0.552 ( 0.47)  0.931 ( 0.63)  0.99, 3
tilted blobs   0.481 ( 0.49)  0.620 ( 0.45) -0.000 ( 0.26)  0.000 (  n/a)  0.818 ( 0.40)  0.70, 7
moons          0.234 ( 0.49)  0.399 ( 0.44)  1.000 ( 0.33)  0.993 ( 0.33)  0.470 ( 0.47)  0.18, 1
circles       -0.002 ( 0.33) -0.002 ( 0.30)  1.000 ( 0.15)  1.000 ( 0.15) -0.001 ( 0.33)  0.26, 0
```

![Five methods on four shapes](plots/compare_grid.png)

- **Blobs:** K-Means, Ward and GMM agree (0.931). Single linkage (0.554) puts one stray point in a cluster of its own and merges two blobs. DBSCAN (0.552) merges the two blobs that **touch**.
- **Tilted blobs:** the **GMM** is the best (0.818): it has a tilted ellipse for each cluster. K-Means cuts across the clouds (0.481), and Ward is in between (0.620). Single linkage and DBSCAN see one big crowd: there is **no gap**, so ARI is 0.
- **Moons:** single linkage (1.000) and **DBSCAN** (0.993, one noise point) follow the curve. K-Means (0.234), Ward and GMM cut it with straight lines or ellipses.
- **Rings:** only single linkage and DBSCAN (both 1.000) succeed. No method that uses centres can.
- **The silhouette is not a judge here.** On the rings the perfect answer has the **lowest** silhouette (0.15) and the wrong K-Means answer a higher one (0.33). It rewards round, separated clouds.

**Quick check 6:** Two clusters touch, with no empty gap between them. Which of the five methods can still work?

**Interview answer:**
> "I look at the scatter plot. Round blobs: K-Means or Ward. Tilted ellipses: a Gaussian mixture. Curves or rings with gaps and strays: DBSCAN. When groups touch, density methods fail, and I use K-Means or a mixture. I would not trust the silhouette on curved clusters."

---

## 7. Real data: the improve ladder on penguins

The 239 training penguins (4 scaled columns, the species is hidden). ARI on the training rows, and on the 51 validation rows where the model has a `predict`.

```python
import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from shape_tools import PENGUIN_COLS, plateau_eps, penguins_split

train, val = penguins_split()
scaler = StandardScaler().fit(train[PENGUIN_COLS].values)                 # fitted on the training rows only
X, V = scaler.transform(train[PENGUIN_COLS].values), scaler.transform(val[PENGUIN_COLS].values)
ari = lambda labels, table: round(adjusted_rand_score(table.species, labels), 3)      # the species is used only here, to measure
print(len(train), "training penguins,", len(val), "validation penguins. Model: ARI on training rows, ARI on validation rows")
km = KMeans(3, n_init=10, random_state=0).fit(X)
print("V1 K-Means, k = 3          ", ari(km.labels_, train), ari(km.predict(V), val))
print("V2 Ward, k = 3             ", ari(AgglomerativeClustering(3).fit_predict(X), train), "(no predict method)")
eps = plateau_eps(X, 8)
db = DBSCAN(eps=eps, min_samples=8).fit(X)
print(f"V3 DBSCAN, eps {eps:.2f}, min 8   ", ari(db.labels_, train), f"({len(set(db.labels_) - {-1})} clusters, {(db.labels_ == -1).sum()} noise)")
for cov in ["spherical", "full"]:
    gm = GaussianMixture(3, covariance_type=cov, n_init=10, random_state=0).fit(X)
    print(f"{'V4' if cov == 'spherical' else 'V5'} GMM, k = 3, {cov:9s}   ", ari(gm.predict(X), train), ari(gm.predict(V), val))
print("BIC of the full GMM for k = 1..5 (lower is better):", [round(GaussianMixture(k, covariance_type="full", n_init=10, random_state=0).fit(X).bic(X)) for k in range(1, 6)])
```
```output
239 training penguins, 51 validation penguins. Model: ARI on training rows, ARI on validation rows
V1 K-Means, k = 3           0.81 0.791
V2 Ward, k = 3              0.924 (no predict method)
V3 DBSCAN, eps 1.17, min 8    0.663 (2 clusters, 1 noise)
V4 GMM, k = 3, spherical    0.501 0.59
V5 GMM, k = 3, full         0.945 1.0
BIC of the full GMM for k = 1..5 (lower is better): [2195, 1823, 1826, 1868, 1883]
```

| Version | What changed | What we learn |
|---|---|---|
| V1 | K-Means, k = 3 | 0.810 (validation 0.791): the baseline |
| V2 | Ward, k = 3 | 0.924: **better**. The groups are not exactly round |
| V3 | DBSCAN (ε from the plateau) | 0.663: **worse**. Adelie and Chinstrap penguins **touch**, so it sees 2 clusters (Gentoo, and the rest) |
| V4 | GMM, `spherical` | 0.501 (0.590): worse than K-Means (see below) |
| V5 | GMM, `full` | **0.945** (validation **1.000**): the best. The groups are **tilted** ellipses |

The BIC of the full mixture for k = 1 to 5 is 2195, 1823, 1826, 1868, 1883: it prefers **2 or 3** (a gap of 3 is small), as the silhouette did on Day 34 (`dataset_practice.md`, lesson 2). The validation ARI of 1.000 is for only 51 rows: one wrong row would lower it, so do not over-trust it. **Pick by the data shape, and not by the fashion of the method.**

**Soft labels and error analysis.** We look at the probabilities of the `full` mixture:

```python
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from shape_tools import PENGUIN_COLS, penguins_split

train, val = penguins_split()
scaler = StandardScaler().fit(train[PENGUIN_COLS].values)
X, V = scaler.transform(train[PENGUIN_COLS].values), scaler.transform(val[PENGUIN_COLS].values)
gm = GaussianMixture(3, covariance_type="full", n_init=10, random_state=0).fit(X)
prob = gm.predict_proba(X)                                   # soft assignment: each row sums to 1
sure = prob.max(axis=1)
print("training penguins whose best component has a probability below 0.9:", int((sure < 0.9).sum()), "of", len(X),
      "| validation:", int((gm.predict_proba(V).max(axis=1) < 0.9).sum()), "of", len(V))
print(pd.crosstab(train.species, gm.predict(X), rownames=["hidden species"], colnames=["component"]).to_string())
order = np.argsort(sure)[:4]
table = pd.DataFrame(prob[order].round(2), columns=["p(comp 0)", "p(comp 1)", "p(comp 2)"])
table.insert(0, "hidden species", train.species.values[order])
print(table.to_string())
```
```output
training penguins whose best component has a probability below 0.9: 10 of 239 | validation: 4 of 51
component        0   1   2
hidden species
Adelie           3   0  95
Chinstrap       48   0   2
Gentoo           0  91   0
  hidden species  p(comp 0)  p(comp 1)  p(comp 2)
0      Chinstrap       0.45        0.0       0.55
1         Adelie       0.58        0.0       0.42
2      Chinstrap       0.64        0.0       0.36
3      Chinstrap       0.74        0.0       0.26
```

**10 of 239** training penguins (and 4 of 51 validation penguins) have no component with a probability of 0.9 or more. The four least certain are Chinstrap and Adelie penguins, exactly the two species that touch. A hard method would hide that doubt. The `spherical` mixture (V4) is worse because it uses its three components to split the **Gentoo penguins by sex** (males are bigger) and merges Adelie with Chinstrap: a clustering can find a real structure that is **not** the one you hold a label for (`dataset_practice.md`, lesson 5).

**Quick check 7:** Why can we compute the validation ARI of K-Means and the GMM, but not of Ward?

**Interview answer:**
> "I compare methods with a stable measure on the training rows and check on validation rows, using the labels only to measure. On the penguins, K-Means gave 0.81, a full Gaussian mixture 0.95, because the species are tilted ellipses. DBSCAN failed because two species touch. I also check the probabilities to find uncertain rows."

---

## 8. Which method? Libraries, mistakes and summary

| You see in the scatter plot | First try | Why |
|---|---|---|
| round blobs, similar size | K-Means (big data) or Ward (small) | fast, simple |
| tilted or stretched clouds that overlap | Gaussian mixture, `full` | tilt, soft probabilities |
| curved shapes or rings, a gap between groups, strays | DBSCAN | follows density, marks noise |
| small data, you want to see the tree | Ward + dendrogram | no k in advance |
| groups touch, no gap | K-Means or a mixture | density has nothing to follow |
| groups of very different density | DBSCAN struggles | (HDBSCAN is an extension for this; not today) |

| Tool | What it does | Careful |
|---|---|---|
| `AgglomerativeClustering(n_clusters, linkage)` | hierarchical clustering with a fixed k | no `predict`; `ward` needs Euclidean distance |
| `scipy.cluster.hierarchy`: `linkage`, `dendrogram`, `fcluster` | the merge table, the picture, the cut | n² memory |
| `DBSCAN(eps, min_samples)` | density clusters; `labels_ == -1` is noise | scale first; no `predict`; one ε for all |
| `GaussianMixture(n_components, covariance_type, n_init)` | soft clusters; `predict_proba`, `bic`, `score` | `full` has many parameters: needs many rows |
| `adjusted_rand_score`, `silhouette_score` | measures | ARI needs labels; the silhouette likes round clusters |

**Common mistakes:** tuning ε with the labels · DBSCAN without scaling · trusting the silhouette on curved clusters · `covariance_type="full"` on very few rows · cutting a dendrogram without looking at the gaps · treating soft probabilities as certainty.

| Idea | One line |
|---|---|
| ARI | agreement of pairs, adjusted for chance; 1 = same, 0 = random |
| Hierarchical | merge the two closest clusters again and again; cut the dendrogram |
| Linkage | single (chains), complete (compact), average, Ward (least rise of J) |
| DBSCAN | core points have ≥ minPts within ε; clusters grow through core points; the rest is noise |
| Choosing ε | k-distance knee, or the plateau of the cluster count (no labels) |
| GMM | `p(x) = Σ π_k N(x ∣ μ_k, Σ_k)`; soft labels; BIC to choose k |
| EM | E-step: responsibilities; M-step: weighted means; the likelihood never falls |

**Done when:** you can run the five methods on a scatter plot of unknown shape, say which one fits, and explain why K-Means fails on the rings, DBSCAN fails on touching blobs, and a mixture wins on tilted blobs.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
