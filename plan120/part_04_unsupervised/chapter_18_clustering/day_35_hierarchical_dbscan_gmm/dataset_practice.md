# Day 35 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The code imports [shape_tools.py](shape_tools.py).

| Dataset | One row is... | From |
|---|---|---|
| `penguins.csv` | one penguin | Palmer Penguins, CC0 |
| `wholesale_customers.csv` | one business customer (yearly spending on 6 kinds of goods) | UCI, CC BY 4.0 |

The labels (`species`, `sex`, `Channel`) are **hidden** while fitting. We use them only afterwards, to look at a result. We use the Day 1 split, scalers and models are fitted on the training rows, and **no test rows are used**.

---

## Lesson 1 — Which linkage? (penguins)
**Predict:** Ward, single, complete and average linkage all cut the 239 training penguins into 3 clusters. Which gets the highest ARI with the hidden species, and which makes a cluster of one penguin?

```python
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from shape_tools import PENGUIN_COLS, penguins_split

train, val = penguins_split()
X = StandardScaler().fit_transform(train[PENGUIN_COLS].values)
for linkage in ["single", "complete", "average", "ward"]:
    labels = AgglomerativeClustering(3, linkage=linkage).fit_predict(X)
    sizes = sorted(np.bincount(labels).tolist(), reverse=True)
    print(f"{linkage:9s} ARI with the hidden species {adjusted_rand_score(train.species, labels):.3f} | cluster sizes {sizes}")
```

<details><summary>Check after you try</summary>

**Ward** is best (**0.924**, sizes 99, 91 and 49). **Single** and **average** (both 0.663) make a cluster of **1 penguin**: they split off one far-away penguin and leave two big clusters (147 and 91). This is **chaining** and the outlier effect. **Complete** (0.531) makes three compact groups of the wrong sizes. Ward looks for round groups of similar spread, and the species are close to that.
</details>

---

## Lesson 2 — Where to cut the tree? (penguins)
**Predict:** the Ward tree of the 239 training penguins has 238 merges. Look at the heights of the last few merges. How many clusters does the largest gap suggest?

```python
import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.preprocessing import StandardScaler
from shape_tools import PENGUIN_COLS, penguins_split

train, val = penguins_split()
X = StandardScaler().fit_transform(train[PENGUIN_COLS].values)
heights = linkage(X, "ward")[:, 2]
print("heights of the last 7 merges:", heights[-7:].round(2).tolist())
for clusters in range(2, 6):
    print(f"cutting into {clusters} clusters means a cut between {heights[-clusters]:.2f} and {heights[-clusters + 1]:.2f}: a gap of {heights[-clusters + 1] - heights[-clusters]:.2f}")
```

<details><summary>Check after you try</summary>

The largest gap (**17.62**) is between the last two merges (15.86 and 33.49): it suggests **2 clusters** (Gentoo against the rest). The next gap, 4.84, suggests **3** (the species). The gaps for 4 and 5 clusters are about 2, so no more groups are natural. A dendrogram gives you a choice and a measure of how clear it is. The gap rule is a hint, like the elbow.
</details>

---

## Lesson 3 — Does DBSCAN find the customer segments? (customers)
**Predict:** on the log-scaled customers of Day 34, will DBSCAN find the two segments, or something else? (minPts = 10.)

```python
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from shape_tools import plateau_eps

data = pd.read_csv("datasets/wholesale_customers.csv")
order = np.random.default_rng(42).permutation(len(data))
train = data.iloc[order[:int(0.70 * len(data))]].reset_index(drop=True)          # the Day 1 split: 308 training customers
spending = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
X = StandardScaler().fit_transform(np.log1p(train[spending].values))
eps = plateau_eps(X, 10)                                                          # no plateau with 2 clusters: this is the knee
labels = DBSCAN(eps=eps, min_samples=10).fit_predict(X)
print(f"eps {eps:.2f} | clusters: {len(set(labels) - {-1})} | noise customers: {(labels == -1).sum()} of {len(labels)}")
print("median spending, noise customers against the others:")
print(pd.DataFrame({"noise": train.loc[labels == -1, spending].median(), "others": train.loc[labels != -1, spending].median()}).T.to_string())
```

<details><summary>Check after you try</summary>

It finds **one** big cluster and **21 noise customers**. The customers form one cloud without a gap (the silhouette on Day 34 was only 0.28), so density has no gap to follow. But the **noise** list is useful: these 21 customers spend very differently from the rest (their median fresh-food spending is 964 against 8861, and their delicatessen spending is 132 against 993). DBSCAN is a poor segmenter here, and a good **stray finder**. This is the idea of Day 39.
</details>

---

## Lesson 4 — Which covariance type? (penguins)
**Predict:** a mixture with `full` covariance has the most parameters. Will the BIC choose it? Which type gets the best BIC?

```python
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from shape_tools import PENGUIN_COLS, penguins_split

train, val = penguins_split()
scaler = StandardScaler().fit(train[PENGUIN_COLS].values)
X, V = scaler.transform(train[PENGUIN_COLS].values), scaler.transform(val[PENGUIN_COLS].values)
print("covariance_type  BIC (lower is better)  ARI train  ARI validation")
for covariance in ["spherical", "diag", "tied", "full"]:
    gm = GaussianMixture(3, covariance_type=covariance, n_init=10, random_state=0).fit(X)
    print(f"{covariance:15s}  {gm.bic(X):12.1f}  {adjusted_rand_score(train.species, gm.predict(X)):13.3f}  {adjusted_rand_score(val.species, gm.predict(V)):9.3f}")
```

<details><summary>Check after you try</summary>

The best (lowest) BIC is **tied** (1791.9), not full (1825.6). With `tied`, the three species share **one** tilted shape, which has far fewer parameters, and the fit is almost as good: ARI 0.924 against 0.945. The BIC punishes the extra parameters of `full`. Both get ARI 1.000 on the 51 validation rows. The `spherical` and `diag` types have a much worse BIC and ARI (0.501): the clusters are tilted, and these types cannot tilt.
</details>

---

## Lesson 5 — What did the spherical mixture find? (penguins)
**Predict:** the `spherical` mixture got ARI 0.501 for the species. What kind of groups did it find instead?

```python
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from shape_tools import PENGUIN_COLS, penguins_split

train, val = penguins_split()
X = StandardScaler().fit_transform(train[PENGUIN_COLS].values)
sex = train.sex.fillna("unknown")                           # the sex column is hidden too: we use it only to look at the result
for covariance in ["spherical", "full"]:
    labels = GaussianMixture(3, covariance_type=covariance, n_init=10, random_state=0).fit_predict(X)
    print(f"covariance_type = {covariance}")
    print(pd.crosstab([train.species, sex], labels, rownames=["species", "sex"], colnames=["component"]).to_string())
```

<details><summary>Check after you try</summary>

With `spherical` covariance, component 1 holds **all** 98 Adelie and all 50 Chinstrap penguins (148 in all) and no Gentoo. The 91 Gentoo penguins are split by **sex**: component 0 holds 45 females, 4 males and 4 of unknown sex, and component 2 holds 37 males and 1 female. Male penguins are bigger, so inside the Gentoo species the two sexes make two groups that are separated more than Adelie and Chinstrap. The method found a **real** structure (the sex), just not the one we hold a label for. With `full` covariance the three components follow the species. A cluster is not always the label you expect.
</details>

---

## Lesson 6 — EM and its start (penguins)
**Predict:** we run a `full` mixture eight times, one start each (`n_init=1`, random start rows). Will all runs reach the same log-likelihood?

```python
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from shape_tools import PENGUIN_COLS, penguins_split

train, val = penguins_split()
X = StandardScaler().fit_transform(train[PENGUIN_COLS].values)
print("seed  total log-likelihood  ARI with the hidden species")
for seed in range(8):
    gm = GaussianMixture(3, covariance_type="full", n_init=1, init_params="random_from_data", max_iter=500, tol=1e-6, random_state=seed).fit(X)
    print(f"{seed:4d}  {gm.score(X) * len(X):18.1f}  {adjusted_rand_score(train.species, gm.predict(X)):10.3f}")
```

<details><summary>Check after you try</summary>

**No.** Four runs reach −792.2 (ARI 0.956), three stop at −801.8 (ARI 0.693) and one at −814.6 (ARI 0.621): EM stops at a **local maximum**, and the start decides which one. A higher log-likelihood is a better fit, and here also a better match with the species. So we use `n_init` (several starts) and keep the best, as in K-Means. (The lesson's `n_init=10` run with the k-means start stops at −792.3 with ARI 0.945: a nearly equal maximum.)
</details>

---

## Final task: choose the method (three scatter plots)
A colleague shows three scatter plots and asks which clustering to use.
- **A:** two long, diagonal clouds that overlap a little. Every point should get a probability.
- **B:** delivery points in a **ring** around a depot, plus a few far-away points that are mistakes.
- **C:** 300 customers, three round groups of about the same size, and the manager wants a fast method that can label new customers.

For each one, write 2 sentences: the method you choose, and the one setting you must choose or tune (and how, without labels). Put your answer in [results_log.md](results_log.md).
