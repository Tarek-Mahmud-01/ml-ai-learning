# Day 34 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The code imports [cluster_tools.py](cluster_tools.py).

| Dataset | One row is... | From |
|---|---|---|
| `wholesale_customers.csv` | one business customer of a wholesale distributor (yearly spending on 6 kinds of goods) | UCI, CC BY 4.0 |
| `penguins.csv` | one penguin | Palmer Penguins, CC0 |
| six points, simulated moons | **made for practice** | written in the code |

The labels (`Channel`, `Region`, `species`) are **hidden** while fitting. We use them only afterwards, to measure. We use the Day 1 split: the validation rows check, and **no test rows are used**.

---

## Lesson 1 — Lloyd with another start (six points)
**Predict:** with the start rows A and D (instead of A and B), how many passes does Lloyd need, and does it end at the same J?

```python
import numpy as np

X = np.array([[1, 1], [2, 1], [1, 3], [6, 5], [7, 7], [8, 6]], dtype=float)   # the six points of lesson section 3
for start in [[0, 1], [0, 3]]:                                               # two different pairs of start rows
    centres = X[start].copy()
    previous = None
    for step in range(1, 8):
        d2 = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)
        if previous is not None and np.array_equal(labels, previous):
            break
        centres = np.array([X[labels == j].mean(axis=0) for j in range(2)])
        print(f"start rows {start} pass {step}: labels {labels.tolist()}, J after step 2 = {((X - centres[labels]) ** 2).sum():.3f}")
        previous = labels
```

<details><summary>Check after you try</summary>

From A and B (rows 0 and 1) it needs **two** passes that change something and ends at **J = 7.333**. From A and D (rows 0 and 3) it needs only **one**, because the first step already gives the right groups, and it ends at the **same J = 7.333**. For these six points, which form two clear groups, both starts reach the same answer. The start matters more for many groups (lesson section 4).
</details>

---

## Lesson 2 — Does the silhouette find the three penguin species? (penguins)
**Predict:** the data has 3 hidden species. Will the silhouette be highest at k = 3?

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from cluster_tools import PENGUIN_COLS, penguins_split

train, val = penguins_split()
X = StandardScaler().fit_transform(train[PENGUIN_COLS].values)
print("k  silhouette  ARI with the hidden species")
for k in range(2, 7):
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    print(f"{k}  {silhouette_score(X, km.labels_):10.3f}  {adjusted_rand_score(train.species, km.labels_):8.3f}")
```

<details><summary>Check after you try</summary>

**No.** The silhouette is highest at **k = 2** (0.529). At k = 3 it is 0.453. But the agreement with the hidden species (ARI) is highest at **k = 3** (0.810). Adelie and Chinstrap penguins overlap in these four columns, so the data looks like two big groups (Gentoo, and the rest), and the silhouette prefers that picture. The silhouette answers "how well separated are the groups?", and not "how many species are there?". Use it together with other things you know about the data.
</details>

---

## Lesson 3 — Outliers pull the centres (customers)
**Predict:** with only scaling (no log), will K-Means with k = 4 give four groups of similar size?

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from cluster_tools import WHOLESALE_COLS, wholesale_split

train, val = wholesale_split()
raw = train[WHOLESALE_COLS].values.astype(float)
print("largest Fresh spending in the training rows:", int(raw[:, 0].max()))
for name, X in [("scaled only", StandardScaler().fit_transform(raw)), ("log, then scaled", StandardScaler().fit_transform(np.log1p(raw)))]:
    sizes = np.bincount(KMeans(4, n_init=10, random_state=0).fit(X).labels_)
    print(f"{name:17s} customers per cluster for k = 4: {sorted(sizes.tolist(), reverse=True)}")
```

<details><summary>Check after you try</summary>

**No.** With only scaling the cluster sizes are **233, 66, 8 and 1**: one cluster holds a single customer, and another holds 8. The largest fresh-food spending is 112,151, far above the others, and the squared distance gives it a lot of power. A centre is moved to serve it. With the **log first** the sizes are 107, 87, 77 and 37: much more even. Remember: a tiny cluster is often a few outliers, not a customer type.
</details>

---

## Lesson 4 — More clusters on two moons (simulation)
**Predict:** can a larger k find the two moons? What will K-Means do with k = 16?

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

X, truth = make_moons(300, noise=0.07, random_state=0)         # a simulation: the moon of each point is hidden
print("k   ARI    clusters that hold points of both moons")
for k in [2, 4, 8, 16]:
    labels = KMeans(k, n_init=10, random_state=0).fit(X).labels_
    mixed = sum(len(set(truth[labels == c])) > 1 for c in range(k))
    print(f"{k:2d}  {adjusted_rand_score(truth, labels):6.3f}  {mixed}")
```

<details><summary>Check after you try</summary>

A larger k does **not** find the two moons, but it gets "less wrong" in one way. With k = 2 and 4, **two** clusters still hold points of both moons. With k = 8 and 16 only **one** cluster does: most of the many small round pieces fit inside one moon. But then ARI is low (0.245 and 0.122), because we cut each moon into many pieces, and K-Means still cannot say "these pieces make one moon". Never use a large k to hide a shape problem: a different method is needed (Day 35).
</details>

---

## Lesson 5 — Does `n_init` make the groups stable? (customers)
**Predict:** for k = 3 and k = 5, how much does `n_init=10` raise the stability (mean ARI between 20 runs)?

```python
import itertools
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from cluster_tools import WHOLESALE_COLS, wholesale_split

train, val = wholesale_split()
X = StandardScaler().fit_transform(np.log1p(train[WHOLESALE_COLS].values))
print("k  n_init  mean ARI between 20 runs")
for k in [3, 5]:
    for n_init in [1, 10]:
        runs = [KMeans(k, n_init=n_init, random_state=seed).fit(X).labels_ for seed in range(20)]
        ari = np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(runs, 2)])
        print(f"{k}  {n_init:6d}  {ari:.3f}")
```

<details><summary>Check after you try</summary>

For k = 3 the stability rises from **0.632** to **0.959**: the best of 10 starts is nearly always the same answer. For k = 5 it rises from 0.485 to **0.648**, which is **better but not good**: with five clusters there are many almost equal local minima, so even the best of 10 differs between seeds. `n_init` helps, but it does not make an unclear clustering clear. A low stability tells you that k may be too large.
</details>

---

## Lesson 6 — Which hidden label do the segments match? (customers)
**Predict:** the segments come from the six spending columns. Will they match the hidden `Channel` or the hidden `Region` better?

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from cluster_tools import WHOLESALE_COLS, wholesale_split

train, val = wholesale_split()
scaler = StandardScaler().fit(np.log1p(train[WHOLESALE_COLS].values))
X, V = scaler.transform(np.log1p(train[WHOLESALE_COLS].values)), scaler.transform(np.log1p(val[WHOLESALE_COLS].values))
for k in [2, 3]:
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    print(f"k = {k}: ARI with Channel {adjusted_rand_score(train.Channel, km.labels_):.3f}, with Region {adjusted_rand_score(train.Region, km.labels_):.3f}"
          f" | validation: Channel {adjusted_rand_score(val.Channel, km.predict(V)):.3f}, Region {adjusted_rand_score(val.Region, km.predict(V)):.3f}")
```

<details><summary>Check after you try</summary>

They match **Channel** (ARI 0.489 for k = 2, 0.436 on the validation rows), and not **Region** (ARI about **−0.01**, which is chance). This makes sense: the spending on milk, grocery and detergents is linked to the kind of customer, and not to the town. K-Means can only find the structure that is **in the columns you give it**.
</details>

---

## Lesson 7 — The straight border (simulation)
**Predict:** for the centres (0, 0) and (4, 0), which centre is nearer to the point (1.9, 5), to (2, −3) and to (2.1, 0)?

```python
import numpy as np

a, b = np.array([0.0, 0.0]), np.array([4.0, 0.0])         # two centres (made for practice)
for p in [(1.9, 5.0), (2.0, -3.0), (2.1, 0.0)]:
    p = np.array(p)
    print(p.tolist(), "-> squared distance to a:", ((p - a) ** 2).sum(), " to b:", ((p - b) ** 2).sum())
```

<details><summary>Check after you try</summary>

(1.9, 5) is nearer to (0, 0) (28.61 against 29.41). (2, −3) is **equally** near (13 and 13): it is on the border x = 2. (2.1, 0) is nearer to (4, 0) (3.61 against 4.41). The border is the vertical line x = 2, whatever the height y. This is why K-Means borders are straight lines.
</details>

---

## Final task: report to the shop manager
The manager asks: **"Are there customer types, and how many?"** Using the training rows, write 4 sentences:
1. What do you recommend, and how did you choose k?
2. How stable is it, and what did the validation rows show?
3. What does each segment buy?
4. What would you NOT claim from this analysis?

Put your answer in [results_log.md](results_log.md).
