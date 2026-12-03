# Day 34 — K-Means: group the rows without labels

[← Day page](README.md)

Part 3 was **supervised**: every row had an answer column, and the model learned to predict it. Part 4 is **unsupervised**: the table has **no answer column**. We ask the computer to find **structure** by itself. Today's structure is **groups**, and the method is **K-Means**, one of the most used ways to group rows.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [cluster_tools.py](cluster_tools.py): it holds the data splits and the K-Means code of sections 3 and 4.
**Your class notes** list classification against clustering, the steps of K-Means, and the idea "small distances inside a group, large distances between groups". All are here.

**Two rules for Part 4.**
1. **Hidden labels.** Some tables have a label column (penguin species, customer channel). We **hide it while fitting** and use it only **afterwards, to measure**. K-Means never sees it.
2. **The split.** We use the Day 1 split (seed 42). Scalers and K-Means are fitted on the **training rows**. The **validation rows** check that the groups also fit new rows. **No test rows are needed today:** we report no final score, because no group is "the right answer". We do not touch them.

| Symbol | Meaning |
|---|---|
| `x`, `k` | one row (a list of numbers); the number of groups (clusters) we ask for |
| `C_j`, `μ_j` | the rows of group j; the **centre** of group j (`μ` is read "mu") |
| `‖x − μ‖` | the distance from row x to centre μ (`‖x − μ‖²` is the squared distance) |
| `J` | the total squared distance of all rows to their own centre (also SSE, or inertia) |

---

## 1. The idea: groups without answers

**A story.** A wholesale shop has 440 business customers. For each one it knows the **yearly spending** on six kinds of goods: fresh food, milk, grocery, frozen food, detergents and paper, delicatessen. The manager wants "types of customers" to plan offers. But no column says "type", and nobody can tell the computer the right answer. So we ask for **groups of similar customers**.

**Definition:** **Clustering** means splitting rows into groups so that rows **in the same group are alike** and rows **in different groups are different**. One group is a **cluster**. **K-Means** makes **k** clusters and gives each one a **centre**.

| | Classification (Part 3) | Clustering (today) |
|---|---|---|
| Data | **supervised**: rows **with** a label column | **unsupervised**: rows **without** one |
| Goal | predict a known label (spam or not) | **find** groups that nobody named (customer segments) |
| How to judge | compare with the true labels | no true answer: scores computed **from the data**, and our judgement |

**The steps of K-Means.**

| Step | What happens | When | Who decides |
|---|---|---|---|
| 0 | choose **k** and the **start** centres | before | **you** choose k; a rule picks the start |
| 1 | give each row to its **nearest centre** | every pass | computer |
| 2 | move each centre to the **mean** of its rows | every pass | computer |
| 3 | repeat 1 and 2 until nothing changes | end | computer |

**Good choice:** a quick, simple segmentation of many rows with numeric columns on a similar scale. **Bad choice:** curved groups, groups of very different size or spread (section 9), or columns with different units that you do not scale (section 6).

Our data: 440 customers, 308 for training and 66 for validation. The columns `Channel` (Horeca = hotel, restaurant or café, or Retail) and `Region` are labels, so we hide them.

```python
import numpy as np
import pandas as pd

data = pd.read_csv("datasets/wholesale_customers.csv")
order = np.random.default_rng(42).permutation(len(data))
a = int(0.70 * len(data))
b = a + int(0.15 * len(data))
train, val = data.iloc[order[:a]], data.iloc[order[a:b]]     # the test rows, order[b:], are not used today
print(len(data), "customers:", len(train), "train,", len(val), "validation,", len(data) - b, "test (not used)")
print(train.head(3).to_string(index=False))
```
```output
440 customers: 308 train, 66 validation, 66 test (not used)
 Channel  Region  Fresh  Milk  Grocery  Frozen  Detergents_Paper  Delicassen
       1       3   3366  2884     2431     977               167        1104
       1       3   4983  4859     6633   17866               912        2435
       2       3   9670  7027    10471     541              4618          65
```

**Quick check 1:** A bank has a column "defaulted: yes or no" and wants to predict it for new customers. A shop has no such column and wants "customer types". Which task is classification and which is clustering?

**Interview answer:**
> "Classification is supervised: it learns from labelled rows to predict a label. Clustering is unsupervised: there are no labels, so it looks for groups of similar rows. K-Means is the most common clustering method."

---

## 2. New maths: the centre and the total distance J

**Definition:** the **centroid** (centre) of a group is the **mean of its rows**, column by column. For rows (1, 1) and (3, 5) it is (2, 3).

**The goal of K-Means** is to make every row **close to its own centre**. We measure this with the **sum of squared distances**:

```text
J = Σ over the groups j  Σ over the rows x in group j  ‖x − μ_j‖²          μ_j = the mean of the rows of group j
```

**Smaller J = tighter groups.** This is the "small distance inside each group" of your class notes. (The second idea, a large distance **between** groups, comes back with the silhouette in section 7.)

**Why the mean?** Three customers on one line: 1, 2 and 6. Where should the one centre go, to make J smallest?

```python
import numpy as np

x = np.array([1, 2, 6])                  # three customers on one number line (made for practice)
for c in [2, 3, 4]:
    print(f"centre {c}: sum of squared distances = {np.sum((x - c) ** 2)}")
print("the mean is", x.mean())
```
```output
centre 2: sum of squared distances = 17
centre 3: sum of squared distances = 14
centre 4: sum of squared distances = 17
the mean is 3.0
```

The mean (3) is best. Short proof: `J(c) = Σ (x − c)²` has the slope `−2 Σ (x − c)` (Day 5). The slope is zero when `Σ x = n·c`, that is, when `c` is the **mean**. For 1, 2, 6: `−2 × (9 − 3c) = 0` gives `c = 3`. So **step 2 of K-Means chooses the centres that make J smallest, for the groups we have**.

**Quick check 2:** Three rows on a line: 2, 4, 9. What is the centre, and what is J?

**Interview answer:**
> "K-Means minimises the sum of squared distances from each row to the centre of its cluster. For fixed groups, the best centre is the mean, because the mean minimises squared distance."

---

## 3. Lloyd's algorithm by hand

The usual way to run K-Means is **Lloyd's algorithm**. We use **six points** (made for practice): A (1,1), B (2,1), C (1,3), D (6,5), E (7,7), F (8,6). We take **k = 2** and the first two points, (1, 1) and (2, 1), as the start centres.

**Pass 1, step 1.** Squared distance `(x1 − c1)² + (x2 − c2)²` to each centre:

| Point | to (1,1) | to (2,1) | nearest |
|---|---|---|---|
| A | 0 | 1 | group 0 |
| B | 1 | 0 | group 1 |
| C | 4 | 5 | group 0 |
| D | 41 | 32 | group 1 |
| E | 72 | 61 | group 1 |
| F | 74 | 61 | group 1 |

`J = 0 + 0 + 4 + 32 + 61 + 61 = 158`. **Step 2:** group 0 = A, C has the mean **(1, 2)**. Group 1 = B, D, E, F has the mean ((2+6+7+8)/4, (1+5+7+6)/4) = **(5.75, 4.75)**. With these centres J falls to **43.5**.

**Pass 2, step 1.** B (2, 1) is now nearer to (1, 2) (squared distance 2) than to (5.75, 4.75) (28.125), so **B changes group**. J = 17.375. **Step 2:** the centres become **(1.333, 1.667)** and **(7, 6)**, and J = **7.333**. **Pass 3:** no point changes group, so we **stop**.

![The three passes of Lloyd's algorithm on six points](plots/lloyd_steps.png)

**Why does it always stop?** Step 1 gives every row to its nearest centre, so its distance can only fall or stay. Step 2 puts each centre at the mean, the best centre for those rows (section 2). So J never goes up, and there are only finitely many ways to split the rows. The algorithm stops at a **local minimum**: no single step can improve it, but it may not be the best answer (section 4).

Now the whole algorithm as code (`assign` is step 1, the line with `.mean` is step 2). It must give our hand results: first J = 158, then 17.375, then 7.333.

```python
import numpy as np


def assign(X, centres):
    """Step 1: the nearest centre of every row. Also returns the squared distances."""
    d2 = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    return d2.argmin(axis=1), d2


def lloyd(X, centres, max_iter=100):
    """Lloyd's algorithm: repeat step 1 and step 2 until the centres stop moving."""
    centres = np.array(centres, dtype=float)
    history = []
    for _ in range(max_iter):
        labels, d2 = assign(X, centres)
        history.append(d2[np.arange(len(X)), labels].sum())                    # J with the old centres
        new = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centres[j]   # an empty group keeps its centre
                        for j in range(len(centres))])
        if np.allclose(new, centres):
            break
        centres = new
    return labels, centres, history


X = np.array([[1, 1], [2, 1], [1, 3], [6, 5], [7, 7], [8, 6]], dtype=float)   # the same six points
labels, centres, history = lloyd(X, X[[0, 1]])
print("labels:", labels.tolist(), "| centres:", centres.round(3).tolist())
print("J at the start of each pass:", [round(float(j), 3) for j in history])
```
```output
labels: [0, 0, 0, 1, 1, 1] | centres: [[1.333, 1.667], [7.0, 6.0]]
J at the start of each pass: [158.0, 17.375, 7.333]
```

An **empty group** (no row is nearest) keeps its old centre, so the code never divides by zero.

**Quick check 3:** In pass 2, point B moved from group 1 to group 0. Why?

**Interview answer:**
> "K-Means starts with k centres. It repeats two steps: give each row to its nearest centre, then move each centre to the mean of its rows. Each step lowers or keeps the total squared distance, so it stops when nothing changes."

---

## 4. From scratch, then the library

Our code and `KMeans` from scikit-learn must agree. We give both **the same start rows** (`init=` accepts an array) and one run (`n_init=1`). The data is the customers' spending after a **log** and a **scaling**. Spending is very uneven: the middle customer spends 8,682 on fresh food, but one spends 112,151. `np.log1p(x)` means ln(1 + x) (Day 11). It pulls huge values towards the rest: 1,000 becomes 6.9 and 100,000 becomes 11.5. Section 6 explains the scaling, and `dataset_practice.md` (lesson 3) shows what happens without the log.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from cluster_tools import WHOLESALE_COLS, lloyd, wholesale_split

train, val = wholesale_split()
X = StandardScaler().fit_transform(np.log1p(train[WHOLESALE_COLS].values))    # log, then scale
start = X[[0, 1, 2]]                                                          # the same 3 start rows for both
labels, centres, history = lloyd(X, start)
theirs = KMeans(3, init=start, n_init=1, algorithm="lloyd").fit(X)
print("passes:", len(history), "| J after each pass:", np.round(history, 1).tolist())
print("my J:", round(history[-1], 3), "| sklearn inertia_:", round(theirs.inertia_, 3))
print("same labels:", np.array_equal(labels, theirs.labels_), "| largest centre difference:", float(np.abs(centres - theirs.cluster_centers_).max().round(6)))
```
```output
passes: 10 | J after each pass: [1684.1, 1182.1, 1113.6, 1102.8, 1099.6, 1099.0, 1097.0, 1095.2, 1092.2, 1091.7]
my J: 1091.653 | sklearn inertia_: 1091.653
same labels: True | largest centre difference: 0.0
```

Same labels, same J, same centres.

**Local minimum.** J falls at every step, but the **start** decides where it ends. We simulate four blobs (`make_blobs`). Run 1 starts with one row in each blob. Run 2 starts with **three** centres in one blob.

```python
import numpy as np
from sklearn.datasets import make_blobs
from cluster_tools import lloyd

X, y = make_blobs(400, centers=[[0, 0], [6, 0], [0, 6], [6, 6]], cluster_std=0.8, random_state=0)   # a simulation
first = {c: np.flatnonzero(y == c) for c in range(4)}                  # the rows of each true blob
good = X[[first[0][0], first[1][0], first[2][0], first[3][0]]]         # one start row in each blob
bad = X[[first[0][0], first[1][0], first[1][1], first[1][2]]]          # one in blob 0, three in blob 1
for name, start in [("one centre in each blob", good), ("three centres in blob 1", bad)]:
    labels, centres, history = lloyd(X, start)
    print(f"{name:25s} passes {len(history):2d}  final J {history[-1]:7.1f}  rows per cluster {np.bincount(labels).tolist()}")
```
```output
one centre in each blob   passes  3  final J   504.0  rows per cluster [100, 100, 100, 100]
three centres in blob 1   passes 14  final J  2138.0  rows per cluster [194, 101, 41, 64]
```

![Two starts on four blobs](plots/bad_start.png)

Run 2 stops with **J = 2138**, four times the **504** of run 1: two blobs share one centre, and one blob is cut in two. Every step lowered J, but no step can move a centre across a gap.

**What to do:** run K-Means **several times** from different starts and **keep the run with the smallest J** (`n_init` in scikit-learn), and use a **smarter start** (next section).

**Quick check 4:** In run 2 every step lowered J. Why is the final J still bad?

**Interview answer:**
> "K-Means only finds a local minimum, so the answer depends on the start. I run it several times with different starts and keep the result with the lowest inertia."

---

## 5. Starting well: k-means++

**The idea.** A bad start puts two centres in the same place. **k-means++** picks the centres one by one and prefers rows **far from the centres already chosen**.

| Step | What happens |
|---|---|
| 1 | choose the first centre: a random row |
| 2 | for every row, find `D²` = the squared distance to its **nearest chosen centre** |
| 3 | choose the next centre at random, with a chance **proportional to D²** |
| 4 | repeat 2 and 3 until there are k centres, then run Lloyd |

**By hand,** with the six points. The first centre is A (1, 1):

```python
import numpy as np

X = np.array([[1, 1], [2, 1], [1, 3], [6, 5], [7, 7], [8, 6]], dtype=float)   # the six points of section 3
first = X[0]                                                                   # the first centre: chosen at random
d2 = ((X - first) ** 2).sum(axis=1)                                            # squared distance to the nearest centre
print("squared distances:", d2.tolist(), "| total", d2.sum())
print("chance of being the 2nd centre:", (d2 / d2.sum()).round(3).tolist())
```
```output
squared distances: [0.0, 1.0, 4.0, 41.0, 72.0, 74.0] | total 192.0
chance of being the 2nd centre: [0.0, 0.005, 0.021, 0.214, 0.375, 0.385]
```

D, E and F (far away) have about 21%, 38% and 39% of the chance. B (next to A) has half a percent. A distance 3 times larger gives a **9 times** larger chance, because we square it. The choice is still **random**, so we do not always take the farthest point (often an outlier).

**Does it help?** We run 30 starts for each rule (one run each) on **10 simulated blobs**. We print J of the best, the mean and the worst run, for my code and for scikit-learn.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from cluster_tools import kmeans

blobs, _ = make_blobs(1000, centers=10, cluster_std=0.5, center_box=(-10, 10), random_state=3)    # a simulation, 10 groups
print("30 runs, one start each: J of the best, the mean and the worst run")
for start in ["random", "k-means++"]:
    mine = [kmeans(blobs, 10, seed, start)[2] for seed in range(30)]
    theirs = [KMeans(10, init=start, n_init=1, random_state=seed).fit(blobs).inertia_ for seed in range(30)]
    print(f"{start:10s} mine {min(mine):7.1f} {np.mean(mine):7.1f} {max(mine):8.1f} | sklearn {min(theirs):7.1f} {np.mean(theirs):7.1f} {max(theirs):7.1f}")
```
```output
30 runs, one start each: J of the best, the mean and the worst run
random     mine   467.8  1782.3  11315.6 | sklearn   494.3  1421.9  4830.9
k-means++  mine   467.8   632.6   1086.6 | sklearn   467.8   505.0   661.9
```

Random starts are bad: mean J 1782 (mine) and 1422 (scikit-learn), worst 11316 and 4831. With k-means++ the mean falls to **633** and **505**, and the worst to 1087 and 662. scikit-learn is better than my plain version because it uses the **greedy** k-means++: at each step it tries a few candidates (2 + ln k) and keeps the one that lowers J most. With **few clusters and no clear gaps** (our customers, section 10) the start matters much less: k-means++ helps most when k is large.

**Quick check 5:** Row P is 3 times farther from its nearest centre than row Q. How much more likely is P to be the next centre?

**Interview answer:**
> "k-means++ chooses the first centre at random, then each next centre with a chance proportional to its squared distance from the nearest centre already chosen. The centres start spread out, so the result is better and more stable. It is the default in scikit-learn."

---

## 6. Scaling decides who is "near"

K-Means uses **distance**, so a column with **big numbers** controls it (Day 23 showed this for KNN). We take the penguins: bill length, bill depth and flipper length (mm), and body mass (**grams**). **The species is hidden**: we use it only after the fit, to measure with the **adjusted Rand index (ARI)**. Day 35 explains ARI. For now: **ARI = 1 means the same grouping as the hidden labels, and about 0 means no better than chance**. Cluster numbers do not matter, only who is together with whom.

```python
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from cluster_tools import PENGUIN_COLS, penguins_split

train, val = penguins_split()
X = train[PENGUIN_COLS].values                     # the species column is NOT used for fitting
share = X.var(axis=0) / X.var(axis=0).sum()
print(len(train), "train rows,", len(val), "validation rows")
print("share of the total variance:", {c: round(float(s), 4) for c, s in zip(PENGUIN_COLS, share)})
scaler = StandardScaler().fit(X)                   # fitted on the training rows only
for name, A, B in [("raw", X, val[PENGUIN_COLS].values), ("scaled", scaler.transform(X), scaler.transform(val[PENGUIN_COLS].values))]:
    km = KMeans(3, n_init=10, random_state=0).fit(A)
    print(f"{name:7s} silhouette {silhouette_score(A, km.labels_):.3f} | ARI with the hidden species: "
          f"train {adjusted_rand_score(train.species, km.labels_):.3f}, validation {adjusted_rand_score(val.species, km.predict(B)):.3f}")
km = KMeans(3, n_init=10, random_state=0).fit(scaler.transform(X))
print(pd.crosstab(train.species, km.labels_, rownames=["hidden species"], colnames=["cluster"]).to_string())
```
```output
239 train rows, 51 validation rows
share of the total variance: {'bill_length_mm': 0.0, 'bill_depth_mm': 0.0, 'flipper_length_mm': 0.0003, 'body_mass_g': 0.9996}
raw     silhouette 0.591 | ARI with the hidden species: train 0.299, validation 0.417
scaled  silhouette 0.453 | ARI with the hidden species: train 0.810, validation 0.791
cluster          0   1   2
hidden species
Adelie          14   0  84
Chinstrap       45   0   5
Gentoo           0  91   0
```

Body mass has **99.96%** of the variance, so raw K-Means is a **one-column** method: it cuts the penguins into bands of body mass.

![K-Means on raw and scaled penguin columns](plots/scaling_penguins.png)

After scaling (each column: mean 0, standard deviation 1, Day 11), ARI is **0.810** on the training rows and **0.791** on the validation rows, against **0.299** and **0.417** for the raw columns. The scaled groups follow the species: all 91 Gentoo penguins sit alone in one cluster, and 84 of 98 Adelie penguins are together. Adelie and Chinstrap are close in these four columns, so some mix: cluster 0 holds 14 Adelie and 45 Chinstrap penguins.

**Look at the silhouette.** The **raw** fit has the **higher** silhouette (0.591 against 0.453), although it is the **worse** answer. A silhouette is computed **in the space you give it**: with one column in control, the groups look tidy along that column. **A high score does not prove that the groups mean something.**

**The rule:** fit the scaler on the **training rows** only (Day 11). **When not to scale:** when the columns share one unit and the real sizes matter, for example positions on a map.

**Quick check 6:** Column A is in grams (3000 to 6000), column B in millimetres (30 to 60). Which one decides the distances in raw K-Means?

**Interview answer:**
> "K-Means uses Euclidean distance, so a column with large numbers dominates the distance. I standardise the columns first, with the scaler fitted on the training rows. Otherwise the clusters just follow the biggest column."

---

## 7. Choosing k: the elbow and the silhouette

You must give k before the run, but the data does not tell you k. J **keeps falling** when k grows (with k = n every row is its own centre and J = 0), so "the smallest J" is **not** a rule.

### The silhouette (new maths)
For one row we need two numbers: **a** = the **average distance to the other rows of its own cluster** (small = a tight cluster), and **b** = the **average distance to the rows of the nearest other cluster** (large = clusters far apart).

```text
s = (b − a) ÷ max(a, b)          from −1 to +1
```

`s` near **+1**: the row sits well inside its cluster. Near **0**: on the border. **Below 0**: probably in the wrong cluster. The **mean silhouette** scores the clustering. It uses both ideas of your class notes: small distances inside (a) and large distances between (b).

**By hand:** five points on a line: 1, 2, 3 in cluster 0 and 8, 10 in cluster 1. For the point **3**: `a = (2 + 1) ÷ 2 = 1.5`, `b = (5 + 7) ÷ 2 = 6`, so `s = (6 − 1.5) ÷ 6 = 0.75`. A row alone in its cluster gets `s = 0` by convention.

```python
import numpy as np
from sklearn.metrics import silhouette_samples, silhouette_score
from cluster_tools import silhouette

x = np.array([[1.0], [2.0], [3.0], [8.0], [10.0]])     # five points on a line (made for practice)
labels = np.array([0, 0, 0, 1, 1])
mine = silhouette(x, labels)
print("my silhouette of each point:     ", mine.round(4).tolist(), "| mean", round(mine.mean(), 4))
print("sklearn silhouette_samples:      ", silhouette_samples(x, labels).round(4).tolist(), "| mean", round(silhouette_score(x, labels), 4))
```
```output
my silhouette of each point:      [0.8125, 0.8571, 0.75, 0.6667, 0.75] | mean 0.7673
sklearn silhouette_samples:       [0.8125, 0.8571, 0.75, 0.6667, 0.75] | mean 0.7673
```

A rough guide (not a rule): above 0.5 clear groups, 0.25 to 0.5 weak structure, below 0.25 almost none.

### The elbow and the silhouette on the customers
For each k from 2 to 8 we run K-Means (10 starts) on the training rows. We print J, the **drop** from the step before, and the silhouette. For the validation rows we assign each row to the nearest **training** centre (`predict`) and compute the silhouette of those 66 rows.

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from cluster_tools import WHOLESALE_COLS, wholesale_split

train, val = wholesale_split()
scaler = StandardScaler().fit(np.log1p(train[WHOLESALE_COLS].values))      # the 6 spending columns: log, then scale
X, V = scaler.transform(np.log1p(train[WHOLESALE_COLS].values)), scaler.transform(np.log1p(val[WHOLESALE_COLS].values))
print(" k   inertia  drop   silhouette (train)   silhouette (validation)")
previous = None
for k in range(2, 9):
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    drop = "" if previous is None else f"{100 * (previous - km.inertia_) / previous:4.1f}%"
    print(f"{k:2d}  {km.inertia_:8.1f}  {drop:>5}   {silhouette_score(X, km.labels_):10.3f}   {silhouette_score(V, km.predict(V)):18.3f}")
    previous = km.inertia_
```
```output
 k   inertia  drop   silhouette (train)   silhouette (validation)
 2    1298.3               0.283                0.308
 3    1090.8  16.0%        0.269                0.289
 4     959.2  12.1%        0.201                0.164
 5     871.9   9.1%        0.202                0.136
 6     792.5   9.1%        0.185                0.125
 7     754.7   4.8%        0.165                0.054
 8     697.2   7.6%        0.177                0.158
```

![The elbow plot and the silhouette plot](plots/choose_k.png)

- **Elbow:** look for a bend, where a new cluster gives only a small drop. The drops shrink slowly (16%, 12%, 9%, 9%, 5%, 8%): there is **no clear bend**. The elbow is only a hint, and often weak.
- **Silhouette:** the best is **k = 2** (0.283 on the training rows, 0.308 on the validation rows). k = 3 is close (0.269 and 0.289). Even the best value is only **0.28**: the customers form **a cloud with two soft regions**, not clearly separate groups. The validation silhouette is noisy (66 rows), so we do not trust small differences.
- **More ways to choose k:** stability across seeds (next section), the business need ("we can run two offers, not seven"), and for mixtures the BIC score (Day 35). **Choosing k by eye alone is a common mistake.**

**Quick check 7:** A row has a = 2 and b = 2. What is s, and what does it mean?

**Interview answer:**
> "I look at the elbow of the inertia curve and at the silhouette score for each k. Inertia always falls with k, so I look for the bend; the silhouette compares the distance inside a cluster with the distance to the nearest other cluster. I also check stability across seeds and whether the groups are useful."

---

## 8. Customer segmentation, and how far to trust it

We take **k = 2** (best silhouette), fit on the training rows, and describe each segment by its **mean yearly spending in the original units** (people read money, not logs).

```python
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from cluster_tools import WHOLESALE_COLS, wholesale_split

train, val = wholesale_split()
scaler = StandardScaler().fit(np.log1p(train[WHOLESALE_COLS].values))
X, V = scaler.transform(np.log1p(train[WHOLESALE_COLS].values)), scaler.transform(np.log1p(val[WHOLESALE_COLS].values))
km = KMeans(2, n_init=10, random_state=0).fit(X)
segment = pd.Series(km.labels_, name="segment")
profile = train[WHOLESALE_COLS].groupby(segment).mean().round(0).astype(int)        # mean yearly spending, original units
profile.columns = ["Fresh", "Milk", "Grocery", "Frozen", "Deterg", "Delica"]
profile["customers"] = segment.value_counts().sort_index()
print(profile.to_string())
print("validation customers per segment:", np.bincount(km.predict(V)).tolist())
print(pd.crosstab(segment, train.Channel.map({1: "Horeca", 2: "Retail"}), rownames=["segment"]).to_string())
print("ARI with the hidden Channel: train", round(adjusted_rand_score(train.Channel, km.labels_), 3),
      "| validation", round(adjusted_rand_score(val.Channel, km.predict(V)), 3))
```
```output
         Fresh   Milk  Grocery  Frozen  Deterg  Delica  customers
segment
0        12828   2179     2733    3248     511     861        175
1        11986  10425    13885    2784    5636    2365        133
validation customers per segment: [35, 31]
Channel  Horeca  Retail
segment
0           171       4
1            42      91
ARI with the hidden Channel: train 0.489 | validation 0.436
```

- **Segment 0** (175 customers) spends little on milk, grocery and detergents and paper, and most of its money goes to fresh and frozen food: it looks like hotels, restaurants and cafés.
- **Segment 1** (133 customers) spends about **5 times more** on milk and grocery, and **11 times more** on detergents and paper: **shop-like buyers**.
- The **validation rows** split 35 and 31 (53% and 47%), close to the training shares (57% and 43%). A new customer gets a segment by the same log, the same scaler, and the nearest centre (`predict`).
- **The hidden Channel was never used.** Afterwards, segment 0 holds 171 Horeca and 4 Retail customers, and segment 1 holds 42 Horeca and 91 Retail. ARI is **0.489** (training) and **0.436** (validation). The segments are related to the channel, but they are **not** the channel: a segment is "customers who spend alike".

![The two segments on the log scale; the marker shows the hidden channel](plots/segments.png)

**Stability across seeds.** If another random start gives other groups, we cannot trust the segments. For each k we make **20 runs with one start each** and compare every pair of runs with ARI.

```python
import itertools
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from cluster_tools import WHOLESALE_COLS, wholesale_split

train, val = wholesale_split()
X = StandardScaler().fit_transform(np.log1p(train[WHOLESALE_COLS].values))
for k in [2, 3, 4, 5, 6]:
    runs = [KMeans(k, n_init=1, random_state=seed).fit(X).labels_ for seed in range(20)]
    ari = np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(runs, 2)])
    print(f"k = {k}: mean ARI between the 20 runs = {ari:.3f}")
```
```output
k = 2: mean ARI between the 20 runs = 0.858
k = 3: mean ARI between the 20 runs = 0.632
k = 4: mean ARI between the 20 runs = 0.596
k = 5: mean ARI between the 20 runs = 0.485
k = 6: mean ARI between the 20 runs = 0.477
```

For **k = 2** the runs mostly agree (0.858). For larger k they **disagree more** (0.632 at k = 3, below 0.5 at k = 5 and 6), so the groups depend on luck. The customers do not form many natural groups. We prefer the **simple and stable** answer, k = 2.

**Quick check 8:** A new customer arrives. How do you give it a segment? Which parts must come from the **training** rows?

**Interview answer:**
> "I describe each cluster by the mean of its original columns, so that people can read it. To check it, I assign the validation rows to the training centres and compare sizes and silhouette, and I run K-Means with several seeds to see whether the groups are stable. A cluster is a group of similar rows, not a proven category."

---

## 9. Where K-Means fails (and why it fails on moons)

K-Means has **no idea of shape**: each row goes to its nearest centre. **By hand:** centres a = (0, 0) and b = (4, 0). A point (x, y) is equally far from both when `x² + y² = (x − 4)² + y²`. The `y²` cancel, so `0 = −8x + 16`, and **x = 2**. The border is a **straight line**, halfway between the centres, at a right angle to the line that joins them.

With k centres, straight lines cut the space into **convex cells** (each cell is the area nearer to one centre). K-Means can **never** draw a curve. We test three simulated data sets with a **known** truth (hidden while fitting), with k = 2:

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score

rng = np.random.default_rng(1)
tall = rng.normal(0, 1, (300, 2)) @ np.diag([2.5, 0.3])          # a wide, flat cloud
sets = {
    "two moons": make_moons(300, noise=0.07, random_state=0),
    "two flat clouds": (np.vstack([tall, tall + [0, 2.2]]), np.r_[np.zeros(300), np.ones(300)]),
    "two round blobs": make_blobs(300, centers=[[0, 0], [5, 0]], cluster_std=1.0, random_state=0),
}
print("data             ARI with truth | J of K-Means | J of the true groups | silhouette: K-Means, truth")
for name, (X, truth) in sets.items():
    km = KMeans(2, n_init=10, random_state=0).fit(X)
    j_true = sum(((X[truth == c] - X[truth == c].mean(axis=0)) ** 2).sum() for c in (0, 1))
    print(f"{name:16s} {adjusted_rand_score(truth, km.labels_):10.3f}    | {km.inertia_:11.1f}  | {j_true:19.1f}  | {silhouette_score(X, km.labels_):.3f}, {silhouette_score(X, truth):.3f}")
```
```output
data             ARI with truth | J of K-Means | J of the true groups | silhouette: K-Means, truth
two moons             0.234    |       122.3  |               183.8  | 0.487, 0.326
two flat clouds      -0.002    |      2027.5  |              3416.4  | 0.420, 0.275
two round blobs       0.987    |       598.0  |               599.1  | 0.633, 0.632
```

![K-Means on moons, flat clouds and round blobs](plots/kmeans_fails.png)

- **Two moons: ARI 0.234.** The crescents bend around each other, so no straight border separates them. Look at J: K-Means found **J = 122.3**, **smaller** than the J of the true moons (183.8). **K-Means did its job well: it found the groups with the smallest J.** The job is wrong for this shape. The silhouette also prefers the wrong answer (0.487 against 0.326), because it uses the same distances.
- **Two flat clouds: ARI −0.002.** The truth is "top and bottom", but a left and right cut has a smaller J (2027.5 against 3416.4), because the clouds are long.
- **Two round blobs: ARI 0.987.** The shape K-Means expects: round, with a similar size and spread.

| Weakness | Why | What helps |
|---|---|---|
| you must give k | the model cannot find k | silhouette, stability, Day 35 methods |
| the start matters | local minimum (section 4) | k-means++, `n_init` |
| scale matters | distance uses raw numbers (section 6) | scale the columns |
| only round, similar groups | nearest-centre borders are straight | DBSCAN or a Gaussian mixture (Day 35) |
| **outliers** pull the centres | a mean is not robust, and distance is squared | log or clip the columns, remove errors (`dataset_practice.md`, lesson 3) |
| hard labels | every row is in exactly one cluster | Gaussian mixture (Day 35) |

**Quick check 9:** Two centres are at (0, 0) and (6, 0). On which line is a point equally near both?

**Interview answer:**
> "K-Means assigns each row to the nearest centre, so the border between two clusters is a straight line. It works for round clusters of similar size and spread. It fails on curved shapes such as moons, and it is sensitive to scale, outliers and the choice of k."

---

## 10. The improve ladder

We look for a stable, useful customer segmentation on the **training rows**, with the **validation rows** as a check. Each version runs with **20 seeds**, and we report the **mean** of the 20 runs. Stability is the mean ARI between pairs of runs. The **hidden Channel** is an outside check only (it has 2 values, so ARI for k = 3 cannot reach 1).

```python
import itertools
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from cluster_tools import WHOLESALE_COLS, wholesale_split

train, val = wholesale_split()
raw_tr, raw_va = train[WHOLESALE_COLS].values.astype(float), val[WHOLESALE_COLS].values.astype(float)
scaler = StandardScaler().fit(np.log1p(raw_tr))
log_tr, log_va = scaler.transform(np.log1p(raw_tr)), scaler.transform(np.log1p(raw_va))
steps = [("V1 raw, random start, one run, k=3", raw_tr, raw_va, 3, "random", 1),
         ("V2 raw, k-means++, one run, k=3", raw_tr, raw_va, 3, "k-means++", 1),
         ("V3 raw, k-means++, best of 10, k=3", raw_tr, raw_va, 3, "k-means++", 10),
         ("V4 log + scaled, best of 10, k=3", log_tr, log_va, 3, "k-means++", 10),
         ("V5 log + scaled, best of 10, k=2", log_tr, log_va, 2, "k-means++", 10)]
print("20 seeds for each version. Means over the 20 runs. ARI uses the hidden Channel.")
print("version                              silhouette  stability  ARI train  ARI validation")
for name, A, B, k, start, n_init in steps:
    runs = [KMeans(k, init=start, n_init=n_init, random_state=s).fit(A) for s in range(20)]
    stability = np.mean([adjusted_rand_score(p.labels_, q.labels_) for p, q in itertools.combinations(runs, 2)])
    sil = np.mean([silhouette_score(A, r.labels_) for r in runs])
    ari_tr = np.mean([adjusted_rand_score(train.Channel, r.labels_) for r in runs])
    ari_va = np.mean([adjusted_rand_score(val.Channel, r.predict(B)) for r in runs])
    print(f"{name:36s} {sil:9.3f} {stability:10.3f} {ari_tr:10.3f} {ari_va:15.3f}")
```
```output
20 seeds for each version. Means over the 20 runs. ARI uses the hidden Channel.
version                              silhouette  stability  ARI train  ARI validation
V1 raw, random start, one run, k=3       0.422      0.648      0.176           0.172
V2 raw, k-means++, one run, k=3          0.435      0.679      0.147           0.137
V3 raw, k-means++, best of 10, k=3       0.438      0.965      0.137           0.159
V4 log + scaled, best of 10, k=3         0.269      0.959      0.377           0.297
V5 log + scaled, best of 10, k=2         0.285      0.966      0.474           0.432
```

| Step | What changed | What we learn |
|---|---|---|
| V1 → V2 | random start → k-means++ | **no clear gain**: ARI 0.176 → 0.147 is noise, stability 0.648 → 0.679 is small |
| V2 → V3 | best of 10 starts (`n_init=10`) | stability jumps to **0.965**: almost every seed gives the same answer. But it is still poor against the Channel (0.137): the problem is not the start |
| V3 → V4 | **log, then scale** | ARI 0.137 → **0.377** (validation 0.159 → 0.297). The silhouette (0.438 → 0.269) is **not comparable**: the space changed |
| V4 → V5 | k = 3 → k = 2 (best silhouette) | ARI **0.474** (validation 0.432), stability 0.966 |

**What we cannot say:** inertia is also not comparable between V3 and V4 (other units), and the Channel is only **one** outside view. Segments that do not match it can still be useful. The biggest gain came from the **features** (V4), not from the start.

**Quick check 10:** Why can we not compare the silhouette of V3 with the silhouette of V4?

**Interview answer:**
> "With no labels, I change one thing at a time and measure with stability across seeds and the silhouette in the same feature space. If hidden labels exist, I use them only as an outside check. My biggest gains usually come from better features and scaling, not from the start."

---

## 11. Error analysis: who does not fit?

The silhouette of each customer shows who sits **between** the groups (k = 2, training rows).

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import StandardScaler
from cluster_tools import WHOLESALE_COLS, wholesale_split

train, val = wholesale_split()
X = StandardScaler().fit_transform(np.log1p(train[WHOLESALE_COLS].values))
km = KMeans(2, n_init=10, random_state=0).fit(X)
s = silhouette_samples(X, km.labels_)
print("silhouette below 0:", int((s < 0).sum()), "| below 0.1:", int((s < 0.1).sum()), "| above 0.4:", int((s > 0.4).sum()), "| of", len(s), "customers")
worst = np.argsort(s)[:4]
print(train.loc[worst, WHOLESALE_COLS].assign(silhouette=s[worst].round(2), segment=km.labels_[worst]).to_string())
```
```output
silhouette below 0: 2 | below 0.1: 43 | above 0.4: 76 | of 308 customers
     Fresh  Milk  Grocery  Frozen  Detergents_Paper  Delicassen  silhouette  segment
289      9  1534     7417     175              3468          27       -0.01        0
259      3  2920     6252     440               223         709       -0.01        0
48   45640  6958     6536    7368              1532         230        0.01        1
197  11867  3327     4814    1178              3837         120        0.01        0
```

- Only 2 of 308 customers have a silhouette below 0, but **43** are below 0.1: many customers are near the border.
- Of the four least certain customers (row numbers of the training table), **289 and 259** spend almost nothing on fresh food (9 and 3), which the log makes very **extreme**. **Customer 48** spends 45,640 on fresh food and a medium amount on the rest.
- **Cluster numbers have no meaning.** "Segment 0" in one run can be "segment 1" in another. A cluster number is a name tag, not a fact. Give customers like 289 to a person, and do not force them into a story.

**Quick check 11:** Customer 289 spends 9 on fresh food, and most customers spend thousands. Why does the log make this value look extreme?

**Interview answer:**
> "I look at the silhouette of each row to find the points between two clusters, and at the cluster sizes to find tiny clusters made by outliers. I never treat cluster labels as ground truth: they are the result of one method with one choice of k."

---

## 12. Libraries, common mistakes and summary

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `KMeans(n_clusters, init, n_init, random_state)` | K-Means with k-means++ | numeric rows, round groups | `n_init="auto"` means 1 run with k-means++; I set 10 |
| `.labels_`, `.cluster_centers_`, `.inertia_` | the groups, the centres, J | after `fit` | labels are arbitrary numbers |
| `.predict(X_new)` | the nearest training centre for new rows | validation rows, new customers | scale with the **training** scaler |
| `MiniBatchKMeans` | K-Means on small random batches | millions of rows | a little worse J, much faster |
| `silhouette_score`, `silhouette_samples` | the mean silhouette, the silhouette of each row | choosing k, finding odd rows | slow on big data (it uses all pairs); **high in a bad space** (section 6) |
| `adjusted_rand_score` | compares two groupings | stability, hidden labels | labels are only an outside view |

**Common mistakes:** no scaling · choosing k by eye only · K-Means on moon-shaped data · treating cluster labels as ground truth · fitting the scaler or K-Means on all rows.

| Idea | One line |
|---|---|
| Clustering | unsupervised: find groups, with no answer column |
| J (inertia) | total squared distance to the centres; the centre of a group is its mean |
| Lloyd | assign to the nearest centre, move to the mean, repeat; a local minimum |
| Start | k-means++ and several starts (`n_init`) |
| Scaling | big columns decide the distance: scale first |
| Silhouette and k | `(b − a) ÷ max(a, b)`; elbow, silhouette, stability, business need |
| Weakness | straight borders fail on curved shapes; outliers pull the centres |

**Done when:** you can run Lloyd's algorithm by hand on the six points, your code and `KMeans` agree, and you can explain aloud **why K-Means fails on moons**: a nearest-centre rule has straight borders, and the J of the true moons is higher than the J of the K-Means answer.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
