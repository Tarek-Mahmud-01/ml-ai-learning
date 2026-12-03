# Day 39 — Anomaly detection, and the Part 4 checkpoint: the Anomaly service

[← Day page](README.md)

An **anomaly** is a row that does not look like the rest. Banks, networks and factories look for them: a card payment that is too big, a web request that is too strange, a sensor that goes wrong. Today you build detectors with **no labels**, learn how to judge them honestly, and finish Part 4 with a small **web service** (FastAPI) that scores new rows. The detector here works on **public network data**; the HRM project comes only in the final capstone.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [anomaly_tools.py](anomaly_tools.py): the data split, the injected anomalies, `precision_at_k` and `RobustZ`.
**Part 4 is unsupervised:** the detectors never see a label while they fit. The labels are used **only afterwards, to measure**. This day is also the **Part 4 checkpoint** (Days 34 to 39): section 7 turns the tools of Days 34, 35 and 37 into detectors, and [interview_notes.md](interview_notes.md) has the 20 questions of the whole Part.

---

## 1. The idea: find the rows that do not fit

**A story.** A guard watches a gate all day. Most visitors come in the morning, on foot, with a small bag. One night someone arrives at 3 a.m. with a cart. The guard was never taught "3 a.m. with a cart is bad". The guard **knows what usual looks like**, and sees that this is not.

**Definition:** **anomaly detection** (outlier detection) finds the rows that are **rare and different**. There are three kinds:

| Kind | Meaning | Example |
|---|---|---|
| **point** anomaly | one value is far from all others | a request of 54,540 bytes when the usual is 250 |
| **contextual** anomaly | each value is normal, but not this combination | a mild request that gets a huge answer |
| **collective** anomaly | a **group** of rows is strange together | 1,500 identical requests in a minute |

**Supervised or not?** If you have many labelled anomalies, train a **classifier** (Part 3): it works well for kinds you have seen. But anomalies are rare and always change, so we often have **few or no labels**. **Unsupervised** detection learns what is usual and flags the rest. **Semi-supervised** (novelty detection) learns from rows that are known to be normal.

**Why not accuracy?** If 1 row in 100 is an anomaly, a detector that says "normal" for everything has 99% accuracy and finds nothing (Day 20). We measure **how many true anomalies are in the alerts** and **how many alerts are false alarms**.

**Quick check:** a detector flags 50 rows. 10 are real anomalies, and there are 20 real anomalies in total. What are its precision and recall?

**Interview answer:**
> "Anomaly detection finds rows that are rare and different from the normal pattern. Anomalies are rare and keep changing, so labels are few, and I use unsupervised or semi-supervised methods and judge them by precision and recall of the alerts, never by accuracy."

---

## 2. The data and the rules

**The data:** the **KDD Cup 1999** network data, "http" part: 58,725 **connections to a web server**, 3 numbers each: `duration` (seconds), `src_bytes` (bytes sent by the client, the request) and `dst_bytes` (bytes sent back). scikit-learn already writes each as `log(x + 0.1)`, so 0 bytes becomes −2.30. The real labels say "normal" or an attack name. **We hide them while fitting and use them only to measure** (for example the precision of the alerts).

The split is Day 1 (seed 42): 41,107 training, 8,808 validation and 8,810 test rows. **No detector may use the test rows until section 11, and then only once.** In this book the test rows come from a separate function (`http_test()`), so earlier code cannot touch them.

```python
import numpy as np
from anomaly_tools import COLUMNS, http_split, http_train_labels

X, Xv, yv, kind_v = http_split()
kind_t = http_train_labels()                  # only for this count: no detector fits on it
print("training rows:", X.shape, "| validation rows:", Xv.shape, "| columns:", COLUMNS)
print("attacks hidden in the training rows:", int((kind_t != "normal").sum()), f"({np.mean(kind_t != 'normal'):.1%})")
for name, kinds in [("training", kind_t), ("validation", kind_v)]:
    print(name, "kinds:", {k: int(np.sum(kinds == k)) for k in np.unique(kinds)})
back = kind_t == "back"
print("'back' attacks: unique rows", len(np.unique(X[back], axis=0)), "of", int(back.sum()), "| request size in bytes: smallest", round(float(np.exp(X[back, 1].min()) - 0.1)), "| median", round(float(np.exp(np.median(X[back, 1])) - 0.1)))
print("normal rows with src_bytes above 9.0 (about 8,100 bytes):", int(np.sum((X[:, 1] > 9.0) & (kind_t == "normal"))))
```
```output
training rows: (41107, 3) | validation rows: (8808, 3) | columns: ['duration', 'src_bytes', 'dst_bytes']
attacks hidden in the training rows: 1520 (3.7%)
training kinds: {'back': 1515, 'ipsweep': 1, 'normal': 39587, 'phf': 3, 'satan': 1}
validation kinds: {'back': 334, 'normal': 8473, 'phf': 1}
'back' attacks: unique rows 56 of 1515 | request size in bytes: smallest 13140 | median 54540
normal rows with src_bytes above 9.0 (about 8,100 bytes): 2
```

Two facts decide the day. (1) The training rows are **not clean**: 3.7% of them are attacks, and almost all are the same attack, `back`: a very long request (a median of 54,540 bytes), repeated again and again, in only 56 different rows (a **collective** anomaly). Real data is like this: we do not know what is hidden in it. (2) In the validation set, 334 of the 335 attacks are `back`, and in the test set all 354 are `back`: we have almost no example of another kind.

![The training connections: request size against answer size, with the hidden attacks marked](plots/data_view.png)

The picture marks the hidden attacks (an orange cross) only **for you to see**. The big group at the right is one dense cluster of repeated rows (only 56 different ones).

**Quick check:** the training rows contain 3.7% attacks. Is this a problem for a detector that learns "usual"?

**Interview answer:**
> "I split first, hide the labels while fitting, and use them only to measure. Real training data is never perfectly clean, so I check how many anomalies could be inside it, because a common anomaly can look normal to the detector."

---

## 3. The first detectors: z-score and robust z-score, and the metrics

**z-score (Day 9).** For each column, `z = (x − mean) ÷ std`. A row is strange if one of its |z| is big, so the **row score is the biggest |z| over the columns**. **Robust z-score:** use the **median** and the **MAD** (median absolute deviation: the median of |x − median|) instead, `z = (x − median) ÷ (1.4826 × MAD)` (the factor 1.4826 makes the MAD comparable to the std for bell-shaped data). The mean and the std are pulled by the very outliers we look for. The median and the MAD are not.

**Precision@k and recall@k.** Sort the rows by score, take the top **k** as alerts. `precision@k` = true anomalies among the k alerts ÷ k. `recall@k` = true anomalies among the k alerts ÷ all true anomalies. By hand: scores 0.9, 0.8, 0.7, 0.4, 0.3, 0.2 and truth 1, 0, 1, 0, 1, 0. The top 3 hold 2 of the 3 anomalies: `P@3 = R@3 = 2 ÷ 3`. Two scores that do not depend on k: **AUC** (Day 20) and **average precision (AP)**, the area under the precision–recall curve, the better summary when anomalies are rare.

```python
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from anomaly_tools import RobustZ, http_split, precision_at_k, recall_at_k

truth, scores = [1, 0, 1, 0, 1, 0], [0.9, 0.8, 0.7, 0.4, 0.3, 0.2]
print("by hand P@3 = R@3 = 0.667 | code:", round(precision_at_k(truth, scores, 3), 3), round(recall_at_k(truth, scores, 3), 3))
X, Xv, yv, kind_v = http_split()
k = int(yv.sum())
print(f"src_bytes of the training rows: mean {X[:, 1].mean():.2f}, std {X[:, 1].std():.2f} | median {np.median(X[:, 1]):.2f}, MAD {1.4826 * np.median(np.abs(X[:, 1] - np.median(X[:, 1]))):.2f}")
print(f"{'method':14s}{'AUC':>7}{'AP':>7}{'P@k':>7}{'R@k':>7}   (k = {k}, the number of attacks)")
for name, score in [("z-score", np.abs((Xv - X.mean(axis=0)) / X.std(axis=0)).max(axis=1)), ("robust z", -RobustZ().fit(X).score_samples(Xv))]:
    print(f"{name:14s}{roc_auc_score(yv, score):7.3f}{average_precision_score(yv, score):7.3f}{precision_at_k(yv, score, k):7.3f}{recall_at_k(yv, score, k):7.3f}")
```
```output
by hand P@3 = R@3 = 0.667 | code: 0.667 0.667
src_bytes of the training rows: mean 5.73, std 1.05 | median 5.53, MAD 0.26
method            AUC     AP    P@k    R@k   (k = 335, the number of attacks)
z-score         0.993  0.835  0.818  0.818
robust z        0.999  0.979  0.979  0.979
```

The attacks are 3.7% of the training rows, so they pull the mean and the std of `src_bytes` (std 1.05 instead of about 0.3 without them). The z-score of an attack becomes smaller, and **normal rows with a very long duration rise above many attacks** (AP 0.835). The robust z-score does not care about 3.7% of outliers: **AP 0.979**. A simple, old method is a strong baseline: always try it first.

**Quick check:** the values are 1, 2, 3, 4, 100. Which is bigger, the std or 1.4826 × MAD? Which one would you trust to describe the usual spread?

**Interview answer:**
> "The z-score measures how many standard deviations a value is from the mean. The mean and std are themselves pulled by outliers, so I prefer the median and MAD for a robust version. I judge the alerts with precision@k, recall@k and average precision, not accuracy."

---

## 4. Isolation Forest

**The idea.** Anomalies are **few and different**, so they are **easy to isolate**. Cut the data with **random** questions ("is src_bytes < 7.3?"). A normal row sits in a crowd: it needs many cuts to be alone. An anomaly sits apart: one or two cuts are enough. The **path length** `h(x)` (the number of cuts to isolate x) is **short for anomalies**. This is the random-cut idea of Extra Trees (Day 29), used without labels.

**The steps** (Liu, Ting and Zhou, 2008):
1. Draw a small random sample of `ψ` rows (psi, default 256) and build a tree: pick a **random column**, pick a **random cut** between its smallest and biggest value, split, and repeat until a row is alone (or the depth limit `⌈log₂ ψ⌉`).
2. Build many trees (100 or 300), each with its own sample. For a row, take the **average path length** `E[h(x)]` over the trees. If a leaf still holds `m` rows, add `c(m)`, the usual path of the missing cuts.

**New maths: the average path and the score.** In a tree of `n` rows, a typical row needs about `c(n)` cuts (the same as an unsuccessful search in a binary tree):

```text
c(n) = 2 (ln(n − 1) + 0.5772) − 2 (n − 1) ÷ n      (0.5772 is Euler's constant; c(2) = 1, c(1) = 0)
s(x, n) = 2 ^ ( − E[h(x)] ÷ c(n) )                  s is between 0 and 1: near 1 = anomaly, below 0.5 = normal
```

**By hand, 6 points** 1, 2, 3, 4, 5, 20. One random tree: the first cut falls at 12.3 (random, between 1 and 20), so **20 is alone after 1 cut** (h = 1). For 3 the cuts could be 12.3, then 2.6, then 4.2, then 3.4: **4 cuts**. Now `c(6) = 2 × (ln 5 + 0.5772) − 2 × 5 ÷ 6 = 2 × 2.1867 − 1.6667 = 2.7066`.

```text
E[h] = 1     →  s = 2^(−1 ÷ 2.7066)  = 2^(−0.3695) = 0.774      (isolated at once: an anomaly)
E[h] = 3.4   →  s = 2^(−1.256)       = 0.419                     (a row in the crowd; E[h] = c(n) gives exactly 0.5)
```

We check the equation against scikit-learn's **own** trees, then build the whole forest from scratch.

```python
import numpy as np
from sklearn.ensemble import IsolationForest
from anomaly_tools import http_split

def c_factor(n):
    return 0.0 if n <= 1 else 1.0 if n == 2 else 2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n

print("c(2), c(6), c(256) =", [round(float(c_factor(n)), 4) for n in (2, 6, 256)])
X, Xv, yv, kind_v = http_split()
iso = IsolationForest(n_estimators=100, random_state=0).fit(X)
rows, total = Xv[:6], np.zeros(6)
for tree, columns in zip(iso.estimators_, iso.estimators_features_):
    leaf = tree.apply(rows[:, columns])
    cuts = np.asarray(tree.decision_path(rows[:, columns]).sum(axis=1)).ravel() - 1          # cuts made on the way down
    total += cuts + np.array([c_factor(m) for m in tree.tree_.n_node_samples[leaf]])         # + c(m) for the rows left in the leaf
score = 2 ** (-(total / len(iso.estimators_)) / c_factor(iso.max_samples_))
print("my formula equals minus score_samples:", bool(np.allclose(score, -iso.score_samples(rows))), "| first scores:", score.round(3))
```
```output
c(2), c(6), c(256) = [1.0, 2.7066, 10.2448]
my formula equals minus score_samples: True | first scores: [0.431 0.469 0.446 0.522 0.416 0.476]
```

```python
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from anomaly_tools import http_split

def c_factor(n):
    return 0.0 if n <= 1 else 1.0 if n == 2 else 2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n

def build(rows, depth, limit, rng):
    varies = np.where(rows.max(axis=0) > rows.min(axis=0))[0]
    if depth >= limit or len(rows) <= 1 or len(varies) == 0:
        return {"size": len(rows)}                                  # a leaf
    j = rng.choice(varies)                                          # a random column that still varies
    cut = rng.uniform(rows[:, j].min(), rows[:, j].max())           # a random cut
    left = rows[:, j] < cut
    return {"column": j, "cut": cut, "left": build(rows[left], depth + 1, limit, rng), "right": build(rows[~left], depth + 1, limit, rng)}

def path_length(tree, x):
    depth = 0
    while "column" in tree:
        tree = tree["left"] if x[tree["column"]] < tree["cut"] else tree["right"]
        depth += 1
    return depth + c_factor(tree["size"])

def my_isolation_scores(train, X, n_trees=100, psi=256, seed=0):
    rng = np.random.default_rng(seed)
    limit = int(np.ceil(np.log2(psi)))
    trees = [build(train[rng.choice(len(train), psi, replace=False)], 0, limit, rng) for _ in range(n_trees)]
    mean_depth = np.array([np.mean([path_length(tree, x) for tree in trees]) for x in X])
    return 2 ** (-mean_depth / c_factor(psi))

six = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [20.0]])        # the 6 points of the hand example
print("6 points, s =", my_isolation_scores(six, six, n_trees=300, psi=6).round(2))
X, Xv, yv, kind_v = http_split()
mine = my_isolation_scores(X, Xv[:3000])
theirs = -IsolationForest(n_estimators=100, random_state=0).fit(X).score_samples(Xv[:3000])
print("first 3000 validation rows | AUC mine:", round(roc_auc_score(yv[:3000], mine), 3), "| sklearn:", round(roc_auc_score(yv[:3000], theirs), 3),
      "| rank agreement (Spearman):", round(float(spearmanr(mine, theirs)[0]), 2))
```
```output
6 points, s = [0.49 0.4  0.38 0.39 0.46 0.73]
first 3000 validation rows | AUC mine: 0.992 | sklearn: 0.993 | rank agreement (Spearman): 0.96
```

The first block shows that the equation is exactly scikit-learn's. The second shows our own forest: the point 20 gets the highest score, and on the real rows our scores and scikit-learn's **rank the rows in nearly the same order** (they cannot be equal: the random cuts differ).

**Settings.** `n_estimators` (more trees, a steadier score), `max_samples` (ψ, default 256: **small samples often work well**, because anomalies stay few inside each sample), `contamination` (the share to flag, section 9). **Good for:** many columns and big tables, with no distance calculation. **Weak when:** an anomaly hides **inside a dense group** of identical rows (section 7).

**Quick check:** `c(2) = 1`. What does that mean for a tree whose leaf holds 2 identical rows?

**Interview answer:**
> "Isolation Forest builds trees with random cuts. Anomalies are few and different, so they are isolated in fewer cuts. The score is two to the power of minus the average path length divided by c of n, so a short path gives a score near one. It needs no distances and no labels."

---

## 5. Local Outlier Factor (LOF)

**The idea.** A row is strange if it lives in a **thinner crowd than its neighbours**. A farm house is normal in the countryside and strange in a busy town: **local density** matters, not the distance alone.

**New maths** (k = the number of neighbours):
- `k-dist(o)`: the distance from `o` to its k-th nearest neighbour.
- **reachability distance** `reach(p, o) = max(k-dist(o), d(p, o))`: the distance from `p` to `o`, but never less than `o`'s own neighbourhood size.
- **local reachability density** `lrd(p) = 1 ÷ (mean of reach(p, o) over the k neighbours o of p)`: big when the neighbours are close.
- **`LOF(p) = (mean of lrd(o) over the neighbours of p) ÷ lrd(p)`**: the local density of the neighbours divided by the density of `p`. About **1 = like its neighbours**; **much bigger than 1 = an outlier**.

**By hand** (k = 2, points 0, 1, 2, 3 and 10). The two nearest neighbours of 10 are 3 and 2 (distances 7 and 8), and their `k-dist` is 2 and 1, so `reach = max(2, 7) = 7` and `max(1, 8) = 8`: `lrd(10) = 1 ÷ 7.5 = 0.133`. For the points 0 to 3 every `reach` is 1 or 2, the mean is 1.5, and `lrd = 0.667`. The neighbours of 10 have `lrd = 0.667`, so **`LOF(10) = 0.667 ÷ 0.133 = 5`**. The four other points have `LOF = 1`.

```python
import numpy as np
from sklearn.neighbors import LocalOutlierFactor

def local_outlier_factor(X, k):
    n = len(X)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(D, np.inf)                                   # a point is not its own neighbour
    nearest = np.argsort(D, axis=1)[:, :k]                        # the k nearest neighbours of each point
    k_dist = D[np.arange(n), nearest[:, -1]]
    reach = np.maximum(k_dist[nearest], D[np.arange(n)[:, None], nearest])      # reach(p, o) = max(k-dist(o), d(p, o))
    lrd = 1 / reach.mean(axis=1)
    return lrd[nearest].mean(axis=1) / lrd

line = np.array([[0.0], [1.0], [2.0], [3.0], [10.0]])            # the hand example
print("by hand 1, 1, 1, 1, 5 | mine:", local_outlier_factor(line, 2).round(2))
rng = np.random.default_rng(0)                                   # made up: a cloud of 300 points and 5 far points
cloud = np.vstack([rng.normal(0, 1, (300, 2)), rng.uniform(5, 8, (5, 2))])
library = -LocalOutlierFactor(n_neighbors=20).fit(cloud).negative_outlier_factor_
print("same as scikit-learn on 305 points:", bool(np.allclose(local_outlier_factor(cloud, 20), library)), "| biggest LOF:", round(float(library.max()), 1), "| median LOF:", round(float(np.median(library)), 2))
```
```output
by hand 1, 1, 1, 1, 5 | mine: [1. 1. 1. 1. 5.]
same as scikit-learn on 305 points: True | biggest LOF: 7.7 | median LOF: 1.04
```

Now the real data. **`novelty=True`** lets `LocalOutlierFactor` score **new** rows (the default only scores the rows it was fitted on).

```python
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from anomaly_tools import RULE_LIMIT, http_split

X, Xv, yv, kind_v = http_split()
for title, rows in [("fitted on all training rows", X), ("fitted on rows below the rule limit", X[X[:, 1] <= RULE_LIMIT])]:
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(rows)
    print(f"{title:38s} AUC on the validation rows: {roc_auc_score(yv, -lof.score_samples(Xv)):.3f}")
```
```output
fitted on all training rows            AUC on the validation rows: 0.266
fitted on rows below the rule limit    AUC on the validation rows: 0.999
```

LOF fitted on the contaminated rows has an **AUC far below 0.5**: it ranks the attacks as the **most normal** rows. The 1,515 `back` rows are a **tight, dense group**, and LOF is built to find rows that are **less** dense than their neighbours. Inside a dense group, `LOF ≈ 1`. This is **masking**: a common anomaly hides itself. Fitted on rows without that group, LOF finds the attacks easily. (With many identical rows, scikit-learn also warns that duplicates give unreliable densities.)

**Quick check:** all LOF values of a dataset are about 1. What does that say?

**Interview answer:**
> "LOF compares the local density of a point with the local density of its neighbours. A value near one means the point is like its neighbours, and a value much bigger than one means it is in a thinner area. It finds local outliers, but a dense group of anomalies looks normal to it."

---

## 6. One-Class SVM

**The idea.** A One-Class SVM (Day 25) draws a **boundary around the usual data** in a kernel space. Rows **outside** are anomalies. The main settings are `nu` (about the **share of training rows allowed outside**) and the kernel (`rbf` with its `gamma`, as in Day 25). It needs **scaled** columns, and its training time grows about like `n²`, so we fit it on a **random sample of 5,000 rows**.

```python
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from anomaly_tools import http_split

X, Xv, yv, kind_v = http_split()
sample = X[np.random.default_rng(0).choice(len(X), 5000, replace=False)]
scaler = StandardScaler().fit(sample)
for nu in [0.01, 0.03, 0.1]:
    svm = OneClassSVM(nu=nu, gamma="scale").fit(scaler.transform(sample))
    score = -svm.score_samples(scaler.transform(Xv))
    print(f"nu {nu}: AUC {roc_auc_score(yv, score):.3f} | AP {average_precision_score(yv, score):.3f} | validation rows outside the boundary: {np.mean(svm.predict(scaler.transform(Xv)) == -1):.1%}")
```
```output
nu 0.01: AUC 0.990 | AP 0.770 | validation rows outside the boundary: 4.8%
nu 0.03: AUC 0.973 | AP 0.571 | validation rows outside the boundary: 2.8%
nu 0.1: AUC 0.924 | AP 0.326 | validation rows outside the boundary: 11.3%
```

`nu` is about the share of the **training** rows that may lie outside the boundary. On new rows the share can be different (4.8%, 2.8% and 11.3% here): it depends on how well the boundary fits. `nu` is the SVM's version of the `contamination` of section 9. Here a small `nu` is best.

**Quick check:** you know that about 1% of the rows are anomalies. Which `nu` do you start with?

**Interview answer:**
> "A One-Class SVM learns a boundary around the normal data. Rows outside the boundary are anomalies. Nu is about the share of training rows allowed outside. It needs scaled columns and is slow on big tables, so I use it on a sample or for small data."

---

## 7. Checkpoint: the tools of Part 4 as detectors

Each earlier tool of Part 4 can be turned into an anomaly **score**: K-Means (Day 34): the **distance to the nearest centre**. Gaussian mixture (Day 35): the **minus log-likelihood**. DBSCAN (Day 35) gives the same idea as noise points. PCA (Day 37): the **reconstruction error**. Same data, the same rule (fit on the training rows, labels only to measure):

```python
import warnings
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from anomaly_tools import http_split, precision_at_k

warnings.filterwarnings("ignore")
X, Xv, yv, kind_v = http_split()
scaler = StandardScaler().fit(X)
A, B = scaler.transform(X), scaler.transform(Xv)
sample = np.random.default_rng(0).choice(len(X), 5000, replace=False)
pca = PCA(2).fit(A)
detectors = {
    "Isolation Forest (Day 39)": -IsolationForest(n_estimators=300, random_state=0).fit(X).score_samples(Xv),
    "LOF, 20 neighbours (39)": -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(X).score_samples(Xv),
    "One-Class SVM, nu 0.03 (39)": -OneClassSVM(nu=0.03, gamma="scale").fit(A[sample]).score_samples(B),
    "K-Means distance, k = 8 (34)": KMeans(8, n_init=10, random_state=0).fit(A).transform(B).min(axis=1),
    "Gaussian mixture, 3 parts (35)": -GaussianMixture(3, random_state=0).fit(A).score_samples(B),
    "PCA error, 2 axes of 3 (37)": ((B - pca.inverse_transform(pca.transform(B))) ** 2).sum(axis=1),
}
k = int(yv.sum())
print(f"{'detector (day)':32s}{'AUC':>7}{'AP':>7}{'P@k':>7}")
for name, score in detectors.items():
    print(f"{name:32s}{roc_auc_score(yv, score):7.3f}{average_precision_score(yv, score):7.3f}{precision_at_k(yv, score, k):7.3f}")
```
```output
detector (day)                      AUC     AP    P@k
Isolation Forest (Day 39)         0.993  0.826  0.824
LOF, 20 neighbours (39)           0.266  0.054  0.018
One-Class SVM, nu 0.03 (39)       0.972  0.567  0.284
K-Means distance, k = 8 (34)      0.026  0.042  0.021
Gaussian mixture, 3 parts (35)    0.036  0.047  0.036
PCA error, 2 axes of 3 (37)       0.989  0.883  0.896
```

Read it with the AP of section 3 (z-score 0.835, robust z 0.979):
- **K-Means, the Gaussian mixture and LOF have an AUC below 0.5.** They all learn the **dense group of attacks** as a cluster (a centre, a Gaussian part, a dense area), so the attacks are the most "usual" rows. **Any detector that learns the usual from data learns a common anomaly as usual.**
- The PCA error (AP 0.883) is above the plain z-score (0.835), the Isolation Forest (0.826) is level with it, and both are below the robust z-score (0.979). A simple, **robust** statistic won on this data. The complex methods are not bad: **contaminated training data** is the enemy. Section 8 removes the common attack from the training rows and tests the detectors on anomalies **that they have never seen**.

**Quick check:** the Gaussian mixture has an AUC of 0.04. Is its score useless?

**Interview answer:**
> "Clustering tools can be detectors: the distance to the nearest centre, the log-likelihood of a mixture, the reconstruction error of PCA, or the noise points of DBSCAN. But they learn what is common in the training data, so a frequent anomaly looks normal. I clean the training data or use robust methods."

---

## 8. Test with known anomalies: inject them

With no labels for the unknown anomalies, we **make** some and see whether the detector finds them. This is the standard way to test a detector for the kinds of anomalies we **fear** but have never seen.

**Step 1 (the known attack).** `back` is easy to describe: a request above 8,100 bytes (`src_bytes > 9.0`). We wrote this limit after we saw the `back` rows in section 2, like an analyst who already knows an attack. A **rule** catches it, and we use the rule to **clean the training rows** (1,517 rows removed, 1,515 of them attacks). **Step 2 (unknown kinds).** We inject 120 made-up anomalies into the **normal validation rows**, 60 of each kind: a **spike** (a big request below the rule limit: `src_bytes` 8.0 to 8.9) and a **corner** (a mild request and a big answer: 5.9 to 6.1 and 10.3 to 11.3; each column is inside the normal range, but this pair is very rare, a **contextual** anomaly). A good detector puts them in its **top 120**.

```python
import warnings
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from anomaly_tools import RULE_LIMIT, RobustZ, http_split, inject

warnings.filterwarnings("ignore")
X, Xv, yv, kind_v = http_split()
clean = X[X[:, 1] <= RULE_LIMIT]
normal_val = Xv[(Xv[:, 1] <= RULE_LIMIT) & (yv == 0)]
injected, kind = inject(normal_val)
rows = np.vstack([normal_val, injected])
is_injected = np.r_[np.zeros(len(normal_val), bool), np.ones(len(injected), bool)]
scaler = StandardScaler().fit(clean)
sample = np.random.default_rng(0).choice(len(clean), 5000, replace=False)
scores = {
    "z-score": np.abs((rows - clean.mean(axis=0)) / clean.std(axis=0)).max(axis=1),
    "robust z": -RobustZ().fit(clean).score_samples(rows),
    "Isolation Forest": -IsolationForest(n_estimators=300, random_state=0).fit(clean).score_samples(rows),
    "LOF": -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(clean).score_samples(rows),
    "One-Class SVM": -OneClassSVM(nu=0.03, gamma="scale").fit(scaler.transform(clean[sample])).score_samples(scaler.transform(rows)),
    "K-Means distance": KMeans(8, n_init=10, random_state=0).fit(scaler.transform(clean)).transform(scaler.transform(rows)).min(axis=1),
}
print("training rows after the rule:", len(clean), "| normal validation rows:", len(normal_val), "| injected:", len(injected))
print(f"{'detector':20s}{'spikes in the top 120':>23}{'corners in the top 120':>24}")
for name, score in scores.items():
    top = np.argsort(-score)[:120]
    hit = top[is_injected[top]] - len(normal_val)
    print(f"{name:20s}{int(np.sum(kind[hit] == 0)):>20d}/60{int(np.sum(kind[hit] == 1)):>21d}/60")
```
```output
training rows after the rule: 39590 | normal validation rows: 8473 | injected: 120
detector              spikes in the top 120  corners in the top 120
z-score                               60/60                    0/60
robust z                              60/60                    1/60
Isolation Forest                       9/60                   52/60
LOF                                   60/60                   22/60
One-Class SVM                         60/60                    1/60
K-Means distance                      60/60                    8/60
```

![How many injected anomalies each detector finds in its top 120 alerts](plots/injected.png)

**Each detector sees a different kind.** The **spike** is far from the usual in **one** column: z-score, robust z, LOF, the SVM and K-Means find all 60, but the Isolation Forest finds only 9. Its list is led by real unusual traffic: at the 0.3% budget, its 24 false alarms are long connections and empty requests (section 11). A spike is odd in only **one** of the 3 columns, so (probably) most random cuts do not separate it. The **corner** is mild in each column and rare **together**: the z-score finds 0 (every |z| is small), and the Isolation Forest finds most (the corner is a sparse region, and random cuts isolate it). **No single detector finds everything**, so a service uses a **rule for what we know** and a **model for what we do not know**.

**Quick check:** why does the z-score miss the corner anomalies, although both columns are a little unusual?

**Interview answer:**
> "With no labels for unknown anomalies, I inject made-up anomalies of the kinds I fear into held-out normal rows, and measure how many a detector puts in its top alerts. Different detectors find different kinds: z-scores see one extreme column, Isolation Forest sees rare combinations. So I combine rules and models."

---

## 9. The `contamination` parameter, and the alert budget

`contamination` is **the share of rows that the detector will flag**. It sets the **threshold** on the score: the flagged rows are those above the `(1 − contamination)` quantile of the training scores. It is **not** a learned truth about the data. Two traps:

```python
import warnings
import numpy as np
from sklearn.ensemble import IsolationForest
from anomaly_tools import RULE_LIMIT, http_split, inject

warnings.filterwarnings("ignore")
X, Xv, yv, kind_v = http_split()
auto = IsolationForest(n_estimators=100, random_state=0).fit(X)
print(f"default contamination='auto', trained on all rows: flags {np.mean(auto.predict(Xv) == -1):.1%} of the validation rows (real attacks: {yv.mean():.1%})")
clean = X[X[:, 1] <= RULE_LIMIT]
normal_val = Xv[(Xv[:, 1] <= RULE_LIMIT) & (yv == 0)]
injected, kind = inject(normal_val)
for c in [0.01, 0.04, 0.05]:                                      # the same model, trained on all rows, with other contaminations
    flagged = np.mean(IsolationForest(n_estimators=100, random_state=0, contamination=c).fit(X).predict(Xv) == -1)
    print(f"  trained on all rows, contamination {c}: flags {flagged:.1%} of the validation rows")
iso = IsolationForest(n_estimators=300, random_state=0).fit(clean)
train_score, normal_score, inj_score = -iso.score_samples(clean), -iso.score_samples(normal_val), -iso.score_samples(injected)
print("contamination   false alarms (of", len(normal_val), "normal rows)   spikes found   corners found")
for c in [0.001, 0.003, 0.01, 0.03, 0.1]:
    threshold = np.quantile(train_score, 1 - c)
    print(f"{c:13.3f}   {int(np.sum(normal_score >= threshold)):>24d}   {int(np.sum((inj_score >= threshold) & (kind == 0))):>12d}   {int(np.sum((inj_score >= threshold) & (kind == 1))):>13d}")
```
```output
default contamination='auto', trained on all rows: flags 12.8% of the validation rows (real attacks: 3.8%)
  trained on all rows, contamination 0.01: flags 0.9% of the validation rows
  trained on all rows, contamination 0.04: flags 0.9% of the validation rows
  trained on all rows, contamination 0.05: flags 5.0% of the validation rows
contamination   false alarms (of 8473 normal rows)   spikes found   corners found
        0.001                         10              0               1
        0.003                         24              0              25
        0.010                         80             15              55
        0.030                        262             60              60
        0.100                        834             60              60
```

![False alarms and injected anomalies found, for different alert rates](plots/contamination.png)

- **Trap 1: the default.** With `contamination="auto"` the threshold is a fixed number from the paper (an offset of −0.5), not the share of your data. Here it flags 12.8% of the validation rows, 3 to 4 times more than the real attack share (3.8%), and most of the alerts are false.
- **Trap 2: it is a choice, not a fact.** In the table, each step down (a bigger `contamination`) costs more **false alarms** (the false-alarm column) and finds more of the unknown anomalies. At 0.003 we get 24 false alarms, 1 in 350 normal rows, and find 25 of 60 corners and no spike. At 0.03 we find all of both kinds, with 262 false alarms. **The right value is an alert budget**: how many alerts can a person read, and how bad is a missed anomaly (Day 22)? We take **0.003** here.
- **Trap 3: dirty training rows.** The tight group of attacks gets a block of **equal** scores, so the alerts do not grow smoothly (the first three lines): 0.01 and 0.04 flag the same 0.9% of the rows, and 0.05 jumps to the whole block.

**Quick check:** the team can read 20 alerts a day, and 10,000 connections arrive. What `contamination` do you set?

**Interview answer:**
> "Contamination is the share of rows the detector flags, so it sets the threshold. It is not learned from the data. I choose it as an alert budget, from how many alerts people can check and what a miss costs, and I check it on injected or labelled examples. I never trust the default."

---

## 10. The improve ladder: z-score → Isolation Forest → clean + rule

Every version is scored on the **real validation rows** with the labels: how many alerts, their **precision**, the **recall** of the real attacks, and F1. The last two columns are the injection test of section 8 (spikes and corners in the **top 120**).

```python
import warnings
import numpy as np
from sklearn.ensemble import IsolationForest
from anomaly_tools import RULE_LIMIT, RobustZ, http_split, inject

warnings.filterwarnings("ignore")
X, Xv, yv, kind_v = http_split()
clean = X[X[:, 1] <= RULE_LIMIT]
normal_val = Xv[(Xv[:, 1] <= RULE_LIMIT) & (yv == 0)]
injected, kind = inject(normal_val)
rows = np.vstack([normal_val, injected])
def found(top):                                                   # how many injected rows are among these alerts: (spikes, corners)
    hit = top[top >= len(normal_val)] - len(normal_val)
    return int(np.sum(kind[hit] == 0)), int(np.sum(kind[hit] == 1))
def real_scores(flag):
    hit = int(np.sum(flag & (yv == 1)))
    precision, recall = hit / max(int(flag.sum()), 1), hit / int(yv.sum())
    return f"{int(flag.sum()):>6d}{precision:>10.3f}{recall:>8.3f}{2 * precision * recall / (precision + recall):>7.3f}"

mu, sd = X.mean(axis=0), X.std(axis=0)
robust = RobustZ().fit(X)
iso_all = IsolationForest(n_estimators=300, random_state=0).fit(X)
iso_clean = IsolationForest(n_estimators=300, random_state=0).fit(clean)
limit_all = np.quantile(-iso_all.score_samples(X), 1 - 0.05)
limit_clean = np.quantile(-iso_clean.score_samples(clean), 1 - 0.003)
rule = lambda A: A[:, 1] > RULE_LIMIT
top120 = lambda score: np.argsort(-score)[:120]
print(f"{'version':42s}{'alerts':>6}{'precision':>10}{'recall':>8}{'F1':>7}   (spikes, corners) found")
rungs = [
    ("V1 z-score, |z| >= 3", np.abs((Xv - mu) / sd).max(axis=1) >= 3, found(top120(np.abs((rows - mu) / sd).max(axis=1)))),
    ("V2 robust z, |z| >= 3.5", -robust.score_samples(Xv) >= 3.5, found(top120(-robust.score_samples(rows)))),
    ("V3 Isolation Forest, all rows, c = 0.05", -iso_all.score_samples(Xv) >= limit_all, found(top120(-iso_all.score_samples(rows)))),
    ("V4a the rule only: src_bytes > 9.0", rule(Xv), found(np.where(rule(rows))[0])),
    ("V4 rule + Isolation Forest on clean rows", rule(Xv) | (-iso_clean.score_samples(Xv) >= limit_clean), found(top120(-iso_clean.score_samples(rows)))),
]
for name, flag, inside in rungs:
    print(f"{name:42s}{real_scores(flag)}   {inside}")
```
```output
version                                   alerts precision  recall     F1   (spikes, corners) found
V1 z-score, |z| >= 3                         407     0.821   0.997  0.900   (25, 10)
V2 robust z, |z| >= 3.5                      400     0.838   1.000  0.912   (60, 1)
V3 Isolation Forest, all rows, c = 0.05      442     0.756   0.997  0.860   (10, 43)
V4a the rule only: src_bytes > 9.0           334     1.000   0.997  0.999   (0, 0)
V4 rule + Isolation Forest on clean rows     358     0.933   0.997  0.964   (9, 52)
```

Read the ladder:
- **V1 and V2** are strong on the real attacks (F1 0.90 and 0.91): the robust z-score has the better recall and finds all the spikes. The plain z-score finds only 25 of 60 spikes: the attacks in the training rows have inflated its standard deviation. Neither finds many corners.
- **V3** (Isolation Forest on all rows, with `c = 0.05`, close to the real attack share) has a lower F1 on the real attacks (0.86). We chose `c` with the validation labels, so this is its **best** case, and it is still behind V2. It finds corners but few spikes. With the default `auto` setting it is much worse: it flags 12.8% of the rows (section 9), so its precision is about 0.3 (F1 about 0.46).
- **V4a, the rule alone**, is perfect on the **known** attack (precision 1.000, recall 0.997: the one missed attack is the `phf` row) and finds **none** of the injected anomalies. It is blind to everything it was not written for.
- **V4, rule plus model**, has the highest F1 of the **learned** versions, and it finds 52 of the 60 corners. Its price: the model adds 24 false alarms (section 11). On the real labels of this validation set the rule alone has the better F1, because this set has almost no real attack except `back`. The model is **insurance** for kinds that did not happen yet, and the injection test is how we check that the insurance works.

**Quick check:** on the real labels the rule alone has the best F1. Why do we still keep the model in V4?

**Interview answer:**
> "I improve step by step: a z-score baseline, a robust version, Isolation Forest, then a combination of rules for the known patterns and a model for the unknown ones, with the contamination chosen as an alert budget. I judge each step with precision and recall on the real labels, and with injected anomalies for the unknown kinds."

---

## 11. Error analysis, and the one test check

**False alarms.** What do the model's false alarms (V4) look like? We list the normal validation rows that the Isolation Forest flags.

```python
import warnings
import numpy as np
from sklearn.ensemble import IsolationForest
from anomaly_tools import COLUMNS, RULE_LIMIT, http_split

warnings.filterwarnings("ignore")
X, Xv, yv, kind_v = http_split()
clean = X[X[:, 1] <= RULE_LIMIT]
iso = IsolationForest(n_estimators=300, random_state=0).fit(clean)
threshold = np.quantile(-iso.score_samples(clean), 1 - 0.003)
alarm = (Xv[:, 1] <= RULE_LIMIT) & (-iso.score_samples(Xv) >= threshold) & (yv == 0)
rows = Xv[alarm]
long, big, empty = rows[:, 0] > 0, rows[:, 2] > 10, (rows[:, 1] < 0) | (rows[:, 2] < 0)
print("false alarms of the model:", int(alarm.sum()), "of", int(np.sum((Xv[:, 1] <= RULE_LIMIT) & (yv == 0))), "normal rows")
print("a long connection (duration above 0: 1 second or more):", int(long.sum()), "| a very big answer (dst_bytes above 10: 22,000 bytes):", int(big.sum()))
print("an empty request or answer (0 bytes):", int(empty.sum()), "| none of these:", int((~(long | big | empty)).sum()))
```
```output
false alarms of the model: 24 of 8473 normal rows
a long connection (duration above 0: 1 second or more): 17 | a very big answer (dst_bytes above 10: 22,000 bytes): 1
an empty request or answer (0 bytes): 7 | none of these: 0
```

Most false alarms (17 of 24) are **long connections**, 7 have an **empty request or answer** (0 bytes), and 1 has a very big answer (a row can be in two lists). They are **real traffic that is simply unusual**, not mistakes of the code: they are the **price of any detector** for the 0.3% of the rows that are rare but harmless. The fix is **context** (a person looks, or another rule says "long connections from this address are normal") and **feedback** (the people who close the alerts tell us which kinds to ignore).

**The one test check.** The detector, the contamination (0.003), and the rule are chosen. We open the **test rows once**:

```python
import warnings
import numpy as np
from sklearn.ensemble import IsolationForest
from anomaly_tools import RULE_LIMIT, http_split, http_test

warnings.filterwarnings("ignore")
X, Xv, yv, kind_v = http_split()
clean = X[X[:, 1] <= RULE_LIMIT]
iso = IsolationForest(n_estimators=300, random_state=0).fit(clean)
threshold = np.quantile(-iso.score_samples(clean), 1 - 0.003)
Xt, yt = http_test()
flag = (Xt[:, 1] > RULE_LIMIT) | (-iso.score_samples(Xt) >= threshold)
hit = int(np.sum(flag & (yt == 1)))
print(f"test rows: {len(yt)} | attacks: {int(yt.sum())} | alerts: {int(flag.sum())} | true alerts: {hit} | precision {hit / flag.sum():.3f} | recall {hit / yt.sum():.3f}")
```
```output
test rows: 8810 | attacks: 354 | alerts: 374 | true alerts: 354 | precision 0.947 | recall 1.000
```

On the test rows the service finds **all 354 attacks** with 20 false alarms (precision 0.947). This is as good as the validation result, and we do not tune anything after seeing it. **But** all the test attacks are `back`, the kind that the rule was written for. The test does **not** show how the model handles a new kind: that is what the injection test of section 8 is for.

**Quick check:** the test set has one attack kind only (`back`). Can we say that the model will find new kinds in production?

**Interview answer:**
> "I look at the false alarms to see what they have in common. They are often real but unusual events, and context or feedback can reduce them. I open the test rows once, at the end, and report the result as it is, also when the test set cannot show how the model handles new kinds."

---

## 12. The Anomaly service: FastAPI and a test

An **API** lets other programs ask your model for an answer (Day 15). Our **Anomaly service** has one endpoint, `POST /score`: it receives connections and returns, for each, the **anomaly score**, the **rules that fired**, and an **alert** flag.

The steps: **(1)** train once on the clean training rows, and save the model, the threshold (0.003) and the rule limit; **(2)** the server loads them at start-up, not for each request; **(3)** for each request, check that **every** row has the 3 columns (the web status 422 means "the request has a problem", we send it if not), score it, apply the rule; **(4)** the alert is **on** when the score is at or above the threshold **or** a rule fires.

The code is in [app.py](app.py) (the server) and [train_model.py](train_model.py) (the training). `TestClient` calls the app **inside Python**, so we can test it without a server:

```python
import warnings
import numpy as np
from fastapi.testclient import TestClient
from sklearn.ensemble import IsolationForest
from anomaly_tools import COLUMNS, RULE_LIMIT, http_split
from app import build_app

warnings.filterwarnings("ignore")
X, Xv, yv, kind_v = http_split()
clean = X[X[:, 1] <= RULE_LIMIT]
model = IsolationForest(n_estimators=300, random_state=0).fit(clean)
threshold = float(np.quantile(-model.score_samples(clean), 1 - 0.003))
client = TestClient(build_app(model, COLUMNS, threshold, {"src_bytes": RULE_LIMIT}))
usual = dict(zip(COLUMNS, Xv[yv == 0][0].round(2).tolist()))
corner = {"duration": -2.3, "src_bytes": 6.1, "dst_bytes": 11.6}
huge = {"duration": -2.3, "src_bytes": 10.9, "dst_bytes": 9.0}
answer = client.post("/score", json={"rows": [usual, corner, huge]})
print(answer.status_code, "| alerts:", answer.json()["alert"], "| rules:", answer.json()["rules"])
print("scores:", [round(s, 2) for s in answer.json()["scores"]], "| the alert threshold:", round(threshold, 2))
print("a missing column:", client.post("/score", json={"rows": [{"duration": 0.0}]}).status_code, "| no rows:", client.post("/score", json={"rows": []}).status_code)

def test_service():                                                   # the pytest of the checkpoint
    body = client.post("/score", json={"rows": [usual, huge]}).json()
    assert body["alert"] == [False, True] and body["rules"] == [[], ["src_bytes"]]
    assert np.allclose(body["scores"], -model.score_samples(np.array([list(usual.values()), list(huge.values())])), atol=1e-4)
    assert client.post("/score", json={"rows": [{"duration": 0.0}]}).status_code == 422

test_service()
print("test passed")
```
```output
200 | alerts: [False, True, True] | rules: [[], [], ['src_bytes']]
scores: [0.44, 0.73, 0.65] | the alert threshold: 0.7
a missing column: 422 | no rows: 422
test passed
```

Read the answer: the usual row has no alert (score 0.44). The **corner** row is flagged by the model (0.73 is above 0.70). The **huge** row is flagged by the **rule** only: its model score (0.65) is **below** the threshold. The forest was trained on requests up to 9.0, so a request of 10.9 is isolated no faster than one of 9.0: a learned detector is weak **outside the range it has seen**, and a rule is not. This is why the service has both.

To run the real server (these are terminal commands; the checker does not run them, because the server keeps running):

```text
..\..\..\..\venv\Scripts\python.exe train_model.py                  (once, from this day folder: it saves anomaly_model.joblib)
..\..\..\..\venv\Scripts\python.exe -m uvicorn app:server --factory  (then open http://127.0.0.1:8000/docs and try POST /score)
```

This is a **learning** server. A real service also needs a login, limits on the size of a request, logging, and **monitoring** of the alert rate (if it jumps from 0.3% to 5%, the data or the world has changed). Load only joblib files that you made: they can run code.

**Quick check:** why does the service return the **rules that fired**, and not only a yes or no?

**Interview answer:**
> "The service loads the trained model once, validates every row, scores it, applies the rules and returns the score, the rules that fired and the alert. A test with the FastAPI test client checks the numbers against the model and rejects bad input. In production I also monitor the alert rate."

---

## 13. Libraries, the checkpoint summary and "Done when"

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `IsolationForest` | random-cut trees; `score_samples` (bigger = more normal), `contamination`, `max_samples` | many columns, big tables | the default `auto` threshold is arbitrary; duplicates give equal scores |
| `LocalOutlierFactor(novelty=True)` | local density ratio | local outliers, a clean training set | a dense group of anomalies looks normal; fit on clean rows to score new rows |
| `OneClassSVM` | a boundary around normal data | small tables, scaled columns | slow for big `n`; `nu` is about the share of training rows outside |
| `FastAPI`, `TestClient` | a web service and its test | to serve a model | validate input; monitor the alert rate |

| Part 4 | Day | Tool | One line |
|---|---|---|---|
| K-Means | 34 | clustering | centres; distance to the nearest centre can score anomalies |
| DBSCAN, GMM, hierarchical | 35 | clustering | density, soft membership; noise points and low likelihood are anomalies |
| Eigenvectors, SVD, PCA, LDA, t-SNE, UMAP | 36, 37 | the maths and reduction | PCA error finds anomalies; t-SNE is a picture only |
| Feature selection | 38 | columns | keep the useful columns; select inside CV |
| Anomaly detection | 39 | detectors | rules for the known, a model for the unknown, alerts from a budget |

**Done when:** you can build the Anomaly service (the `test_create_app` test passes), explain why the unsupervised detectors were fooled by the common attack, choose a contamination as an alert budget, and answer the 20 questions of [interview_notes.md](interview_notes.md) aloud.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
