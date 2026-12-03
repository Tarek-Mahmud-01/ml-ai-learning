# Day 39 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The data is loaded through scikit-learn (nothing is copied into the book).

| Dataset | One row is... | From |
|---|---|---|
| KDD Cup 1999, "http" part (`anomaly_tools.py`) | one connection to a web server, 3 numbers | UCI KDD Cup 1999 Data. CC BY 4.0 |
| breast cancer (`load_breast_cancer`) | one tumour sample, 30 numbers; in scikit-learn target 0 = malignant and 1 = benign | UCI Breast Cancer Wisconsin (Diagnostic). CC BY 4.0 |
| 7 made-up numbers (lesson 5) | — | made up for practice |

---

## Lesson 1 — A contextual anomaly in correlated columns (breast cancer)
**Predict:** in the benign tumours, `mean radius` and `mean area` are almost the same information (r = 0.995). We inject 20 rows where the radius is a little **above** the usual and the area a little **below** it (each by 1 to 1.5 standard deviations, so each column alone looks normal). Which detector finds them: the z-score, the Isolation Forest, LOF, or the PCA reconstruction error?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, target = data.data, data.target
order = np.random.default_rng(42).permutation(len(target))
train, val = order[:int(0.70 * len(order))], order[int(0.70 * len(order)):int(0.85 * len(order))]
scaler = StandardScaler().fit(X[train][target[train] == 1])               # benign rows only (we choose them with the label, so this is novelty detection); the detectors read no label
A = scaler.transform(X[train][target[train] == 1])
normal = scaler.transform(X[val][target[val] == 1])
radius, area = list(data.feature_names).index("mean radius"), list(data.feature_names).index("mean area")
rng = np.random.default_rng(3)
fake = normal[rng.choice(len(normal), 20, replace=False)].copy()
fake[:, radius], fake[:, area] = rng.uniform(1.0, 1.5, 20), rng.uniform(-1.5, -1.0, 20)
rows, truth = np.vstack([normal, fake]), np.r_[np.zeros(len(normal)), np.ones(20)]
pca = PCA(5).fit(A)
scores = {"z-score": np.abs(rows).max(axis=1),
          "Isolation Forest": -IsolationForest(n_estimators=300, random_state=0).fit(A).score_samples(rows),
          "LOF": -LocalOutlierFactor(n_neighbors=20, novelty=True).fit(A).score_samples(rows),
          "PCA error, 5 axes": ((rows - pca.inverse_transform(pca.transform(rows))) ** 2).sum(axis=1)}
print("benign rows for fitting:", len(A), "| benign validation rows:", len(normal), "| injected: 20")
for name, score in scores.items():
    print(f"{name:18s} AUC {roc_auc_score(truth, score):.3f} | injected rows in the top 20: {int(truth[np.argsort(-score)[:20]].sum())}")
```

<details><summary>Check after you try</summary>

The **PCA error** finds them best (AUC 0.863, 13 of 20 in the top 20). LOF is next (0.719). The z-score is at chance (0.495): each column is only about 1 standard deviation off, which is normal. The Isolation Forest is weak here too (0.538): with 30 columns, random cuts rarely use the **pair** radius and area. This is the **contextual** anomaly of the lesson, now in columns that are strongly related. PCA is built to model the relation, so a row that breaks it has a big reconstruction error (Day 37). No detector wins everywhere.
</details>

---

## Lesson 2 — The rule limit (KDD http)
**Predict:** the rule says "alert when `src_bytes` is above a limit". We tried 9.0. What happens with a limit of 7.0, 8.0, 10.0 or 11.0?

```python
from anomaly_tools import http_split

X, Xv, yv, kind_v = http_split()
for limit in [7.0, 8.0, 9.0, 10.0, 11.0]:
    alert = Xv[:, 1] > limit
    print(f"limit {limit:4.1f}: alerts {int(alert.sum()):3d} | real attacks among them {int((alert & (yv == 1)).sum()):3d} of {int(yv.sum())} | normal rows above it {int((alert & (yv == 0)).sum())}")
```

<details><summary>Check after you try</summary>

A limit of **7.0** raises 335 alerts: 334 attacks and 1 normal row. **8.0, 9.0 and 10.0** give the same 334 alerts, all attacks. **11.0** gives no alert and misses all the attacks (the attacks are at 10.9 and below). So the rule is safe anywhere between 8 and 10 **on this data**, and a limit chosen only a little too high is a total failure. A rule must be checked against the **largest value** of the attack it is meant to catch, and it needs a person who knows the system.
</details>

---

## Lesson 3 — `contamination` and the number of alerts (KDD http)
**Predict:** the validation set has 8,808 rows. If `contamination = c`, will the Isolation Forest flag about `c × 8,808` rows? The model is trained on **all** the training rows (the attacks are 3.7% of them).

```python
import warnings
from sklearn.ensemble import IsolationForest
from anomaly_tools import http_split

warnings.filterwarnings("ignore")
X, Xv, yv, kind_v = http_split()
print("validation rows:", len(Xv), "| real attacks:", int(yv.sum()))
for c in [0.005, 0.01, 0.02, 0.03, 0.05, 0.1]:
    flag = IsolationForest(n_estimators=100, random_state=0, contamination=c).fit(X).predict(Xv) == -1
    print(f"contamination {c:5.3f}: expected about {c * len(Xv):4.0f} | flagged {int(flag.sum()):4d} | real attacks among them {int((flag & (yv == 1)).sum()):3d}")
```

<details><summary>Check after you try</summary>

For 0.005, 0.05 and 0.1 the flagged number is close to the expected one (42, 437 and 875). But **0.01, 0.02 and 0.03 all flag the same 79 rows**, and 0.05 jumps to 437 rows. The 1,515 identical attack rows in the training data have **equal scores**, so a threshold cannot cut inside them: it flags all or none. Also, the 79 rows hold only 11 real attacks (the first 42 rows hold 3): the attacks are **not** the most isolated rows, and the alerts reach them only when the whole block is flagged (437 rows, 334 attacks). This is the "dirty training rows" trap of the lesson.
</details>

---

## Lesson 4 — The size of the neighbourhood in LOF (breast cancer)
**Predict:** use the injected rows of lesson 1. LOF with `n_neighbors = 5`, `20` or `100`: which is best?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, target = data.data, data.target
order = np.random.default_rng(42).permutation(len(target))
train, val = order[:int(0.70 * len(order))], order[int(0.70 * len(order)):int(0.85 * len(order))]
scaler = StandardScaler().fit(X[train][target[train] == 1])
A, normal = scaler.transform(X[train][target[train] == 1]), scaler.transform(X[val][target[val] == 1])
radius, area = list(data.feature_names).index("mean radius"), list(data.feature_names).index("mean area")
rng = np.random.default_rng(3)
fake = normal[rng.choice(len(normal), 20, replace=False)].copy()
fake[:, radius], fake[:, area] = rng.uniform(1.0, 1.5, 20), rng.uniform(-1.5, -1.0, 20)
rows, truth = np.vstack([normal, fake]), np.r_[np.zeros(len(normal)), np.ones(20)]
for k in [5, 20, 50, 100]:
    score = -LocalOutlierFactor(n_neighbors=k, novelty=True).fit(A).score_samples(rows)
    print(f"n_neighbors {k:3d}: AUC {roc_auc_score(truth, score):.3f}")
```

<details><summary>Check after you try</summary>

The AUC **falls** as `k` grows: 0.773 for 5, 0.719 for 20, 0.571 for 50 and 0.475 for 100. With only 246 benign training rows, 100 neighbours are 40% of the whole table: the "neighbourhood" is no longer local, so LOF cannot see a local oddity (the AUC is even below 0.5). LOF needs a `k` that is **small compared with the training set** and **larger than the size of any group of anomalies** you expect (otherwise they mask each other, section 5). The result also depends on the 20 random fake rows: do not trust a difference of 0.02.
</details>

---

## Lesson 5 — Two outliers hide each other (by hand)
**Predict:** the values are 10, 11, 12, 11, 10, 95, 100. Two values are far from the rest. Does the z-score (more than 2 standard deviations) flag them? Does the robust z-score with median and MAD?

```python
import numpy as np

x = np.array([10.0, 11, 12, 11, 10, 95, 100])                   # made up for practice
z = (x - x.mean()) / x.std()
median = np.median(x)
mad = 1.4826 * np.median(np.abs(x - median))
robust = (x - median) / mad
print("mean", round(x.mean(), 1), "| std", round(x.std(), 1), "| median", median, "| MAD", round(mad, 2))
print("z-score:       ", z.round(2))
print("robust z-score:", robust.round(1))
```

<details><summary>Check after you try</summary>

The mean is 35.6 and the std is 39.2, so the two outliers pull them: their z-scores are only **1.52 and 1.64**, below 2, and **they hide each other**. The median is 11 and the MAD is 1.48, so the robust z-scores of 95 and 100 are **56.7 and 60.0**, and all the other values are between −0.7 and 0.7. This is the "masking" of the lesson on a tiny table, and it is why the robust version was much better on the attack data.
</details>

---

## Final task — a manager's request
A manager says: **"The detector flagged 400 connections last night. Please make it flag exactly the 1% that are bad."**

Write 4 sentences:
1. Why can you not simply set `contamination = 0.01`?
2. How would you choose the number of alerts?
3. How could you check that the detector finds anomalies of a kind it has never seen?
4. What would you tell the manager about false alarms?

Put your answer in [results_log.md](results_log.md).
