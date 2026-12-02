# Day 23 — Practice by topic with real datasets

[← Chapter page](../README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. All choices use **training and validation** rows only.

| Data | One row is... | From |
|---|---|---|
| breast cancer | one tumour sample | built into scikit-learn (`load_breast_cancer`) |
| digits | one small image of a handwritten digit (8 × 8 pixels) | built into scikit-learn (`load_digits`) |
| random points | made for practice (a simulation) | NumPy |

---

## Lesson 1 — The nearest row depends on the distance
**Predict:** for one patient, do Euclidean, Manhattan and cosine pick the **same** nearest training row?

```python
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)                       # 1 = malignant
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
Xtr, Xva = scaler.transform(X[train]), scaler.transform(X[val])

agree = {}
for metric in ["euclidean", "cityblock", "cosine"]:
    D = cdist(Xva, Xtr, metric=metric)              # 85 x 398 distances
    agree[metric] = D.argmin(axis=1)
    i = agree[metric][0]
    print(f"{metric:<10} nearest to validation row {val[0]}: training row {train[i]} (label {y[train][i]})")
print("same nearest row for euclidean and cityblock:", np.sum(agree["euclidean"] == agree["cityblock"]), "of", len(val))
print("same nearest row for euclidean and cosine:   ", np.sum(agree["euclidean"] == agree["cosine"]), "of", len(val))
answers = {m: KNeighborsClassifier(13, metric=m).fit(Xtr, y[train]).predict(Xva) for m in ["euclidean", "cityblock", "cosine"]}
for m in ["cityblock", "cosine"]:
    print(f"k = 13: {m} answers differ from euclidean answers on", np.sum(answers[m] != answers["euclidean"]), "of", len(val), "rows")
```

<details><summary>Check after you try</summary>

For validation row **9**: Euclidean and Manhattan (`cityblock`) both pick training row **379**, but cosine picks
row **229**. Over all 85 validation rows, Euclidean and Manhattan pick the same nearest row for **53**, and
Euclidean and cosine for only **43**. So "the most similar patient" is not one fact. It depends on the distance you
chose. The final answers differ much less, because 13 neighbours vote: with k = 13, Manhattan gives a different
answer from Euclidean on only **1** of the 85 rows, and cosine on **3**.
</details>

---

## Lesson 2 — Bias and variance with a simulation
We **make** data with a known recipe: two overlapping clouds. So we can draw 100 **new training sets** and see how
much the answers change. **Predict:** which k gives answers that change the most from one training set to the next?

```python
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

def make(seed, n):                                  # made for practice: two overlapping clouds
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)           # about 40 % are class 1
    return rng.normal(0, 1, (n, 2)) + 1.5 * y[:, None], y

Xnew, ynew = make(1, 4000)
best_rule = Xnew @ np.array([1.5, 1.5]) - 2.25 + np.log(0.4 / 0.6) > 0         # uses the true recipe
print(f"error of the best possible rule: {np.mean(best_rule != ynew):.3f}")
print("   k   training error   error on new rows   answers that flip   votes near half")
for k in [1, 3, 15, 51, 101, 151, 199]:
    answers, train_errors, near_half = [], [], []
    for run in range(100):                          # 100 training sets of 200 rows
        Xs, ys = make(100 + run, 200)
        model = KNeighborsClassifier(k).fit(Xs, ys)
        answers.append(model.predict(Xnew))
        near_half.append(np.mean(np.abs(model.predict_proba(Xnew)[:, 1] - 0.5) < 0.1))   # vote share 0.4 to 0.6
        train_errors.append(np.mean(model.predict(Xs) != ys))
    ones = np.mean(answers, axis=0)                 # share of the 100 models that say 1
    flips = np.minimum(ones, 1 - ones).mean()       # how often a model disagrees with the majority
    print(f"{k:>4}{np.mean(train_errors):>17.3f}{np.mean(np.array(answers) != ynew):>20.3f}{flips:>20.3f}{np.mean(near_half):>18.3f}")
```

<details><summary>Check after you try</summary>

The best possible rule (it knows the recipe) still makes **0.136** errors, because the clouds overlap. That part
is the **noise**.

- **k = 1:** training error **0.000**, error on new rows **0.202**, and **0.145** of the answers flip. This is high **variance**.
- **k = 15:** **0.144** on new rows. **k = 51:** **0.141**, with only **0.032** flips. This is close to the best possible.
- **k = 199** (almost all 200 rows): training and new error are both about **0.40**, with **0.005** flips. The model
  almost always says the bigger class. This is high **bias**.
- **k = 151** is a surprise: flips go **up** again to **0.119**, and the error on new rows (0.255) is worse than at
  k = 101. The last column shows why: **42 %** of the votes are between 40 % and 60 % (12 % at k = 51), so a small
  change in the training set can tip the answer. At k = 199 many votes are near half too (0.508), but they sit on
  the same side every time, so the answers do not flip. For classes, the variance curve is not always smooth.
</details>

---

## Lesson 3 — Scaling can also hurt (digits)
All 64 digit columns are pixel values from 0 to 16, so they already share one scale.
**Predict:** does standardizing help KNN here?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
scaler = StandardScaler().fit(X[train])
print("rows:", n, " train:", len(train), " validation:", len(val))
print(f"{'columns':<14}{'distance':<11}" + "".join(f"k={k:<5}" for k in [1, 3, 5, 9, 15]) + "(validation errors)")
for name, A, B in [("raw pixels", X[train], X[val]),
                   ("standardized", scaler.transform(X[train]), scaler.transform(X[val]))]:
    for metric in ["euclidean", "cosine"]:
        errors = [np.sum(KNeighborsClassifier(k, metric=metric).fit(A, y[train]).predict(B) != y[val])
                  for k in [1, 3, 5, 9, 15]]
        print(f"{name:<14}{metric:<11}" + "".join(f"{e:<7}" for e in errors))
std = X[train].std(axis=0)
print("columns that never change in training:", np.sum(std == 0), "  smallest non-zero std:", round(std[std > 0].min(), 3))
```

<details><summary>Check after you try</summary>

Standardizing makes things **worse**. With Euclidean and k = 1, raw pixels give **1** error out of 269, and
standardized pixels give **4**. At each k in this table, the raw rows have fewer errors than the standardized rows.

Why? A likely reason: standardizing gives **every pixel the same say**. Some pixels near the border are almost
always 0 (3 columns never change in training, and the smallest non-zero std is 0.028). They tell little about
the digit, but after scaling, a rare dot in them counts as much as a busy pixel in the centre. In our validation
rows, scaled values reach 12.6. We ran one test: we dropped the 16 pixels with a std below 1 and standardized
the rest. For k = 1 the errors fell from 4 to 2, but for k = 3, 5, 9 and 15 they stayed at 6, 6, 7 and 9, still
worse than raw pixels (3, 4, 4 and 8). So this is only **part** of the reason, and we have not found the whole one. The lesson: **scale when units differ, and always check on validation data.**
</details>

---

## Lesson 4 — KD-tree: count the work, then time it
**Predict:** in how many columns does the KD-tree stop helping: 3, 10 or 30?

```python
import numpy as np
from sklearn.neighbors import KDTree, NearestNeighbors

rng = np.random.default_rng(0)                          # random points: a simulation
print("columns   distances per query (20,000 stored points)   same neighbours as brute force")
for d in [2, 3, 10, 30]:
    points, queries = rng.random((20_000, d)), rng.random((100, d))
    tree = KDTree(points, leaf_size=30)
    tree.reset_n_calls()
    found = tree.query(queries, k=5, return_distance=False)
    calls = tree.get_n_calls() / len(queries)           # a small counter inside sklearn's tree
    truth = NearestNeighbors(n_neighbors=5, algorithm="brute").fit(points).kneighbors(queries, return_distance=False)
    print(f"{d:>7}{calls:>30,.0f}{str(np.array_equal(found, truth)):>35}")
```

Now measure **time**. Your numbers will differ from mine and will change from run to run, so no output is shown.

```python
import time

import numpy as np
from sklearn.neighbors import NearestNeighbors

rng = np.random.default_rng(0)
for d in [2, 10, 30]:
    points, queries = rng.random((50_000, d)), rng.random((300, d))
    for algorithm in ["brute", "kd_tree"]:
        model = NearestNeighbors(n_neighbors=5, algorithm=algorithm).fit(points)
        best = float("inf")
        for _ in range(3):                               # keep the fastest of 3 runs
            start = time.perf_counter()
            model.kneighbors(queries)
            best = min(best, time.perf_counter() - start)
        print(f"d = {d:>2}  {algorithm:<8} {best * 1000:8.1f} ms")
```

<details><summary>Check after you try</summary>

**Counts (the same on every run):** 68 distances per query in 2 columns, 140 in 3, 3,537 in 10, and **20,000** in
30. At 30 columns the tree looks at every point. The neighbours are identical to brute force in every case.

**Times:** on the computer used to write this day, the KD-tree was clearly faster in 2 columns. In 10 columns it
was already **slower** than brute force (about 3 times), although it counted only 18 % of the distances, and in
30 columns it was many times slower. So in time, the tree stops helping earlier than the count suggests. A
tree has extra work (walking its branches), and NumPy-style brute
force runs in very fast compiled code. So "uses a tree" does not mean "faster". Measure on your data.
</details>

---

## Lesson 5 — Move the threshold (Day 22)
With k = 13, the model says "malignant" when at least **7** of 13 neighbours are malignant.
**Predict:** what happens to missed cancers and false alarms if you ask for only **3** votes? Or **1**?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
model = KNeighborsClassifier(13).fit(scaler.transform(X[train]), y[train])
votes = np.rint(13 * model.predict_proba(scaler.transform(X[val]))[:, 1]).astype(int)
print("votes needed   missed cancers   false alarms")
for need in [1, 3, 5, 7, 9]:
    pred = (votes >= need).astype(int)
    print(f"{need:>12}{np.sum((pred == 0) & (y[val] == 1)):>17}{np.sum((pred == 1) & (y[val] == 0)):>15}")
```

<details><summary>Check after you try</summary>

| Votes needed | Missed cancers | False alarms |
|---|---|---|
| 1 | 1 | 16 |
| 3 | 1 | 6 |
| 5 | 1 | 2 |
| 7 | 1 | 1 |
| 9 | 3 | 1 |

Asking for **fewer** votes does **not** catch the last missed cancer. It only adds false alarms. That row has
**0** malignant neighbours. Asking for **more** votes (9) misses 2 more cancers.
Here, moving the threshold below 7 buys nothing. On other data it often does. Choose it from costs, on
validation data (Day 22).
</details>

---

## Lesson 6 — KNN probabilities are rough
**Predict:** how many **different** probability values can k = 3 give?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import log_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
Xtr, Xva = scaler.transform(X[train]), scaler.transform(X[val])
for k in [1, 3, 13, 31, 101]:
    p = KNeighborsClassifier(k).fit(Xtr, y[train]).predict_proba(Xva)[:, 1]
    sure_and_wrong = np.sum(((p == 0) & (y[val] == 1)) | ((p == 1) & (y[val] == 0)))
    print(f"k={k:<4} different values seen: {len(np.unique(p)):>3}   '100 % sure' and wrong: {sure_and_wrong}"
          f"   log loss: {log_loss(y[val], p):.3f}")
```

<details><summary>Check after you try</summary>

A plain KNN probability is "votes ÷ k", so it can take at most **k + 1** values: 2 for k = 1, 4 for k = 3.

| k | different values | "100 % sure" and wrong | log loss |
|---|---|---|---|
| 1 | 2 | 3 | 1.272 |
| 3 | 4 | 2 | 0.880 |
| 13 | 9 | 1 | 0.494 |
| 31 | 18 | 0 | 0.129 |
| 101 | 43 | 0 | 0.208 |

Being **completely sure and wrong** is punished very hard by log loss (Day 18). So k = 13 has the fewest
errors in this list but a much worse log loss than k = 31. If you need good **probabilities**, choose k with log
loss or the Brier score, not with the error count, and think about calibration (Day 22).
</details>

---

## Final task — advise a manager
A manager says: **"KNN got 97.6 % on our check. Put it in the app. We will have 10 million patients."**

Write 4 sentences:
1. What does the 97.6 % tell us, and how sure can we be? (use the number of validation rows)
2. What will happen to prediction speed and memory?
3. What else would you check before using it for a medical decision?
4. What would you try next?

Put your answer in [results_log.md](results_log.md).
