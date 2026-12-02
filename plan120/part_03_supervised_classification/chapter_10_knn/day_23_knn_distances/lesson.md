# Day 23 — K-Nearest Neighbours and distances: who is near you?

[← Chapter page](../README.md)

Today's model learns no formula. To answer a new row, it finds the most **similar** old rows and copies their
answer. All the real work is in one question: what does "similar" mean?

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

| Symbol | Meaning |
|---|---|
| `a`, `b`, `aᵢ` | two rows (lists of numbers); the number in column i of row a |
| `Σ`, `\|x\|` | "add them all"; x without its sign |
| `a·b`, `‖a‖` | `Σ aᵢ·bᵢ` ("a dot b"); `√(Σ aᵢ²)` (the length of a) |
| `k`, `d` | the number of neighbours; the number of columns |

---

## 1. The idea: tell me who your neighbours are

**A story.** You want the price of a flat. You look at the five most similar flats that were sold recently, and
you take their average price.

**Definition:** **K-Nearest Neighbours (KNN)** predicts a new row from the **k training rows closest** to it.
For a category, the neighbours **vote**. For a number, we take their **mean**.

| Step | What happens | When | Who decides |
|---|---|---|---|
| 1 "Train" | **store** the training rows. No weights are learned | training | computer |
| 2 Measure | distance from the new row to the stored rows | prediction | **you** choose the distance |
| 3 Pick | keep the k smallest distances | prediction | **you** choose k |
| 4 Answer | majority vote, or mean | prediction | computer |

KNN is a **lazy learner**: the work comes later. It is also **non-parametric**: it has no fixed list of weights, it keeps the data itself. Tiny example: the 3 nearest rows are red, red, blue, so it says red.

| Good choice when | Bad choice when |
|---|---|
| few columns that all matter, and enough rows | very many columns, or many useless ones (section 10) |
| the boundary between classes has an odd shape | you need fast answers with millions of rows (section 11) |
| you want to show "these old cases are similar" | columns have different units and you cannot scale them well |

**Quick check 1:** What does KNN learn during training?

**Interview answer:**
> "KNN stores the training data. To predict, it finds the k closest training points and uses a majority vote for classification, or the average for regression. It is a lazy, non-parametric method."

---

## 2. The data, the positive class and the baseline

We use scikit-learn's **breast cancer** data: 569 tumour samples, 30 numbers measured from an image of the cell
nuclei. We split like Day 1 (seed 42). The **positive class** is the one we want to find: **malignant** (cancer).
sklearn codes malignant as `0`, so we check by code and make a new `y` where `1 = malignant`.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
print("sklearn's classes 0 and 1:", data.target_names)
y = (data.target == 0).astype(int)                        # 1 = malignant = positive class
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]                        # the other rows are the test set: not used
print("rows:", n, " columns:", data.data.shape[1], " train:", len(train), " validation:", len(val), " test:", n - b)
print("malignant in train:", y[train].sum(), " in validation:", y[val].sum())
print(f"baseline 'always benign', validation accuracy: {np.mean(y[val] == 0):.3f}")
```
```output
sklearn's classes 0 and 1: ['malignant' 'benign']
rows: 569  columns: 30  train: 398  validation: 85  test: 86
malignant in train: 152  in validation: 29
baseline 'always benign', validation accuracy: 0.659
```

The baseline finds **no** cancer. With 85 validation rows, **one row is 1.2 points** of accuracy.

**Quick check 2:** Which class is "positive" today, and what number does it have in our `y`?

**Interview answer:**
> "First I say which class is positive, here malignant, and I check how the labels are coded. Then I measure a majority-class baseline, so I know what a useless model scores."

---

## 3. New maths 1: Euclidean, Manhattan and Minkowski distance

**Definition:** A **distance** is a number that says how far apart two rows are. 0 means the same place.

| Name | Formula | In plain words | A good first choice when |
|---|---|---|---|
| **Euclidean** (L2) | `√( Σ (aᵢ − bᵢ)² )` | the straight line | numeric columns on one scale (the usual default) |
| **Manhattan** (L1) | `Σ \|aᵢ − bᵢ\|` | walking along city blocks | one big gap should not decide |
| **Minkowski** | `( Σ \|aᵢ − bᵢ\|ᵖ )^(1/p)` | p = 1 is Manhattan, p = 2 is Euclidean | you want to try p as a setting |
| **Chebyshev** | `max \|aᵢ − bᵢ\|` | only the biggest gap (p is huge) | rare: the worst gap is what matters |

**By hand:** a = (1, 1) and b = (4, 5). The gaps are `|1 − 4| = 3` and `|1 − 5| = 4`.

```text
Manhattan      3 + 4                     = 7
Euclidean      √(3² + 4²) = √25          = 5
Minkowski p=3  (3³ + 4³)^(1/3) = 91^(1/3) = 4.498
Chebyshev      max(3, 4)                 = 4        (as p grows, the biggest gap takes over)
```

**One big gap or many small gaps?** Measure two rows from (0, 0, 0, 0). For (1, 1, 1, 1), Manhattan is 4 and
Euclidean is √4 = **2**. For (4, 0, 0, 0), Manhattan is also 4, but Euclidean is √16 = **4**. Euclidean
**squares** each gap, so one big gap counts much more.

```python
import numpy as np
from scipy.spatial import distance

def minkowski(a, b, p):
    return np.sum(np.abs(a - b) ** p) ** (1 / p)

a, b = np.array([1.0, 1.0]), np.array([4.0, 5.0])
for name, mine, library in [("manhattan", minkowski(a, b, 1), distance.cityblock(a, b)),
                            ("euclidean", minkowski(a, b, 2), distance.euclidean(a, b)),
                            ("minkowski p=3", minkowski(a, b, 3), distance.minkowski(a, b, p=3)),
                            ("chebyshev", np.max(np.abs(a - b)), distance.chebyshev(a, b))]:
    print(f"{name:<14} mine {mine:.4f}   scipy {library:.4f}")
```
```output
manhattan      mine 7.0000   scipy 7.0000
euclidean      mine 5.0000   scipy 5.0000
minkowski p=3  mine 4.4979   scipy 4.4979
chebyshev      mine 4.0000   scipy 4.0000
```

A **metric** is never negative, is 0 only for the same point, is the same in both directions, and obeys the
**triangle inequality** (a detour is never shorter). Minkowski is a metric when **p ≥ 1**.

**Quick check 3:** a = (2, 7) and b = (5, 3). What are the Manhattan and Euclidean distances?

**Interview answer:**
> "Euclidean is the straight-line distance. Manhattan adds the absolute differences. Both are Minkowski distances, with p equal to two and one. Euclidean squares the gaps, so one large difference counts more than in Manhattan."

---

## 4. New maths 2: cosine similarity

**A story.** Two phone reviews say the same thing, but one is four times longer. We want to call them similar.

**Definition:** **Cosine similarity** is the cosine of the **angle** between two rows, seen as arrows from zero.
It looks at **direction** and ignores **length**.

```text
cosine similarity = a·b ÷ (‖a‖ × ‖b‖)        cosine distance = 1 − cosine similarity
```

It is 1 for the same direction, 0 at a right angle, −1 for the opposite one. For word counts it lies from 0 to 1.

**By hand.** Each row counts the words (good, phone, slow). These rows are made for practice:
A = (2, 1, 0) is short, B = (8, 4, 0) is long with the same mix, C = (0, 1, 2) is another opinion.

```text
cos(A, B) = (2×8 + 1×4 + 0) ÷ (√5 × √80) = 20 ÷ 20 = 1.0        Euclidean(A, B) = √(6² + 3²) = √45 = 6.708
cos(A, C) = (0 + 1×1 + 0)   ÷ (√5 × √5)  =  1 ÷ 5  = 0.2        Euclidean(A, C) = √(2² + 2²) = √8  = 2.828
```

Euclidean says **C** is closer to A. Cosine says **B** points exactly the same way. For text, we want B.

```python
import numpy as np
from scipy.spatial import distance

A, B, C = np.array([2, 1, 0]), np.array([8, 4, 0]), np.array([0, 1, 2])

def cosine_similarity(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

for name, other in [("A and B", B), ("A and C", C)]:
    print(f"{name}: euclidean {distance.euclidean(A, other):.3f}  my similarity {cosine_similarity(A, other):.3f}"
          f"  scipy cosine DISTANCE {distance.cosine(A, other):.3f}")
U, W = A / np.linalg.norm(A), C / np.linalg.norm(C)                # make both arrows 1 long
print("rows of length 1: euclidean squared =", round(distance.euclidean(U, W) ** 2, 4),
      "  2 - 2 x cosine =", round(2 - 2 * cosine_similarity(A, C), 4))
```
```output
A and B: euclidean 6.708  my similarity 1.000  scipy cosine DISTANCE 0.000
A and C: euclidean 2.828  my similarity 0.200  scipy cosine DISTANCE 0.800
rows of length 1: euclidean squared = 1.6   2 - 2 x cosine = 1.6
```

- **Careful:** `scipy.spatial.distance.cosine` returns the **distance** (1 − similarity). A row of all zeros has no direction.
- If every row has length 1, then `Euclidean² = 2 − 2 × cosine` (last line). Both then put neighbours in the **same order**.
- **Use cosine** when the **mix** matters (word counts, or **embeddings**: lists of numbers that a model makes to describe a text or an image), **not** when size carries the meaning.

**Quick check 4:** b is exactly 10 times a (a is not all zeros). What is their cosine similarity?

**Interview answer:**
> "Cosine similarity is the dot product divided by the two lengths. It compares direction and ignores magnitude, so it is common for text and embeddings. On unit-length vectors it ranks neighbours the same way as Euclidean distance."

---

## 5. The vote, by hand

A new point has these 5 nearest neighbours (made for practice). The same neighbours can give different answers.

| Neighbour | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| distance | 0.5 | 1.0 | 1.5 | 2.0 | 4.0 |
| class | red | blue | blue | red | blue |

In a **plain vote** each neighbour counts 1. In a **distance-weighted vote** it counts `wᵢ = 1 ÷ distanceᵢ`.

| k | Plain vote | Weights 1/d: red | Weights 1/d: blue | Weighted answer |
|---|---|---|---|---|
| 1 | **red** | 2 | 0 | red |
| 3 | **blue** (2 against 1) | 2 | 1 + 0.667 = 1.667 | **red** |
| 5 | **blue** (3 against 2) | 2 + 0.5 = 2.5 | 1 + 0.667 + 0.25 = 1.917 | **red** |

**KNN regression:** say the 3 nearest rows have y = 10, 20, 30, at distances 0.5, 1.0, 1.5.

```text
plain mean     (10 + 20 + 30) ÷ 3                                      = 20
weighted mean  (2×10 + 1×20 + 0.667×30) ÷ (2 + 1 + 0.667) = 60 ÷ 3.667 = 16.36
```

**Two special cases.** On a **tie** (2 against 2), sklearn takes the **first** class in `classes_`. In our `y`
that is 0 = benign, so a tie would silently answer "benign": use an **odd** k with two classes. With `1/d`
weights, if some neighbours have distance **0** (exact copies), only those rows vote.

**Quick check 5:** In the first table, what is the plain vote for k = 4? What does sklearn answer if red is class 0?

**Interview answer:**
> "In plain KNN every neighbour has one vote. In distance-weighted KNN, closer neighbours have larger weights, usually one over the distance. For two classes I use an odd k to avoid ties."

---

## 6. KNN from scratch, then the library

**NumPy** gives the distance to all training rows in one line. `np.argsort` gives positions from the smallest to
the largest. We scale the columns first (section 7), with **training** rows only. At the end, we compare answers.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])                       # learns from training rows only
Xtr, Xva, ytr = scaler.transform(X[train]), scaler.transform(X[val]), y[train]

def knn_predict(Xtr, ytr, Xnew, k, p=2, weighted=False):
    classes, answers = np.unique(ytr), []
    for row in Xnew:
        d = np.sum(np.abs(Xtr - row) ** p, axis=1) ** (1 / p)   # distance to every training row
        near = np.argsort(d, kind="stable")[:k]                 # the k smallest
        if not weighted:
            w = np.ones(k)
        elif np.any(d[near] == 0):
            w = (d[near] == 0).astype(float)                    # exact copies decide alone
        else:
            w = 1 / d[near]
        votes = [w[ytr[near] == c].sum() for c in classes]
        answers.append(classes[np.argmax(votes)])               # a tie gives the first class
    return np.array(answers)

checked = different = 0
for k in [1, 2, 5, 13, 50]:
    for p in [1, 2, 3]:
        for weighted in [False, True]:
            model = KNeighborsClassifier(k, p=p, weights="distance" if weighted else "uniform").fit(Xtr, ytr)
            different += int(np.sum(knn_predict(Xtr, ytr, Xva, k, p, weighted) != model.predict(Xva)))
            checked += len(Xva)
print("predictions compared:", checked, "  different answers:", different)
```
```output
predictions compared: 2550   different answers: 0
```

**Quick check 6:** Which line of `knn_predict` would you change to get KNN **regression**?

**Interview answer:**
> "From scratch, I compute the distance from the query to every training row, sort the distances, take the first k, and count the votes. I check it against scikit-learn with several values of k and several distances."

---

## 7. Scaling decides who your neighbour is

On Day 11 you saw KNN on the wine data jump after scaling. Here is the reason, measured on today's data.
For every pair of **training** rows: how much of the squared distance comes from each column? Then we find the
**nearest row to one query row** (the first validation row), raw and scaled.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, y, names = data.data, (data.target == 0).astype(int), list(data.feature_names)
order = np.random.default_rng(42).permutation(len(y))
train, query = order[:398], order[398]

diff2 = (X[train][:, None, :] - X[train][None, :, :]) ** 2          # every pair, every column
share = diff2.sum(axis=(0, 1)) / diff2.sum()
for j in np.argsort(share)[::-1][:2]:
    print(f"{names[j]:<12} {share[j]:7.2%} of the raw squared distance")

scaler = StandardScaler().fit(X[train])
raw_i = train[np.argmin(np.linalg.norm(X[train] - X[query], axis=1))]
scaled_i = train[np.argmin(np.linalg.norm(scaler.transform(X[train]) - scaler.transform(X[[query]]), axis=1))]
print(f"\n{'column':<22}{'query row':>10}{'nearest raw':>13}{'nearest scaled':>16}")
print(f"{'dataset row number':<22}{query:>10}{raw_i:>13}{scaled_i:>16}")
for c in ["worst area", "mean area", "worst concave points"]:
    j = names.index(c)
    print(f"{c:<22}{X[query, j]:>10.4g}{X[raw_i, j]:>13.4g}{X[scaled_i, j]:>16.4g}")
```
```output
worst area    73.35% of the raw squared distance
mean area     25.87% of the raw squared distance

column                 query row  nearest raw  nearest scaled
dataset row number             9          229             379
worst area                 711.4          706           508.1
mean area                  475.9        503.2           361.6
worst concave points       0.221       0.1977          0.2524
```

Two area columns make **99 %** of the raw distance, only because areas are large numbers. Raw KNN is almost "KNN on
area", so the raw nearest row has nearly the **same areas** as the query. With scaling, a **different** row wins: its areas are further away, but all columns now count.

**Which scaler?** Standardization is a common start, **not** always right: see [dataset practice, lesson 3](dataset_practice.md).

**Quick check 7:** You change `worst area` to a unit 1,000 times bigger, so its numbers get 1,000 times smaller. What happens to raw KNN?

**Interview answer:**
> "KNN is based on distance, so a column with large numbers dominates. I usually standardize the features, fitting the scaler on training data only, and I check on validation data that scaling really helps."

---

## 8. Choosing k: bias and variance

**k** is a **hyperparameter**: you choose it.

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
Xtr, Xva = scaler.transform(X[train]), scaler.transform(X[val])
print("  k   train errors (of 398)   validation errors (of 85)")
for k in [1, 3, 13, 31, 101, 201, 301]:
    model = KNeighborsClassifier(k).fit(Xtr, y[train])
    print(f"{k:>3}{np.sum(model.predict(Xtr) != y[train]):>17}{np.sum(model.predict(Xva) != y[val]):>26}")
```
```output
  k   train errors (of 398)   validation errors (of 85)
  1                0                         3
  3               11                         3
 13               16                         2
 31               20                         4
101               33                         5
201               55                         8
301              149                        29
```

![Training and validation error of KNN for k from 1 to 397](plots/k_curve.png)

- **k = 1** has **0 training errors**. This means nothing: each training row finds **itself**.
- **k = 13** has the fewest validation errors in this list. At 101 and 201 both errors grow.
- **k = 301** makes 29 validation errors, exactly the baseline: it says "benign" for every validation row.

![KNN boundaries on two features for k = 1, k = 13 and k = 201](plots/knn_boundaries.png)

**Bias** and **variance** (Day 13) explain this:

- **Very small k:** a detailed boundary that depends on **which** training rows you got. High **variance**: **overfitting**.
- **Very large k:** a very smooth boundary (at the end, one answer everywhere). Real patterns are lost. High **bias**: **underfitting**.

On our small validation set, k = 1 is not clearly worse than k = 13. A **simulation** in
[dataset practice, lesson 2](dataset_practice.md) shows the trade-off clearly, with 100 new training sets.
**How to choose k:** try many values and keep the best **validation** score (cross-validation, Day 40, is
steadier). With two classes, try odd values. My tie rule: if two k give the same errors, take the **larger**,
smoother one. "k = √n" is only a starting guess.

**Quick check 8:** Why is the training error of 1-NN not useful for choosing k?

**Interview answer:**
> "A small k gives low bias but high variance, so it can overfit. A very large k gives high bias and underfits, and at the extreme it predicts the majority class. I choose k on validation data or by cross-validation."

---

## 9. KNN for a number (regression)

For a number, KNN returns the **mean** of the k neighbours. We use the diabetes data with the Day 1 split.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

X, y = load_diabetes(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:309], order[309:375]                        # test rows not used

def rmse(pred, rows):
    return np.sqrt(np.mean((pred - y[rows]) ** 2))

line = LinearRegression().fit(X[train], y[train])
print(f"baseline (training mean) {rmse(y[train].mean(), val):.2f}   linear regression {rmse(line.predict(X[val]), val):.2f}")
for k in [1, 25, 101, 309]:
    model = KNeighborsRegressor(k).fit(X[train], y[train])
    print(f"KNN k={k:<4} train RMSE {rmse(model.predict(X[train]), train):6.2f}   validation RMSE {rmse(model.predict(X[val]), val):.2f}")
near = model.set_params(n_neighbors=5).kneighbors(X[val[:1]], return_distance=False)[0]
print("mean of the 5 neighbours:", y[train][near].mean(), "  sklearn:", model.predict(X[val[:1]])[0])
```
```output
baseline (training mean) 75.30   linear regression 48.53
KNN k=1    train RMSE   0.00   validation RMSE 67.76
KNN k=25   train RMSE  56.79   validation RMSE 51.36
KNN k=101  train RMSE  62.10   validation RMSE 55.68
KNN k=309  train RMSE  76.52   validation RMSE 75.30
mean of the 5 neighbours: 132.8   sklearn: 132.8
```

k = 1 has a perfect training score and a bad validation score. k = 309 uses **all** rows, so it equals the
baseline. The best KNN here does **not** beat linear regression.

**Quick check 9:** Can plain KNN regression predict a value higher than every y in the training set?

**Interview answer:**
> "KNN regression predicts the mean of the neighbours' targets, possibly weighted by distance. So it cannot predict outside the range of the training targets."

---

## 10. New maths 3: the curse of dimensionality

**Definition:** The **curse of dimensionality** is a group of problems that appear with **many columns**.
For KNN the main one: points become far apart, and "nearest" stops meaning much.

**By hand.** Points are spread evenly in a box with side 1. A small box inside it should hold **10 %** of them.
In d dimensions its share is `side^d`, so `side = 0.1^(1/d)`.

| Columns d | 1 | 2 | 10 | 100 |
|---|---|---|---|---|
| side needed to hold 10 % of the points | 0.10 | 0.316 | 0.794 | 0.977 |

With 100 columns, the "small" box covers almost the whole width of **every** column: not local. Now measure it. Then add useless **noise columns** (random numbers) to the scaled breast cancer data.

```python
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)                              # random points: a simulation
for d in [2, 10, 100, 1000]:
    D = cdist(rng.random((100, d)), rng.random((1000, d)))  # 100 queries, 1,000 points
    print(f"d = {d:>4}:  nearest / farthest distance = {np.mean(D.min(axis=1) / D.max(axis=1)):.3f}")

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
Xtr, Xva = scaler.transform(X[train]), scaler.transform(X[val])
for extra in [0, 10, 100, 1000]:
    errors = []
    for seed in range(20):                                  # 20 different sets of noise
        g = np.random.default_rng(seed)
        A = np.hstack([Xtr, g.normal(0, 1, (len(Xtr), extra))])
        B = np.hstack([Xva, g.normal(0, 1, (len(Xva), extra))])
        errors.append(np.sum(KNeighborsClassifier(13).fit(A, y[train]).predict(B) != y[val]))
    print(f"{extra:>4} noise columns added: mean validation errors {np.mean(errors):.2f}")
```
```output
d =    2:  nearest / farthest distance = 0.016
d =   10:  nearest / farthest distance = 0.262
d =  100:  nearest / farthest distance = 0.699
d = 1000:  nearest / farthest distance = 0.893
   0 noise columns added: mean validation errors 2.00
  10 noise columns added: mean validation errors 3.40
 100 noise columns added: mean validation errors 4.55
1000 noise columns added: mean validation errors 11.70
```

![Nearest distance divided by farthest distance as the number of columns grows](plots/dimension.png)

A ratio near 1 means the nearest point is **almost as far** as the farthest. Noise columns push the errors up:
they add distance that says nothing about cancer. **What helps:** remove useless columns, reduce dimensions
(PCA, Part 4), or learn better rows (embeddings, later Parts).

**Quick check 10:** In 2 dimensions, what side does a box need to hold 25 % of evenly spread points?

**Interview answer:**
> "In high dimensions the points become sparse, and the nearest and farthest distances become similar. A neighbourhood is then no longer local. Irrelevant features make it worse, so I select features or reduce dimensions first."

---

## 11. Why is prediction slow? KD-trees

Brute-force KNN only **stores** the data at training time. For **one** prediction it computes n distances over
d columns: about **n × d** work, then it picks the k smallest. With 1 million rows and 100 columns, one answer
needs about 100 million basic steps.

A **KD-tree** organises the training points **before** any question arrives. It cuts the space in two again and
again, one column at a time (`is x ≤ 5?`, then `is y ≤ 3?`, and so on), until each box holds a few points. For
a query, it visits the query's own box first, then **skips** every box that is too far away to hold a closer
point. The neighbours are the same as with brute force. How much work does it save? Here are the distance calculations **per query** with 20,000 random training
points, k = 5 (the code is in [dataset practice, lesson 4](dataset_practice.md); it also measures time).

| Columns | 2 | 3 | 10 | 30 |
|---|---|---|---|---|
| brute force | 20,000 | 20,000 | 20,000 | 20,000 |
| KD-tree (about) | 68 | 140 | 3,537 | **20,000** |

In 2 columns the tree checks a very small part of the points. In 30 columns it cannot skip anything. This is the
curse again. With the default `algorithm="auto"`, sklearn uses brute force
when there are **more than 15 columns** (and in some other cases). For millions of high-dimensional rows, people
use **approximate** nearest-neighbour search: faster, but it can miss a true neighbour (the vector-search Part).

**Quick check 11:** Does a KD-tree change which neighbours are found, when no distances are tied?

**Interview answer:**
> "Brute-force KNN computes the distance to every stored row, so prediction cost grows with the data size. KD-trees or ball trees can skip most points in low dimensions. In high dimensions they lose that advantage, and approximate search is used."

---

## 12. Measure and error analysis

Our model: scaled columns, **k = 13**, Euclidean, plain vote (section 13 shows how we chose it). We measure it
with the Day 20 tools, then we look at **each wrong row**.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, y = data.data, (data.target == 0).astype(int)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
model = KNeighborsClassifier(13).fit(scaler.transform(X[train]), y[train])
pred = model.predict(scaler.transform(X[val]))

tn, fp, fn, tp = confusion_matrix(y[val], pred).ravel()
print(f"TP {tp}  FN {fn}  FP {fp}  TN {tn}")
print(f"accuracy {(tp + tn) / len(val):.3f}   recall (malignant found) {tp / (tp + fn):.3f}   precision {tp / (tp + fp):.3f}")
near = model.kneighbors(scaler.transform(X[val]), return_distance=False)
for i in np.flatnonzero(pred != y[val]):
    print(f"\nrow {val[i]}: truth {y[val][i]}, predicted {pred[i]}, malignant neighbours {y[train][near[i]].sum()} of 13")
    print(f"  {'column':<22}{'this row':>9}{'benign mean':>13}{'malignant mean':>16}      (means of training rows)")
    for c in ["worst area", "worst concave points"]:
        j = list(data.feature_names).index(c)
        print(f"  {c:<22}{X[val][i, j]:>9.4g}{X[train][y[train] == 0, j].mean():>13.4g}{X[train][y[train] == 1, j].mean():>16.4g}")
```
```output
TP 28  FN 1  FP 1  TN 55
accuracy 0.976   recall (malignant found) 0.966   precision 0.966

row 297: truth 1, predicted 0, malignant neighbours 0 of 13
  column                 this row  benign mean  malignant mean      (means of training rows)
  worst area                553.6        551.5            1428
  worst concave points     0.0716      0.07211          0.1819

row 81: truth 0, predicted 1, malignant neighbours 9 of 13
  column                 this row  benign mean  malignant mean      (means of training rows)
  worst area                614.9        551.5            1428
  worst concave points     0.1708      0.07211          0.1819
```

- **Row 297, a missed cancer:** all 13 neighbours are benign, and the two columns shown sit at the **benign**
  averages (`worst radius` does too). It **looks** benign. I tried every odd k from 1 to 51: all of them miss it.
- **Row 81, a false alarm:** `worst concave points` is close to the **malignant** average, but size is nearer to
  benign. A mixed row, 9 votes against 4. Among odd k up to 51, only k of 35 or more gets it right.

A missed cancer is usually **costlier**. Asking for fewer than 7 malignant votes is a **threshold** (Day 22,
[dataset practice, lesson 5](dataset_practice.md)). No rule that needs at least 1 such vote can catch row 297.

**Quick check 12:** Why can a new vote threshold not find row 297 (unless you call every row malignant)?

**Interview answer:**
> "I look at the wrong rows and their neighbours. If all neighbours belong to the other class, these features do not separate that case with this model. Better features or another model might."

---

## 13. The improve ladder

One change at a time, on the same validation rows. At each rung I try odd k from 1 to 51, keep the fewest
errors, and use the tie rule "larger k". Rung V5 also tries other distances.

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
raw, scaled = (X[train], X[val]), (scaler.transform(X[train]), scaler.transform(X[val]))

def score(pair, k, **settings):                          # (errors, cancers found)
    pred = KNeighborsClassifier(k, **settings).fit(pair[0], y[train]).predict(pair[1])
    return int(np.sum(pred != y[val])), int(np.sum((pred == 1) & (y[val] == 1)))

odd, w = range(1, 52, 2), {"weights": "distance"}
rungs = [("V1 k = 1, raw", raw, [1], {}), ("V2 tuned k, raw", raw, odd, {}), ("V3 tuned k, scaled", scaled, odd, {}),
         ("V4 scaled, weights 1/d", scaled, odd, w)]
rungs += [(f"V5 1/d + {m}", scaled, odd, w | {"metric": m}) for m in ["manhattan", "chebyshev", "cosine"]]
rungs += [("V5 1/d + minkowski p=3", scaled, odd, w | {"p": 3})]

print(f"{'rung':<28}{'k':>3}{'errors':>8}{'accuracy':>10}{'cancer found':>14}")
print(f"{'V0 always benign':<28}{'-':>3}{y[val].sum():>8}{np.mean(y[val] == 0):>10.3f}{0:>9}/{y[val].sum()}")
for name, pair, ks, settings in rungs:
    k = min(ks, key=lambda k: (score(pair, k, **settings)[0], -k))      # fewest errors, then larger k
    errors, found = score(pair, k, **settings)
    print(f"{name:<28}{k:>3}{errors:>8}{1 - errors / len(val):>10.3f}{found:>9}/{y[val].sum()}")
```
```output
rung                          k  errors  accuracy  cancer found
V0 always benign              -      29     0.659        0/29
V1 k = 1, raw                 1       8     0.906       22/29
V2 tuned k, raw               5       7     0.918       24/29
V3 tuned k, scaled           13       2     0.976       28/29
V4 scaled, weights 1/d       13       2     0.976       28/29
V5 1/d + manhattan           15       2     0.976       28/29
V5 1/d + chebyshev            1       3     0.965       27/29
V5 1/d + cosine               3       3     0.965       27/29
V5 1/d + minkowski p=3       51       3     0.965       26/29
```

- **V0 → V1 (29 → 8):** even raw 1-NN is far better than the baseline.
- **V1 → V2 (8 → 7):** tuning k on raw columns helps by 1 row, which is noise-sized.
- **V2 → V3 (7 → 2):** **scaling** is the real gain.
- **V4 (2) and V5 (2 or 3):** weights and other distances **did not help**. Manhattan ties; three are 1 row worse.

The final choice is the **simplest** of the best: V3 (scaled, k = 13, Euclidean, plain vote). We tried many
settings on only 85 rows, so "2 errors" is probably a little **optimistic** (Day 13). The test rows stay closed.

**Quick check 13:** V4 and V3 have the same errors. Why keep V3?

**Interview answer:**
> "I change one thing at a time and score it on the same validation set. Here scaling gave the big improvement. Weighting and other distances made no clear difference, so I kept the simplest model and I do not claim a gain that is only noise."

---

## 14. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `KNeighborsClassifier` | vote of the neighbours | classification | defaults: k = 5, Euclidean, plain vote. It does **not** scale |
| `KNeighborsRegressor` | mean of the neighbours | predicting a number | plain or positive weights cannot leave the training range |
| `NearestNeighbors` | only finds neighbours, no labels | "show me similar rows" | returns positions inside the **fitted** array |
| `StandardScaler` | mean 0, std 1 per column | columns with different units | fit on **training** rows only |
| `make_pipeline` | joins scaler and model | cross-validation, saving, serving | the safe way to avoid leakage |
| `scipy.spatial.distance` | many distances; `cdist` for all pairs | checking and analysis | `cosine` is a **distance** |
| `KDTree`, `BallTree` | tree structures for search | few columns, many queries | little or no speed-up with many columns |

**Quick check 14:** `kneighbors` returns the number 5. Is it row 5 of your original table?

**Interview answer:**
> "In scikit-learn I put a scaler and KNeighborsClassifier in one pipeline. NearestNeighbors is useful when I only want similar items, and the neighbour indices refer to the fitted training array."

---

## 15. Common mistakes, summary and "Done when"

**Common mistakes:** no scaling when units differ; trusting the training score of k = 1; an even k with two
classes (silent tie-breaking); many useless columns; fitting the scaler, or choosing k, on the rows you use for
the final score.

| Idea | One line |
|---|---|
| KNN | store the rows; vote (or average) among the k closest |
| Euclidean / Manhattan | straight line / city blocks: Minkowski p = 2 / p = 1 |
| Cosine | direction only; distance = 1 − similarity |
| Weighted vote | weight `1/d`; near rows count more |
| Small k / large k | high variance / high bias |
| Scaling | usually needed; test it |
| Curse of dimensionality | with many columns, "near" can lose its meaning |
| Cost | cheap to train, slow to predict; trees help mainly in low dimensions |

**Done when:** your from-scratch KNN gives the same predictions as scikit-learn, and you can answer
"Euclidean, Manhattan or cosine?" and "why does KNN suffer in high dimensions?" without notes.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
Day 24 builds classifiers from probabilities instead of distances.
