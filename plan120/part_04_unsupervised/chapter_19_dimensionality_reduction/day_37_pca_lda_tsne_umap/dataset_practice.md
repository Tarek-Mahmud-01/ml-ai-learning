# Day 37 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. All four data sets are loaded from scikit-learn (nothing is copied into the book).
We use the Day 1 split on the **training rows only** (70% of the rows), and **fit everything on them**.

| Dataset | One row is... | From |
|---|---|---|
| iris (`load_iris`) | one flower: 4 measurements in cm, 150 rows, 3 species | UCI Iris, R. A. Fisher (1936). CC BY 4.0 |
| wine (`load_wine`) | one wine: 13 chemical measurements, 178 rows, 3 grape varieties | UCI Wine, S. Aeberhard and M. Forina. CC BY 4.0 |
| breast cancer (`load_breast_cancer`) | one tumour sample, 30 numbers, 569 rows | UCI Breast Cancer Wisconsin (Diagnostic). CC BY 4.0 |
| digits (`load_digits`) | one 8 × 8 picture of a digit, 1,797 rows | UCI Optical Recognition of Handwritten Digits. CC BY 4.0 |

---

## Lesson 1 — Explained variance (iris)
**Predict:** all four iris columns are in centimetres. How many PCA axes keep 95% of the variance: with raw columns, and with scaled columns?

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X = load_iris().data
order = np.random.default_rng(42).permutation(len(X))
X = X[order[:int(0.70 * len(X))]]                       # 105 training rows
print("raw:   ", PCA().fit(X).explained_variance_ratio_.round(3))
print("scaled:", PCA().fit(StandardScaler().fit_transform(X)).explained_variance_ratio_.round(3))
```

<details><summary>Check after you try</summary>

Raw: 0.929, 0.049, 0.017, 0.005. Scaled: 0.738, 0.218, 0.039, 0.005. **Two axes keep 95% in both cases** (0.978 and 0.956). The first share changes a lot (0.93 against 0.74) because one column, the petal length, has the biggest spread in centimetres and wins when we do not scale.
</details>

---

## Lesson 2 — Scaling changes PC1 (wine)
**Predict:** the 13 wine columns have very different sizes. Which column takes PC1 when we do not scale? How many axes keep 95% after scaling?

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

data = load_wine()
order = np.random.default_rng(42).permutation(len(data.target))
X = data.data[order[:int(0.70 * len(order))]]           # 124 training rows
raw = PCA().fit(X)
print("biggest column spread:", data.feature_names[np.argmax(X.std(axis=0))], X.std(axis=0).max().round(1))
print("raw: PC1 holds", raw.explained_variance_ratio_[0].round(3), "and is mostly", data.feature_names[np.argmax(np.abs(raw.components_[0]))])
scaled = PCA().fit(StandardScaler().fit_transform(X))
print("scaled: first shares", scaled.explained_variance_ratio_[:4].round(3))
print("axes for 95%:", int(np.searchsorted(np.cumsum(scaled.explained_variance_ratio_), 0.95)) + 1)
```

<details><summary>Check after you try</summary>

`proline` has a spread of about 302 (the other columns are below 15), so without scaling **PC1 is proline** and holds 99.8% of the variance. After scaling, PC1 holds only 0.346, and **10 axes** are needed for 95%. The wine data really has many independent directions.
</details>

---

## Lesson 3 — PCA or LDA in 2 axes (wine and iris)
**Predict:** KNN is trained on 2 axes. For the wine data, which is better: PCA on raw columns, PCA on scaled columns, or LDA? Does scaling change LDA?

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_wine()
order = np.random.default_rng(42).permutation(len(data.target))
rows = order[:int(0.70 * len(order))]
X, y = data.data[rows], data.target[rows]
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for name, reducer in [("PCA", PCA(2)), ("LDA", LinearDiscriminantAnalysis(n_components=2))]:
    for scaled in [False, True]:
        steps = ([StandardScaler()] if scaled else []) + [reducer, KNeighborsClassifier(5)]
        print(name, "scaled" if scaled else "raw   ", round(cross_val_score(make_pipeline(*steps), X, y, cv=cv).mean(), 4))
```

<details><summary>Check after you try</summary>

PCA raw **0.645**, PCA scaled **0.944**, LDA **0.976** both raw and scaled. LDA gave the same score with and without scaling: its criterion is a ratio (between over within), so it does not depend on the unit of a column. PCA does change, because variance depends on units. For the wine data the 3 classes are very different, so LDA's 2 axes are enough. (Try it with iris: with 1 axis, PCA gets about 0.93 and LDA about 0.98.)
</details>

---

## Lesson 4 — Reconstruction error (wine, scaled)
**Predict:** on the scaled wine data, the validation error with 1 axis is about 0.67 per value. What is it with all 13 axes?

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

data = load_wine()
order = np.random.default_rng(42).permutation(len(data.target))
n_train, n_val = int(0.70 * len(order)), int(0.15 * len(order))
train, val = order[:n_train], order[n_train:n_train + n_val]
scaler = StandardScaler().fit(data.data[train])
A, B = scaler.transform(data.data[train]), scaler.transform(data.data[val])
for k in [1, 2, 3, 5, 8, 13]:
    pca = PCA(k).fit(A)
    back = pca.inverse_transform(pca.transform(B))
    print(k, "axes: mean squared error on the validation rows =", round(float(np.mean((B - back) ** 2)), 3))
```

<details><summary>Check after you try</summary>

With 13 axes the error is **0**: nothing is dropped. The errors for k = 1, 2, 3, 5, 8 are 0.673, 0.508, 0.414, 0.243 and 0.089. The error falls slowly: this data has no strong "few axes" structure. Compare the digits in the lesson, where 21 of 64 axes keep 90%.
</details>

---

## Lesson 5 — The perplexity of t-SNE (digits)
**Predict:** will a very small perplexity (2) and a very large one (300) give the same picture as 30? Will the trustworthiness number tell you?

```python
import warnings
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE, trustworthiness

warnings.filterwarnings("ignore")
X, y = load_digits(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
X, y = X[order[:int(0.70 * len(y))]], y[order[:int(0.70 * len(y))]]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, perplexity in zip(axes, [2, 30, 300]):
    E = TSNE(2, perplexity=perplexity, init="pca", random_state=0).fit_transform(X)
    ax.scatter(E[:, 0], E[:, 1], c=y, cmap="tab10", s=8)
    ax.set_title(f"perplexity {perplexity}")
    print(perplexity, "trustworthiness", round(trustworthiness(X, E, n_neighbors=10), 2))
plt.show()
```

<details><summary>Check after you try</summary>

The three numbers are almost the same (0.98, 0.99 and 0.98; they can differ a little on another computer), but the **pictures are very different**. With perplexity 2 each digit breaks into thin strings and small pieces. With 30 you see clear islands. With 300 the islands are wide and touch each other. So **one number cannot replace looking**, and one picture is not "the" answer: try two or three settings before you say that a group exists.
</details>

---

## Lesson 6 — PCA inside or outside cross-validation (breast cancer)
**Predict:** PCA never reads the target. Will fitting it **outside** the cross-validation make the score much higher?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)             # target 0 = malignant, 1 = benign
rows = np.random.default_rng(42).permutation(len(y))[:int(0.70 * len(y))]
X, y = X[rows], y[rows]
cv = StratifiedKFold(5, shuffle=True, random_state=42)
inside = cross_val_score(make_pipeline(StandardScaler(), PCA(5), LogisticRegression(max_iter=2000)), X, y, cv=cv)
Z = PCA(5).fit_transform(StandardScaler().fit_transform(X))        # outside: fitted on all the rows first
outside = cross_val_score(LogisticRegression(max_iter=2000), Z, y, cv=cv)
print("inside the pipeline:", round(inside.mean(), 4), "| outside:", round(outside.mean(), 4))
```

<details><summary>Check after you try</summary>

Inside **0.9673**, outside **0.9648**: the difference is 0.25 points and goes the "wrong" way, so here you cannot see the leak. PCA is unsupervised, so its leak is small. The habit still matters: LDA and feature selection **do** use the labels, and then the leak can be large (Day 21 and Day 38). Also, a leak is a matter of **trust**: it does not always push the score up, but you can no longer believe the number.
</details>

---

## Lesson 7 — Why did scaling hurt the digits?
**Predict:** in the lesson, scaling the 64 pixels lowered the KNN score (0.985 to 0.972). Some pixels are almost always 0. If we drop the pixels with a tiny spread **before** scaling, will the scaled score come back to 0.985?

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from reduce_tools import digits_split

X, y, X_val, y_val = digits_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
spread = X.std(axis=0)
print("pixels with a spread below 1:", int((spread < 1).sum()), "of", X.shape[1])
for cut in [0, 0.5, 1]:
    keep = spread > cut
    scaled = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), X[:, keep], y, cv=cv).mean()
    plain = cross_val_score(KNeighborsClassifier(5), X[:, keep], y, cv=cv).mean()
    print(f"keep pixels with spread above {cut}: {int(keep.sum())} pixels | scaled {scaled:.4f} | not scaled {plain:.4f}")
```

<details><summary>Check after you try</summary>

16 pixels have a spread below 1. Without scaling the score stays at **0.9849** for every cut. With scaling it rises from 0.9721 (all pixels) to 0.9737 (cut 0.5) and **0.9801** (cut 1). So the near-empty pixels explain **part** of the loss, but scaling still stays below the plain 0.9849. A second reason can be that scaling changes the relative weight of the busy pixels. We do not need a full explanation: the lesson is to test scaling, not to assume it helps.
</details>

---

## Final task — a manager's request
A manager says: **"Run t-SNE on our customer table and give the two t-SNE columns to the churn model. They are a great summary."**

Write 4 sentences:
1. Can t-SNE do what the manager asks? (think: new customers tomorrow)
2. What would you use for features instead, and why?
3. What is t-SNE good for here?
4. What would you check before you show the picture to the team?

Put your answer in [results_log.md](results_log.md).
