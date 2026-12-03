# Day 37 — PCA from scratch, LDA, and pictures with t-SNE and UMAP

[← Day page](README.md)

Day 36 gave you the tools: eigenvectors, the covariance matrix and SVD. Today we use them to **shrink a table**: 64 columns become 10 or 20 new columns, and we lose very little. We also meet **LDA**, a way to shrink that uses the **labels**, and **t-SNE** and **UMAP**, two ways to draw a table in 2-D.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [reduce_tools.py](reduce_tools.py): it holds the data split and the from-scratch PCA and LDA of sections 3 and 7.
**Your class notes** list the PCA steps (standardise, covariance matrix, eigenvectors, keep the biggest, transform), PC1 and PC2, LDA as the supervised reducer, and "t-SNE is a picture, not a preprocessing step". All are here.
**Part 4 is unsupervised:** PCA, t-SNE and UMAP never look at the labels. LDA does. In every block we say when the labels are used.

---

## 1. The idea: keep the directions where the data moves

**A story.** A pencil floats in a room. It is a 3-D object, but a photo of it (2-D) shows its **length** well. A photo taken from the tip shows only a dot. A good photo is taken from the side where the object **spreads out the most**.

**Definition:** **Dimensionality reduction** means replacing d columns with k new columns, where k is smaller than d, and losing as little information as possible. **PCA (principal component analysis)** does it by **rotating the axes**: the new axes (the **principal components**, PC1, PC2, ...) are sorted so that PC1 has the **most variance**, PC2 the most that is left, and so on. We keep the first k.

```text
before: two columns            after rotating               keep PC1 only
 y     • •                      PC2                         (one column of numbers)
     • • •   a tilted cloud       • • • • • •   PC1 is long,
   • • •                          ───────────  PC2 is short   • • • • • • • • •  PC1
  ────────── x                     PC1          drop PC2
```

**Why do it?** Fewer columns means faster models, less noise, fewer copies of the same information (Day 3: strongly related columns), and a picture we can look at. **What it costs:** the new columns are mixtures of the old ones, so they are **harder to explain**.

The steps need one idea from Day 36: an **eigenvector** of a matrix `C` is a direction that `C` only stretches, `C v = λ v`, and `λ` (lambda) is the stretch. For the **covariance matrix**, the eigenvectors are the new axes, and each `λ` is the **variance** along its axis.

**Quick check:** a table has 50 columns, and 45 of them are almost copies of the other 5. How many PCA axes do you expect to need?

**Interview answer:**
> "PCA rotates the data to new, uncorrelated axes, sorted by how much variance each one holds. I keep the first few and drop the rest, so I compress the table and lose only a little information."

---

## 2. New maths: the variance along an axis

Five points, **made up for practice**, so that you can calculate by hand.

| Row | x | y | x − 3 | y − 3 |
|---|---|---|---|---|
| 1 | 1 | 2 | −2 | −1 |
| 2 | 2 | 1 | −1 | −2 |
| 3 | 3 | 3 | 0 | 0 |
| 4 | 4 | 5 | 1 | 2 |
| 5 | 5 | 4 | 2 | 1 |

**Step 1: centre.** The means are 3 and 3. Subtract them (the last two columns). Without this step the first axis would tend to point at the mean, and the variance would be measured from the origin.

**Step 2: the covariance matrix** (Day 3: the variances on the diagonal, the covariance outside it).

```text
var(x) = (4 + 1 + 0 + 1 + 4) ÷ 4 = 2.5       var(y) = (1 + 4 + 0 + 4 + 1) ÷ 4 = 2.5
cov    = ((−2)(−1) + (−1)(−2) + 0 + (1)(2) + (2)(1)) ÷ 4 = 8 ÷ 4 = 2
C = [[2.5, 2], [2, 2.5]]
```

**Step 3: the variance along any axis.** For a unit-length axis `w` (length 1), the variance of the points along it is `wᵀ C w`.

```text
axis (1, 0), the x axis:      variance = 2.5
axis (0.7071, 0.7071), up:    variance = 0.5 × (2.5 + 2 + 2 + 2.5) = 4.5
axis (0.7071, −0.7071), down: variance = 0.5 × (2.5 − 2 − 2 + 2.5) = 0.5
```

The biggest value is on the "up" axis. It is **the eigenvector of the biggest eigenvalue**: solve `det(C − λI) = (2.5 − λ)² − 4 = 0`, so `2.5 − λ = ±2` and **λ = 4.5 or 0.5**. For λ = 4.5, `(C − 4.5 I) v = 0` gives `v = (1, 1) ÷ √2`. For λ = 0.5, `v = (1, −1) ÷ √2`. **This is what PCA maximises:** the variance of the points along the new axis. No other direction beats 4.5.

**Step 4: the scores.** The new coordinates of a row are `z = (x − mean) · v`. Row 1 on PC1: `0.7071 × (−2) + 0.7071 × (−1) = −2.1213`.

**Step 5: explained variance.** The total variance is 2.5 + 2.5 = 5 (the sum of the eigenvalues too: 4.5 + 0.5). So PC1 holds `4.5 ÷ 5 = 0.9` and PC2 holds 0.1. This is the **explained variance ratio** `λᵢ ÷ Σλ`.

**Step 6: rebuild with k = 1.** `mean + z₁ · v₁`. Row 1: `(3, 3) + (−2.1213)(0.7071, 0.7071) = (1.5, 1.5)`. The truth was (1, 2), so the error is (0.5, −0.5), squared 0.5. The four rows with an error each lose 0.5 (row 3 loses 0), so the total squared error is **2 = (n − 1) × 0.5**: the dropped eigenvalue times n − 1.

```python
import numpy as np

X = np.array([[1, 2], [2, 1], [3, 3], [4, 5], [5, 4]], dtype=float)     # made up for practice
mean = X.mean(axis=0)
C = np.cov(X.T)
values, vectors = np.linalg.eigh(C)                  # eigenvalues from small to big
values, vectors = values[::-1], vectors[:, ::-1]     # biggest first
vectors = vectors * np.where(vectors[0] < 0, -1, 1)  # make the first entry of each axis positive
print("covariance matrix:", C.tolist())
print("eigenvalues:", values.round(4), "| explained variance ratio:", (values / values.sum()).round(2))
print("axes (columns):", vectors.round(4).tolist())
Z = (X - mean) @ vectors
print("scores on PC1:", Z[:, 0].round(4), "| variance of the scores:", Z.var(axis=0, ddof=1).round(4))
one = mean + np.outer(Z[:, 0], vectors[:, 0])        # rebuild from PC1 only
print("rebuilt rows:", one.round(2).tolist())
print("squared error:", round(((X - one) ** 2).sum(), 4), "| (n - 1) x small eigenvalue:", round(4 * values[1], 4))
```
```output
covariance matrix: [[2.5, 2.0], [2.0, 2.5]]
eigenvalues: [4.5 0.5] | explained variance ratio: [0.9 0.1]
axes (columns): [[0.7071, 0.7071], [0.7071, -0.7071]]
scores on PC1: [-2.1213 -2.1213  0.      2.1213  2.1213] | variance of the scores: [4.5 0.5]
rebuilt rows: [[1.5, 1.5], [1.5, 1.5], [3.0, 3.0], [4.5, 4.5], [4.5, 4.5]]
squared error: 2.0 | (n - 1) x small eigenvalue: 2.0
```

`np.linalg.eigh` is the eigen-solver for **symmetric** matrices (`C = Cᵀ`, as every covariance matrix is). It returns real numbers, sorted from small to big. `np.linalg.eig` is for any matrix, and may return complex numbers: do not use it for PCA.

**Quick check:** the points are all on the line `y = x`. What are the two eigenvalues?

**Interview answer:**
> "PCA finds the direction along which the projected data has the biggest variance. That direction is the eigenvector of the covariance matrix with the biggest eigenvalue, and the eigenvalue is the variance on it."

---

## 3. PCA from scratch with `np.linalg.eigh`, then scikit-learn

**The data:** the **digits**: 1,797 pictures of handwritten digits, each 8 × 8 pixels, so **64 columns** with values from 0 (white) to 16 (black). We split like Day 1 (seed 42): 1,257 training rows, 269 validation rows, 271 test rows. **PCA never needs the labels, and the test rows are not used today.** Every fit below uses the training rows only.

| Step | What | Who does it, and how |
|---|---|---|
| 1 | learn the column means from the **training** rows, subtract them | you: `X.mean(axis=0)` |
| 2 | covariance matrix `C = XcᵀXc ÷ (n − 1)` | you: one matrix product |
| 3 | eigenvalues and eigenvectors of `C` | `np.linalg.eigh` |
| 4 | sort, biggest eigenvalue first | `np.argsort(...)[::-1]` |
| 5 | keep the first k eigenvectors: the matrix `W_k` (64 × k) | slicing |
| 6 | new coordinates `Z = Xc W_k` | one matrix product |
| 7 | explained variance ratio `λᵢ ÷ Σλ` | one division |

An eigenvector can point either way: `v` and `−v` are both correct. So we add a **sign rule**: the biggest entry of each axis is positive. (scikit-learn applies the same rule in the version used here. Do not rely on signs: compare with `np.abs`.)

```python
import numpy as np
from sklearn.decomposition import PCA
from reduce_tools import digits_split

def pca_fit(X):
    mean = X.mean(axis=0)
    centred = X - mean
    covariance = centred.T @ centred / (len(X) - 1)
    values, vectors = np.linalg.eigh(covariance)      # symmetric matrix: real values, small to big
    order = np.argsort(values)[::-1]                  # biggest variance first
    values, vectors = values[order], vectors[:, order]
    for j in range(vectors.shape[1]):                 # the sign rule
        if vectors[np.argmax(np.abs(vectors[:, j])), j] < 0:
            vectors[:, j] = -vectors[:, j]
    return mean, vectors, values

X, y, X_val, y_val = digits_split()
mean, vectors, values = pca_fit(X)
sk = PCA().fit(X)
print("training rows and columns:", X.shape)
print("variance shares, mine:   ", (values / values.sum())[:5].round(4))
print("variance shares, sklearn:", sk.explained_variance_ratio_[:5].round(4))
print("same variances:", np.allclose(values[:len(sk.explained_variance_)], sk.explained_variance_))
print("same first 20 axes, up to sign:", np.allclose(np.abs(vectors[:, :20].T), np.abs(sk.components_[:20])))
print("same signs too:", np.allclose(vectors[:, :20].T, sk.components_[:20]))
mine = (X_val - mean) @ vectors[:, :10]
print("same validation scores, up to sign:", np.allclose(np.abs(mine), np.abs(sk.transform(X_val)[:, :10])))
```
```output
training rows and columns: (1257, 64)
variance shares, mine:    [0.1522 0.1385 0.1162 0.0824 0.0574]
variance shares, sklearn: [0.1522 0.1385 0.1162 0.0824 0.0574]
same variances: True
same first 20 axes, up to sign: True
same signs too: True
same validation scores, up to sign: True
```

Our PCA **equals** scikit-learn's, up to sign. The first axis holds 15% of the variance, the second 14%: the digits have no single dominant direction. (Three pixels are always 0 in the training rows, so the last three eigenvalues are 0. Section 7 drops these pixels.)

scikit-learn picks its method from the shape of the table. For a table with few columns and many rows, like this one (64 columns, 1,257 rows), recent versions also use the eigenvectors of the covariance matrix (`svd_solver="covariance_eigh"`, scikit-learn 1.5 and later). For wide or very big tables it uses the **SVD** of the centred table (Day 36), which gives the same axes with better numbers. The axes are the same up to sign. Our way is the one to **understand**. Theirs is the one to **use**: `PCA(n_components=k).fit(X_train)`, then `.transform(X_new)`.

**Quick check:** why do we subtract the column means before the covariance matrix?

**Interview answer:**
> "PCA centres the data, builds the covariance matrix, and takes its eigenvectors. The eigenvectors are the new axes, sorted by eigenvalue. Projecting the centred data on the first k axes gives the compressed table. scikit-learn gets the same result, with the covariance matrix or with an SVD, depending on the size of the table."

---

## 4. Rebuild the data, and how many components?

**Definition:** **reconstruction** means going back from k scores to the original columns: `X̂ = Z W_kᵀ + mean`. The difference `X − X̂` is what we lost. With k = 64 nothing is lost.

```python
import numpy as np
from reduce_tools import digits_split, pca_fit, pca_transform, pca_inverse

X, y, X_val, y_val = digits_split()
mean, vectors, values = pca_fit(X)
share = np.cumsum(values) / values.sum()
print("  k   variance kept   mean squared error per pixel (validation rows)")
for k in [1, 2, 5, 10, 20, 30, 40, 64]:
    back = pca_inverse(pca_transform(X_val, mean, vectors, k), mean, vectors)
    print(f"{k:3d}   {share[k - 1]:12.3f}   {np.mean((X_val - back) ** 2):10.3f}")
for target in [0.90, 0.95, 0.99]:
    print(f"smallest k that keeps {target:.0%} of the variance:", int(np.searchsorted(share, target)) + 1)
back = pca_inverse(pca_transform(X, mean, vectors, 20), mean, vectors)
print("training rows: error with k = 20 equals (n - 1) x the dropped eigenvalues:",
      np.isclose(((X - back) ** 2).sum(), (len(X) - 1) * values[20:].sum()))
```
```output
  k   variance kept   mean squared error per pixel (validation rows)
  1          0.152       16.498
  2          0.291       14.036
  5          0.547        8.972
 10          0.739        5.184
 20          0.895        2.141
 30          0.960        0.853
 40          0.988        0.237
 64          1.000        0.000
smallest k that keeps 90% of the variance: 21
smallest k that keeps 95% of the variance: 28
smallest k that keeps 99% of the variance: 41
training rows: error with k = 20 equals (n - 1) x the dropped eigenvalues: True
```

![The variance of each axis, and how much the first k axes keep](plots/scree.png)

The left picture is a **scree plot**: one bar for each axis. The right picture is the sum of the bars. The first axes are tall and then the bars become small: that is the "elbow".

![Six validation digits, rebuilt with 2, 5, 15 and 40 axes](plots/reconstruct.png)

With 2 axes you can only guess the digit. With 15 axes you can read it. With 40 axes the picture is almost the same as the original.

**How many components?** Three common rules:

| Rule | How | Careful |
|---|---|---|
| **share of variance** | smallest k that keeps 90% or 95% (here 21 or 28 axes) | the variance may be noise, not the signal you need |
| **the elbow** of the scree plot | k where the bars stop falling steeply | a judgement; here the bars fall slowly, so there is no sharp elbow |
| **the task score** (best) | choose k by cross-validation of the model that uses the axes (section 6) | needs a model and a metric |

**Quick check:** if the eigenvalues are 6, 3, 1, what is the explained variance ratio of PC2, and what is the smallest k that keeps 80%?

**Interview answer:**
> "I look at the cumulative explained variance and the scree plot, and I choose k to keep 90 or 95 percent of the variance. If the data is for a model, I choose k by cross-validation, because the best score decides, not the variance."

---

## 5. Scale first, and fit on the training rows only

PCA follows **variance**. A column with big numbers has a big variance, so it wins, even when it means nothing. We show it with the breast cancer data: 30 columns of a cell image, where `area` is in the hundreds and `smoothness` is about 0.1. In scikit-learn, `target` 0 means malignant and 1 means benign (we check it in the code). The data split is the same as Day 1: 398 training rows. PCA does not use the target, and we use the training rows only.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
print("target 0 =", data.target_names[0], "| target 1 =", data.target_names[1])
order = np.random.default_rng(42).permutation(len(data.target))
train = order[:int(0.70 * len(order))]
X = data.data[train]
print("training rows:", len(train), "| smallest and biggest column spread:", X.std(axis=0).min().round(4), X.std(axis=0).max().round(1))
for name, A in [("raw", X), ("scaled", StandardScaler().fit_transform(X))]:
    pca = PCA().fit(A)
    top = [str(name) for name in data.feature_names[np.argsort(-np.abs(pca.components_[0]))[:2]]]
    k95 = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95)) + 1
    print(f"{name:7s} PC1 holds {pca.explained_variance_ratio_[0]:.3f}, PC2 {pca.explained_variance_ratio_[1]:.3f} | PC1 is mostly: {top} | k for 95%: {k95}")
```
```output
target 0 = malignant | target 1 = benign
training rows: 398 | smallest and biggest column spread: 0.0027 582.9
raw     PC1 holds 0.984, PC2 0.015 | PC1 is mostly: ['worst area', 'mean area'] | k for 95%: 1
scaled  PC1 holds 0.446, PC2 0.194 | PC1 is mostly: ['mean concave points', 'mean concavity'] | k for 95%: 10
```

Without scaling, **PC1 is just the `area` columns** and "holds 98%" of the variance, because their numbers are huge. That is a fact about units, not about cancer. After `StandardScaler` (every column has mean 0 and standard deviation 1, Day 11), the picture is fair: PC1 holds 45%, and 10 axes keep 95%.

**When not to scale:** when all columns have the **same unit and meaning**, as the 64 pixels of the digits. Scaling can then hurt: it can blow up pixels that are almost always 0 (section 9 shows the loss, and dataset practice lesson 7 looks at the reason).

**Fit on the training rows only.** The axes are learned from data, so they are part of the model. If you fit PCA on training and validation rows together, the validation rows have helped to make the axes: that is **leakage** (Day 9 and Day 21). The first digits axis turns by 6 degrees when 269 more rows join:

```python
import numpy as np
from sklearn.decomposition import PCA
from reduce_tools import digits_split

X, y, X_val, y_val = digits_split()
alone = PCA(2).fit(X).components_[0]
together = PCA(2).fit(np.vstack([X, X_val])).components_[0]
print("angle between the two first axes, in degrees:", round(float(np.degrees(np.arccos(abs(alone @ together)))), 1))
```
```output
angle between the two first axes, in degrees: 6.4
```

The right way: `scaler.fit` and `pca.fit` on the training rows, then `.transform` on validation and test rows. A `Pipeline` does this for you, also inside cross-validation.

**Quick check:** a table has `income` (in dollars) and `age` (in years). Which column wins PC1 without scaling?

**Interview answer:**
> "PCA follows variance, so I standardise columns that have different units first. I fit the scaler and PCA on the training rows only, and I only transform the validation and test rows."

---

## 6. Measure: a classifier on PCA features

Does the compressed table still work for a model? We train a **k-nearest-neighbours** classifier (Day 23, k = 5 neighbours) and a logistic regression (Day 18) on the PCA scores. **This is the first time the labels are used**, and only to measure. The PCA is inside a `Pipeline`, so in each fold of the 5-fold cross-validation (CV) it is fitted on the training part of the fold only. We choose by **CV**; the validation rows are the check (269 rows: one row is 0.37 points).

```python
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from reduce_tools import digits_split

X, y, X_val, y_val = digits_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("  k   KNN CV   KNN validation   logistic CV")
for k in [2, 5, 10, 15, 20, 28, 40, 64]:
    knn = make_pipeline(PCA(k), KNeighborsClassifier(5))
    logistic = make_pipeline(PCA(k), LogisticRegression(max_iter=3000))
    print(f"{k:3d}   {cross_val_score(knn, X, y, cv=cv).mean():.4f}   {knn.fit(X, y).score(X_val, y_val):14.4f}   {cross_val_score(logistic, X, y, cv=cv).mean():11.4f}")
```
```output
  k   KNN CV   KNN validation   logistic CV
  2   0.6277           0.5799        0.6173
  5   0.9149           0.8922        0.8504
 10   0.9753           0.9777        0.9244
 15   0.9793           0.9963        0.9459
 20   0.9841           0.9926        0.9499
 28   0.9865           0.9888        0.9618
 40   0.9849           0.9888        0.9658
 64   0.9849           0.9851        0.9706
```

- With **2 axes** KNN is right about 6 times in 10. With **10** axes it is above 0.97.
- KNN reaches 0.98 with about 20 axes and then stays flat (0.985 to 0.986 from 28 axes on). The curve rises fast, then bends: this is the **plateau**. More axes add nothing.
- The logistic regression is below KNN for every k, and its CV score is still rising from 40 to 64 axes (0.966 to 0.971).
- Do not choose k from one validation score. At k = 15 the validation score is 0.9963 but the CV score is 0.9793: one row is 0.37 points, so the validation scores are noisy.

**Quick check:** why is the PCA inside the pipeline, and not applied to the whole table before cross-validation?

**Interview answer:**
> "I score a model on the PCA features for different k, with cross-validation, and I pick the smallest k at the start of the plateau. PCA must be inside the pipeline so that it is fitted on the training part of each fold only."

---

## 7. LDA: a reducer that uses the labels

**A story.** You want to tell two kinds of fruit apart. The weights of the fruits vary a lot (small to large, in both kinds), but one kind is a little **redder**. PCA looks for the biggest spread: it finds the weight axis, which is useless. You need the axis where the **kinds differ**.

**Definition:** **LDA (linear discriminant analysis)** used as a reducer finds the axes that **separate the classes best**: the class **means far apart**, and each class **narrow**. It is **supervised**: it needs the labels, so we fit it on the training rows and their labels. (On Day 24 you used the same maths as a classifier. Today we keep only the axes.)

**New maths: two scatter matrices.** Let `μ` be the mean of all rows, `μ_c` the mean of class c, and `n_c` its number of rows.

```text
within-class scatter   Sw = Σ_c Σ_{x in c} (x − μ_c)(x − μ_c)ᵀ       how wide each class is
between-class scatter  Sb = Σ_c n_c (μ_c − μ)(μ_c − μ)ᵀ              how far the class means are from the centre
for an axis w:         J(w) = (wᵀ Sb w) ÷ (wᵀ Sw w)                    far apart divided by wide
```

The best axes **maximise J**. The answer is the generalised eigenproblem `Sb w = λ Sw w` (the same as `Sw⁻¹ Sb w = λ w`): the axis with the biggest λ is the best. `Sb` has at most **(number of classes − 1)** non-zero eigenvalues, so LDA gives at most that many axes: 1 for two classes, 9 for the ten digits.

**By hand (made up).** Class 0 has the 4 points (0,0), (4,0), (0,2), (4,2). Class 1 is the same shape moved up by 3: (0,3), (4,3), (0,5), (4,5). The class means are (2, 1) and (2, 4), and the overall mean is (2, 2.5).

```text
Sw (one class: x differs by ±2, y by ±1):  [[16, 0], [0, 4]] for each class  →  Sw = [[32, 0], [0, 8]]
Sb: the mean gaps are (0, −1.5) and (0, 1.5):  4 × 2.25 + 4 × 2.25 = 18          →  Sb = [[0, 0], [0, 18]]
J for the x axis (1, 0):  0 ÷ 32 = 0          J for the y axis (0, 1):  18 ÷ 8 = 2.25
```

The spread of the points is biggest along **x** (variance 4.57 against 3.71), so **PCA picks the x axis, which has no class information**. LDA picks the **y axis** (J = 2.25), where the classes are apart.

```python
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from reduce_tools import lda_fit, pca_fit, scatter_matrices

A = np.array([[0, 0], [4, 0], [0, 2], [4, 2]], dtype=float)         # class 0, made up for practice
X = np.vstack([A, A + [0, 3]])                                      # class 1: the same shape, 3 higher
y = np.array([0] * 4 + [1] * 4)
Sw, Sb = scatter_matrices(X, y)
print("Sw:", Sw.tolist(), "| Sb:", Sb.tolist())
pca_axis = pca_fit(X)[1][:, 0]
lda_axis, lda_value = lda_fit(X, y, 1)
lda_axis = lda_axis[:, 0] / np.linalg.norm(lda_axis[:, 0])
print("PCA axis:", np.abs(pca_axis).round(3), "| LDA axis:", np.abs(lda_axis).round(3), "| J of the LDA axis:", lda_value.round(2))
for name, axis in [("PCA", pca_axis), ("LDA", lda_axis)]:
    low, high = X[y == 0] @ axis, X[y == 1] @ axis
    print(f"{name}: class means on the axis {abs(low.mean()):.2f} and {abs(high.mean()):.2f} | the classes overlap: {high.min() < low.max() and low.min() < high.max()}")
direction = LinearDiscriminantAnalysis(solver="eigen").fit(X, y).scalings_[:, 0]
print("sklearn LDA axis:", np.abs(direction / np.linalg.norm(direction)).round(3))
```
```output
Sw: [[32.0, 0.0], [0.0, 8.0]] | Sb: [[0.0, 0.0], [0.0, 18.0]]
PCA axis: [1. 0.] | LDA axis: [0. 1.] | J of the LDA axis: [2.25]
PCA: class means on the axis 2.00 and 2.00 | the classes overlap: True
LDA: class means on the axis 1.00 and 4.00 | the classes overlap: False
sklearn LDA axis: [0. 1.]
```

Now the digits, with the labels of the training rows. Three pixels are always 0, so `Sw` could not be inverted: we drop them first. We compare the **share of each axis** with scikit-learn's LDA (`solver="eigen"`).

```python
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from reduce_tools import digits_split, lda_fit, scatter_matrices

X, y, X_val, y_val = digits_split()
keep = X.std(axis=0) > 0                                    # three pixels never change in the training rows
Sw, Sb = scatter_matrices(X[:, keep], y)
print("columns kept:", int(keep.sum()), "| rank of Sb:", np.linalg.matrix_rank(Sb), "(classes - 1 = 9)")
vectors, values = lda_fit(X[:, keep], y, 9)
sk = LinearDiscriminantAnalysis(solver="eigen").fit(X[:, keep], y)
print("my share of each axis:     ", (values / values.sum()).round(3))
print("sklearn share of each axis:", sk.explained_variance_ratio_.round(3))
```
```output
columns kept: 61 | rank of Sb: 9 (classes - 1 = 9)
my share of each axis:      [0.292 0.183 0.164 0.12  0.081 0.064 0.044 0.03  0.022]
sklearn share of each axis: [0.292 0.183 0.164 0.12  0.081 0.064 0.044 0.03  0.022]
```

![The training digits on the first two axes of PCA and of LDA](plots/pca_vs_lda.png)

Both pictures use the training rows. Each marker is one digit (see the legend). In the **PCA** picture, 0, 1, 4 and 6 form groups, and 5, 7, 8 and 9 lie on top of each other in the middle. In the **LDA** picture, 0, 4 and 6 are even farther from the others, and 1, 5, 7, 8 and 9 still overlap in the middle. Two axes are too few for ten classes, but LDA is a little better with them (the table below).

Now the comparison that matters: the same classifier on the first k axes of each reducer, with CV on the training rows. LDA is inside the pipeline, so in each fold it sees only the labels of the training part.

```python
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from reduce_tools import digits_split

X, y, X_val, y_val = digits_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print(" k   PCA + KNN   LDA + KNN    (5-fold CV accuracy)")
for k in [1, 2, 3, 5, 9]:
    pca = cross_val_score(make_pipeline(PCA(k), KNeighborsClassifier(5)), X, y, cv=cv).mean()
    lda = cross_val_score(make_pipeline(LinearDiscriminantAnalysis(n_components=k), KNeighborsClassifier(5)), X, y, cv=cv).mean()
    print(f"{k:2d}   {pca:9.4f}   {lda:9.4f}")
```
```output
 k   PCA + KNN   LDA + KNN    (5-fold CV accuracy)
 1      0.3453      0.3843
 2      0.6277      0.6563
 3      0.7645      0.8170
 5      0.9149      0.9181
 9      0.9761      0.9650
```

![Accuracy of KNN on the first k axes of PCA and of LDA](plots/k_curve.png)

**Read the table honestly.** With very few axes (1 to 3), **LDA is better** (0.82 against 0.76 at 3 axes): it spends its few axes on separating the classes. At 5 axes they are equal (0.918 and 0.915). At 9 axes **PCA is better** (0.976 against 0.965): LDA keeps only what separates the class means, and the digits have more structure than that. LDA also cannot make more than 9 axes.

| | PCA | LDA |
|---|---|---|
| uses the labels | no | **yes** |
| goal | most variance | classes far apart, narrow |
| how many axes | up to d | at most classes − 1 |
| risk | the biggest variance may be useless | needs labels; assumes classes have similar shape (Day 24); can overfit with few rows per class |
| use it when | no labels, or you need a general compression | the next step is a classification |

**Quick check:** you have 3 classes and 100 columns. What is the most LDA axes you can get?

**Interview answer:**
> "PCA finds the axes of most variance and ignores the labels. LDA uses the labels: it finds the axes where the class means are far apart compared with the spread inside each class. LDA gives at most classes minus one axes, and it often separates classes better in 2 or 3 axes, but it needs labels."

---

## 8. t-SNE and UMAP: pictures only

**A story.** A map of a country shows **which towns are close**. It does not keep every distance. A flat map of the globe must bend something.

**Definition:** **t-SNE** and **UMAP** place each row as a **point in 2-D** so that rows that are **neighbours in the original space stay neighbours** in the picture. They are **non-linear**: no straight rotation can do this.

**How t-SNE works, in words.**
1. For each pair of rows `i, j` in the original space, compute `p_ij`: how likely `i` would pick `j` as its neighbour. Near rows get a big `p`. The width of the "neighbourhood" is set by the **perplexity** (roughly: how many neighbours each point cares about; typical 5 to 50).
2. Put the points in 2-D (we start from the PCA picture). Compute `q_ij` for the picture in the same way, with a heavy-tailed curve (a Student-t curve) that lets far points sit far apart.
3. Move the points a little, many times (gradient descent, Day 6), to make `Q` look like `P`. The cost is the **Kullback–Leibler divergence**:

```text
KL(P ‖ Q) = Σ p_ij × ln( p_ij ÷ q_ij )          ln = natural logarithm
```

**By hand (made up).** Three pairs, with `P = (0.6, 0.3, 0.1)`. A picture `Q1 = (0.5, 0.3, 0.2)` is close to `P`. A picture `Q2 = (0.2, 0.3, 0.5)` puts the closest pair far apart.

```text
KL(P‖Q1) = 0.6 ln(0.6/0.5) + 0.3 ln(0.3/0.3) + 0.1 ln(0.1/0.2) = 0.1094 + 0 − 0.0693 = 0.0401
KL(P‖Q2) = 0.6 ln(0.6/0.2) + 0.3 ln(0.3/0.3) + 0.1 ln(0.1/0.5) = 0.6592 + 0 − 0.1609 = 0.4982
```

The cost is **small when Q is like P**, and big when two neighbours are far apart in the picture. **UMAP** has the same goal with another recipe: it builds a graph of each row's nearest neighbours, then arranges the points in 2-D to keep the graph. It scales better to big tables (our 1,257 rows are too few to show it) and often keeps a little more of the big picture. Its main settings are `n_neighbors` (like perplexity) and `min_dist` (how tightly points may touch).

How good is a picture? **Trustworthiness** (0 to 1) asks: are the 10 nearest neighbours of each point in the picture also close in the original 64 columns? We compare four 2-D pictures of the training digits. t-SNE and UMAP **change a little from one computer or library version to another**, so we round to two decimals and you may see a different last digit.

```python
import warnings
import numpy as np
import umap
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE, trustworthiness
from reduce_tools import digits_split

warnings.filterwarnings("ignore")
X, y, X_val, y_val = digits_split()
pictures = {
    "PCA": PCA(2).fit_transform(X),
    "LDA (uses labels)": LinearDiscriminantAnalysis(n_components=2).fit(X, y).transform(X),
    "t-SNE": TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(X),
    "UMAP": umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1, compatibility_layout=True).fit_transform(X),
}
for name, E in pictures.items():
    print(f"{name:18s} trustworthiness of 10 neighbours: {trustworthiness(X, E, n_neighbors=10):.2f}")
print("t-SNE has a transform() for new rows:", hasattr(TSNE(), "transform"))
p, q1, q2 = np.array([0.6, 0.3, 0.1]), np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.3, 0.5])
print("KL by hand:", round(float(np.sum(p * np.log(p / q1))), 4), round(float(np.sum(p * np.log(p / q2))), 4))
```
```output
PCA                trustworthiness of 10 neighbours: 0.82
LDA (uses labels)  trustworthiness of 10 neighbours: 0.80
t-SNE              trustworthiness of 10 neighbours: 0.99
UMAP               trustworthiness of 10 neighbours: 0.99
t-SNE has a transform() for new rows: False
KL by hand: 0.0401 0.4982
```

![t-SNE and UMAP pictures of the training digits](plots/tsne_umap.png)

Most digits form their own island. A few split into two or three islands (digit 1 in t-SNE), and a few rows sit inside another digit's island. (The labels colour the points **after** the pictures were made. t-SNE and UMAP did not see them.)

**What you may read from a t-SNE or UMAP picture:** which rows are neighbours, and which groups exist. **What you may not read:**
- **the distance between two islands:** it can be changed freely by the method;
- **the size or density of an island:** t-SNE spreads dense and thin groups to similar sizes;
- **the empty space:** it is not a measured gap;
- **a "real" group when you used a strange setting:** a bad perplexity can invent islands. Try two or three settings.

**Not for features.** `TSNE` has **no `transform`**: it cannot place a new row, and every run is a new picture. UMAP can transform new rows, but its output still changes with its settings and seed, and its axes mean nothing. For features, use **PCA** (or LDA, or the original columns). We use t-SNE and UMAP **to look**.

**Quick check:** two islands are far apart in a UMAP picture. Can you say the two groups are very different in the original table?

**Interview answer:**
> "t-SNE and UMAP draw each row as a 2-D point so that neighbours stay neighbours. t-SNE minimises the KL divergence between neighbour probabilities in the original space and in the picture. I only use them for pictures: distances between groups and group sizes are not meaningful, and t-SNE cannot transform new rows."

---

## 9. The improve ladder

The task: classify the digits. **Every rung is scored by 5-fold CV on the training rows (the choice rule), and once on the validation rows (the check).** The classifier is the same in all rungs: KNN with 5 neighbours. V0 is the baseline "always say the most common digit". The map asks us to compare t-SNE only as a picture, so it is not a rung (it has no transform).

```python
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from reduce_tools import digits_split

X, y, X_val, y_val = digits_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
rungs = [
    ("V0 most common digit", DummyClassifier(strategy="most_frequent")),
    ("V1 raw pixels + KNN", KNeighborsClassifier(5)),
    ("V2 scaled + KNN", make_pipeline(StandardScaler(), KNeighborsClassifier(5))),
    ("V3 PCA 95% + KNN", make_pipeline(PCA(0.95), KNeighborsClassifier(5))),
    ("V4 scaled + PCA 95% + KNN", make_pipeline(StandardScaler(), PCA(0.95), KNeighborsClassifier(5))),
    ("V5 LDA, 9 axes + KNN (compare)", make_pipeline(LinearDiscriminantAnalysis(n_components=9), KNeighborsClassifier(5))),
]
print(f"{'version':32s}{'columns':>8}{'CV mean':>9}{'CV std':>8}{'validation':>12}")
for name, model in rungs:
    folds = cross_val_score(model, X, y, cv=cv)
    model.fit(X, y)
    width = model[:-1].transform(X[:1]).shape[1] if isinstance(model, Pipeline) else X.shape[1]
    print(f"{name:32s}{width:8d}{folds.mean():9.4f}{folds.std():8.4f}{model.score(X_val, y_val):12.4f}")
```
```output
version                          columns  CV mean  CV std  validation
V0 most common digit                  64   0.1066  0.0015      0.0781
V1 raw pixels + KNN                   64   0.9849  0.0089      0.9851
V2 scaled + KNN                       64   0.9721  0.0121      0.9740
V3 PCA 95% + KNN                      28   0.9865  0.0082      0.9888
V4 scaled + PCA 95% + KNN             40   0.9690  0.0141      0.9777
V5 LDA, 9 axes + KNN (compare)         9   0.9650  0.0122      0.9740
```

Read the ladder:
- **V1 is already strong** (0.985): all 64 columns have the same unit and meaning, and KNN works well in 64 dimensions here.
- **V2 scaling made it worse** (0.972). A likely reason: scaling gives every pixel the same weight, including the pixels that are almost always 0, so a rare dark pixel looks huge (dataset practice, lesson 7 tests this idea, and it explains only part of the loss). Scaling helped in section 5, where the units differ. Here it does not. We keep the result.
- **V3 PCA 95%** keeps the score (0.987 against 0.985, a difference far smaller than the fold spread of about 0.01) with **28 columns instead of 64**. The win is **compression**, not accuracy. V4 (scaled first) loses again.
- **V5 LDA** has fewer columns (9) and a lower score here. It is a **different tool**: use it when you need few, class-focused axes (section 7).

**PCA before a model is best** with many correlated columns or a slow, distance-based model. **It is a bad choice** when you must explain each feature to a customer.

**Quick check:** V2 (scaling) lowered the score. Does that prove that scaling is a bad idea?

**Interview answer:**
> "I improve a model in steps. I score every step with cross-validation on the training rows, and I check once on the validation rows. If a step does not help, I report it and I do not keep it. Scaling is needed when the units differ, and it can hurt when all columns share one unit."

---

## 10. Error analysis: which digits get confused?

First, the **picture-sized** mistake: a classifier on only 2 PCA axes (the left picture of section 7). Then the real mistakes of V1 and V3 on the validation rows. We list "true digit → answer".

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from reduce_tools import digits_split

X, y, X_val, y_val = digits_split()
two = make_pipeline(PCA(2), KNeighborsClassifier(5)).fit(X, y)
wrong = confusion_matrix(y_val, two.predict(X_val))
np.fill_diagonal(wrong, 0)
top = np.dstack(np.unravel_index(np.argsort(-wrong.ravel())[:4], wrong.shape))[0]
print("2 axes, most common mistakes (true -> answer: rows):", [(int(a), int(b), int(wrong[a, b])) for a, b in top])
for name, model in [("raw pixels", KNeighborsClassifier(5)), ("PCA 95%", make_pipeline(PCA(0.95), KNeighborsClassifier(5)))]:
    answer = model.fit(X, y).predict(X_val)
    print(f"{name}: {int(np.sum(answer != y_val))} mistakes out of {len(y_val)}:",
          [(int(a), int(b)) for a, b in zip(y_val[answer != y_val], answer[answer != y_val])])
```
```output
2 axes, most common mistakes (true -> answer: rows): [(7, 1, 8), (2, 3, 6), (8, 1, 6), (5, 8, 6)]
raw pixels: 4 mistakes out of 269: [(4, 7), (5, 6), (8, 1), (8, 1)]
PCA 95%: 3 mistakes out of 269: [(4, 7), (5, 6), (8, 1)]
```

With 2 axes the mistakes are the digits that **overlap in the picture**: 7 and 8 are taken for 1, 2 for 3, and 5 for 8 (these groups touch in section 7). That is a loss of information, and more axes cure it. With all pixels, 4 rows are wrong. With 28 axes, 3 rows are wrong: the same rows, except one 8. A difference of **one row** in 269 is not reliable, so we do not say that PCA is more accurate. To decide between V1 and V3 we would need a bigger validation set or repeated CV.

**Quick check:** PCA fixed one of the 4 mistakes of raw KNN on 269 validation rows. Can you say PCA is more accurate?

**Interview answer:**
> "I list the wrong rows and look for a pattern. With a small validation set, a difference of one or two rows is noise, so I do not claim a win. I use repeated cross-validation or more data to decide."

---

## 11. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `np.linalg.eigh` | eigenvalues and vectors of a symmetric matrix | learning PCA | sorted small to big; the sign is free |
| `PCA(n_components)` | PCA by the covariance matrix or by SVD (it picks); `n_components=0.95` keeps 95% of the variance | compressing, de-noising | fit on training rows only; scale first when units differ |
| `pca.explained_variance_ratio_` | share of each axis | choosing k | the variance may be noise |
| `LinearDiscriminantAnalysis(n_components)` | supervised axes | before a classifier; pictures | at most classes − 1 axes; needs labels |
| `TSNE` | non-linear 2-D picture | looking at neighbours | no `transform`; slow for big n; settings change the picture |
| `umap.UMAP` | non-linear 2-D picture | looking; sometimes a first step for clustering | pass `random_state`; results differ across versions |
| `trustworthiness` | how well a picture keeps neighbours | comparing pictures | not a score for a model |

---

## 12. The workflow, common mistakes and the day summary

```text
split first → scale if the units differ → PCA (fit on training) → scree plot → choose k by the next model's CV score
class-focused axes? try LDA          a picture? t-SNE or UMAP, and only look
```

| Mistake | Fix |
|---|---|
| PCA on columns with different units | standardise first |
| PCA or LDA fitted on train and test together, or outside CV | fit on training rows only, inside a `Pipeline` |
| choosing k by the variance alone | choose by the score of the model that uses the axes |
| reading distances between islands, or using t-SNE coordinates as features | read neighbours only; use PCA, LDA or the original columns |

| Idea | One line |
|---|---|
| PCA | rotate to uncorrelated axes sorted by variance; keep the first k |
| Eigenvalue | the variance on its axis; the shares add up to 1 |
| Reconstruction | `Z Wᵀ + mean`; the error is the dropped eigenvalues × (n − 1) |
| Scaling | needed when units differ; harmful here for the pixels |
| LDA | supervised; classes far apart and narrow; at most classes − 1 axes |
| t-SNE, UMAP | pictures of neighbours; not features; settings matter |

**Done when:** your PCA equals scikit-learn's up to sign (the `test_pca_fit` test passes), and you can explain all six lines of the idea table aloud.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
