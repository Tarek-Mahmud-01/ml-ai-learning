# Day 36 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The code imports [svd_tools.py](svd_tools.py).

| Dataset | One row is... | From |
|---|---|---|
| `penguins.csv` | one penguin (we load the 239 **training** rows only) | Palmer Penguins, CC0 |
| `flower.jpg`, `china.jpg` | one grey picture (a matrix of pixels) | scikit-learn sample images, CC BY 2.0 |
| small tables | **made for practice** | written in the code |

We describe the training rows and compress pictures: nothing is predicted, so the validation and test rows are not used.

---

## Lesson 1 — Eigenvalues from the trace and the determinant
**Predict:** use `λ² − trace·λ + determinant = 0` by hand for the three matrices. Which one has a negative eigenvalue?

```python
import numpy as np

for A in [np.array([[4.0, 1.0], [2.0, 3.0]]), np.array([[3.0, 0.0], [0.0, 5.0]]), np.array([[1.0, 2.0], [2.0, 1.0]])]:
    trace, det = np.trace(A), np.linalg.det(A)
    print(A.tolist(), f"| trace {trace:.0f}, determinant {det:.0f} | eigenvalues", np.sort(np.linalg.eigvals(A))[::-1].round(4).tolist())
```

<details><summary>Check after you try</summary>

`[[4, 1], [2, 3]]`: `λ² − 7λ + 10 = 0`, so **5 and 2**. `[[3, 0], [0, 5]]` (a diagonal matrix): the eigenvalues are the numbers on the diagonal, **5 and 3**. `[[1, 2], [2, 1]]`: `λ² − 2λ − 3 = 0`, so **3 and −1**. A negative eigenvalue **flips** the eigenvector. A covariance matrix never has a negative eigenvalue: a variance cannot be negative.
</details>

---

## Lesson 2 — Why scaling matters before looking for directions (penguins)
**Predict:** the four penguin columns are in millimetres and in grams. How much of the variance will the first direction hold in raw units, and which column will it follow?

```python
import numpy as np
from svd_tools import PENGUIN_COLS, penguin_train, standardise

raw = penguin_train()[PENGUIN_COLS].values
for name, X in [("raw units", raw), ("standardised", standardise(raw))]:
    values, vectors = np.linalg.eigh(np.cov(X.T))
    values, vectors = values[::-1], vectors[:, ::-1]
    first = vectors[:, 0] * np.sign(vectors[np.argmax(np.abs(vectors[:, 0])), 0])
    print(f"{name:13s} share of the variance in the first direction: {values[0] / values.sum():.4f} | its numbers for (bill length, bill depth, flipper, mass): {first.round(3).tolist()}")
```

<details><summary>Check after you try</summary>

In raw units the first direction holds **99.99%** of the variance, and it is almost exactly the **body mass** axis (the number for mass is 1.0, the others are below 0.02). The grams are numbers of about 4000, so their variance (about 640,000) is far larger than the variance of the millimetres (about 4 to 200). This direction only says "mass is the biggest number". After standardising, the first direction holds **69.2%**, and it mixes bill length, flipper length and mass with a **negative** weight for bill depth (the same picture as Day 3: bill depth goes against the others). Always scale columns that have different units.
</details>

---

## Lesson 3 — How fast is power iteration?
**Predict:** the speed depends on the ratio `λ₂ ÷ λ₁`. How many steps does it need when the ratio is 0.1, and when it is 0.99?

```python
import numpy as np

print("lambda2 / lambda1   steps until the eigenvalue estimate is within 1e-6 of the truth")
for ratio in [0.1, 0.5, 0.9, 0.99]:
    A = np.diag([1.0, ratio])                       # the biggest eigenvalue is 1; the second is `ratio` (made for practice)
    v = np.array([1.0, 1.0]) / np.sqrt(2)
    steps = 0
    while abs(v @ A @ v - 1.0) > 1e-6:
        v = A @ v
        v = v / np.linalg.norm(v)
        steps += 1
    print(f"{ratio:17.2f}   {steps}")
```

<details><summary>Check after you try</summary>

**3 steps** for a ratio of 0.1, 10 for 0.5, 55 for 0.9 and **459** for 0.99. Each step shrinks the share of the second direction by the ratio, so a ratio near 1 means two almost equal eigenvalues and a very slow separation. Libraries use better methods (they also find all eigenvalues at once), but this explains why two almost equal eigenvalues are hard to separate.
</details>

---

## Lesson 4 — A column that repeats the others (rank)
**Predict:** a table has 4 columns, but the third is the first plus the second. How many non-zero singular values does it have?

```python
import numpy as np

rng = np.random.default_rng(0)                       # made for practice: 6 rows, the third column is the first plus the second
X = rng.integers(1, 10, size=(6, 2)).astype(float)
X = np.column_stack([X, X[:, 0] + X[:, 1], rng.integers(1, 10, 6)])
s = np.linalg.svd(X, compute_uv=False)
print("singular values of the table:", s.round(2).tolist())
print("rank:", np.linalg.matrix_rank(X), "| the last singular value is below 1e-10:", bool(s[-1] < 1e-10))
print("the covariance matrix has an eigenvalue of 0:", bool(abs(np.linalg.eigvalsh(np.cov(X.T))[0]) < 1e-10), "| so it cannot be inverted")
```

<details><summary>Check after you try</summary>

**Three.** The rank is 3, the last singular value is about 0, and the covariance matrix has an eigenvalue of 0, so it cannot be inverted. This is the collinearity of Day 7 (`XᵀX` is singular): the normal equation fails, and a ridge penalty (Day 14) fixes it. SVD shows it at once: the number of non-zero singular values is the number of independent directions. In real data the last value is small but not exactly 0, so we look at **how small** it is.
</details>

---

## Lesson 5 — A second picture: the temple
**Predict:** the temple photo has sharp edges and a lot of detail. Does it need fewer or more layers than the flower for the same error?

```python
import numpy as np
from sklearn.datasets import load_sample_image
from svd_tools import flower_grey, rank_k

pictures = {"flower": flower_grey(), "temple": load_sample_image("china.jpg").astype(float).mean(axis=2)}
print("picture   energy at k=1   k for 95%   k for 99%   relative error at k = 20   at k = 50")
for name, A in pictures.items():
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    energy = np.cumsum(s ** 2) / (s ** 2).sum()
    errors = [np.linalg.norm(A - rank_k(U, s, Vt, k)) / np.linalg.norm(A) for k in (20, 50)]
    print(f"{name:8s} {energy[0]:12.4f} {int(np.searchsorted(energy, 0.95)) + 1:11d} {int(np.searchsorted(energy, 0.99)) + 1:11d} {errors[0]:20.4f} {errors[1]:14.4f}")
```

<details><summary>Check after you try</summary>

**More.** For the same k the temple has a **larger** error (0.1364 against 0.1255 at k = 20, and 0.1028 against 0.0674 at k = 50), and it needs **54** layers for 99% of the energy against 30 for the flower. Look at the energy at k = 1: 0.9149 for the temple, because it is a bright picture (its average brightness is large), so the 95% rule gives only k = 3. That shows again that 95% of the energy can be a poor target for a picture. A smooth picture (a blurred flower in a dark background) is closer to a low-rank matrix than a picture of many edges.
</details>

---

## Final task: report to a web designer
A designer wants to store the flower picture in less space with SVD, and says: **"Keep 95% of the energy."** Write 4 sentences:
1. What k does the 95% rule give, and what is the relative error of that picture?
2. Why is a 95% energy rule not a 5% error?
3. Which k would you choose, and what share of the numbers does it store?
4. What would you check next (for example, where the errors sit, and whether the picture needs clipping)?

Put your answer in [results_log.md](results_log.md).
