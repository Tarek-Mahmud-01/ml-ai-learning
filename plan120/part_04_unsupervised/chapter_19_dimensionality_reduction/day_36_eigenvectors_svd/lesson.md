# Day 36 — Eigenvectors, the covariance matrix and SVD: the maths behind PCA

[← Day page](README.md)

On Day 35 a Gaussian mixture drew **tilted ellipses**, and we said that their axes are the **eigenvectors** of a covariance matrix. Today we learn what that means. On Day 37 we use the same tools to build **PCA**, so this day is the maths that makes PCA easy.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [svd_tools.py](svd_tools.py): it loads the 239 penguin **training** rows and the grey picture.

**Data and the split.** The tiny matrices are **made for practice**, to calculate by hand. The covariance matrices come from the **239 penguin training rows** (Day 1 split): we only **describe** these rows, and we predict nothing, so no validation or test rows are loaded. The pictures (a digit and a flower) are compressed whole: each is a **matrix to approximate, not a model to test**, so they need no split and no test rows.

| Symbol | Meaning |
|---|---|
| `A`, `v` | a matrix (a table of numbers, Day 7); a vector (a list of numbers) |
| `I` | the identity matrix: 1 on the diagonal, 0 elsewhere. `A·I = A` |
| `λ` | "lambda": an **eigenvalue** |
| `C`, `Xc` | the covariance matrix; the data table `X` with every column's mean subtracted |
| `U`, `S`, `Vᵀ`, `σ` | the three parts of the SVD (many books write `Σ` for `S`; we keep `Σ` for "add them all"); `σ` ("sigma") is one number of `S` |
| `‖A‖` | the **size** of a matrix: the square root of the sum of the squares of all its numbers (the Frobenius norm) |

---

## 1. Eigenvectors: the directions that are only stretched

**A story.** Draw a grid on a rubber sheet and pull it with both hands. Most arrows on the sheet are **turned** and stretched. But there are special directions where an arrow is only **made longer or shorter**, and it keeps pointing the same way.

**Definition:** a **matrix** `A` moves every vector `x` to a new vector `A x`. An **eigenvector** of `A` is a vector `v` (not all zeros) that `A` **does not turn**: `A v = λ v`. The number `λ` is the **eigenvalue**: how much the eigenvector is stretched (`λ = 3`: three times longer; `λ = −1`: flipped). Any multiple of an eigenvector is also one, so we use the length 1, and its **sign is free**.

**By hand.** `A = [[2, 1], [1, 2]]`. We need `(A − λI) v = 0` with `v ≠ 0`. That is possible only when the **determinant** of `A − λI` is 0 (otherwise only `v = 0` solves it). Day 7 gave the determinant of `[[a, b], [c, d]]`: it is `a·d − b·c`.

```text
det [[2−λ, 1], [1, 2−λ]] = (2−λ)² − 1 = λ² − 4λ + 3 = (λ − 3)(λ − 1) = 0      so  λ = 3  and  λ = 1
λ = 3:  [[−1, 1], [1, −1]] v = 0   gives  v₁ = v₂        so  v = (1, 1) ÷ √2 = (0.7071, 0.7071)
λ = 1:  [[ 1, 1], [1,  1]] v = 0   gives  v₁ = −v₂       so  v = (1, −1) ÷ √2
```

For any 2 × 2 matrix, `λ² − (trace)·λ + (determinant) = 0`, where the **trace** is the sum of the diagonal. So `λ = (trace ± √(trace² − 4·det)) ÷ 2`. Two checks: the eigenvalues add up to the trace (3 + 1 = 4 = 2 + 2), and they multiply to the determinant (3 × 1 = 3 = 4 − 1).

```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])                     # made for practice
values, vectors = np.linalg.eig(A)
for i in np.argsort(values)[::-1]:                          # biggest eigenvalue first
    v = vectors[:, i] * np.sign(vectors[0, i])              # the sign of an eigenvector is free: we make its first number positive
    print(f"lambda = {values[i]:.4f}, v = {v.round(4).tolist()}, A v = {(A @ v).round(4).tolist()}, lambda v = {(values[i] * v).round(4).tolist()}")
print("trace", np.trace(A), "= sum of the eigenvalues", values.sum().round(4), "| det", round(np.linalg.det(A), 4), "= product", values.prod().round(4))
B = np.array([[2.0, 0.0], [1.0, 3.0]])                      # not symmetric
print("not symmetric, eigenvalues:", np.sort(np.linalg.eig(B)[0]))
R = np.array([[0.0, -1.0], [1.0, 0.0]])                     # a turn by 90 degrees: no direction stays
print("a 90 degree turn, eigenvalues:", np.linalg.eig(R)[0])
```
```output
lambda = 3.0000, v = [0.7071, 0.7071], A v = [2.1213, 2.1213], lambda v = [2.1213, 2.1213]
lambda = 1.0000, v = [0.7071, -0.7071], A v = [0.7071, -0.7071], lambda v = [0.7071, -0.7071]
trace 4.0 = sum of the eigenvalues 4.0 | det 3.0 = product 3.0
not symmetric, eigenvalues: [2. 3.]
a 90 degree turn, eigenvalues: [0.+1.j 0.-1.j]
```

`A v` and `λ v` are the same, as the definition says. `eig` works for any square matrix; a **non-symmetric** matrix can have eigenvectors that are not at a right angle; and a **turn** by 90 degrees has **no real eigenvector** (all its arrows turn), so its eigenvalues are complex (`0+1j`).

![A stretches the plane along its eigenvectors](plots/eigen_geometry.png)

In the left picture, the unit circle becomes an ellipse: its long axis is the eigenvector with `λ = 3`, and its short axis is the eigenvector with `λ = 1`. The red arrow (a non-eigenvector) is turned. **A symmetric matrix** (the same numbers above and below the diagonal, like every covariance matrix) always has **real eigenvalues and eigenvectors at right angles**. For these matrices use `np.linalg.eigh`: it is faster, it returns eigenvectors that are exactly at right angles, and it sorts the eigenvalues.

**Quick check 1:** A 2 × 2 matrix has trace 5 and determinant 6. What are its eigenvalues?

**Interview answer:**
> "An eigenvector of a matrix is a direction that the matrix only stretches or flips, and does not turn. The eigenvalue is the stretch factor. In data science the eigenvectors of the covariance matrix are the directions along which the data spread."

---

## 2. The covariance matrix

On Day 3 you met the covariance of two columns. With p columns we need all the pairs, so we put them in a table, the **covariance matrix** `C`, a p × p table: the **variances** on the diagonal, and the **covariance of each pair** outside it. `C` is symmetric.

```text
C = Xcᵀ Xc ÷ (n − 1)        Xc = X with the mean of each column subtracted ("centred")        n = the number of rows
```

Why it works: entry (i, j) of `Xcᵀ Xc` is `Σ over the rows (xᵢ − mean of xᵢ)(xⱼ − mean of xⱼ)`, exactly the sum of Day 3.

**By hand.** Four points (made for practice): (1, 2), (2, 3), (3, 5), (4, 6). Means: 2.5 and 4. Centred rows: (−1.5, −2), (−0.5, −1), (0.5, 1), (1.5, 2). Sums: `Σdx² = 2.25 + 0.25 + 0.25 + 2.25 = 5`; `Σdy² = 4 + 1 + 1 + 4 = 10`; `Σdx·dy = 3 + 0.5 + 0.5 + 3 = 7`. Divide by n − 1 = 3: `C = [[1.6667, 2.3333], [2.3333, 3.3333]]`.

```python
import numpy as np

X = np.array([[1, 2], [2, 3], [3, 5], [4, 6]], dtype=float)      # four points (made for practice)
Xc = X - X.mean(axis=0)                                           # step 1: centre each column
C = Xc.T @ Xc / (len(X) - 1)                                      # step 2: C = Xc^T Xc / (n - 1)
print("means:", X.mean(axis=0).tolist(), "| centred rows:", Xc.tolist())
print("Xc^T Xc =", (Xc.T @ Xc).tolist(), "| C =", C.round(4).tolist(), "| same as np.cov:", bool(np.allclose(C, np.cov(X.T))))
```
```output
means: [2.5, 4.0] | centred rows: [[-1.5, -2.0], [-0.5, -1.0], [0.5, 1.0], [1.5, 2.0]]
Xc^T Xc = [[5.0, 7.0], [7.0, 10.0]] | C = [[1.6667, 2.3333], [2.3333, 3.3333]] | same as np.cov: True
```

**Careful:** `np.cov(X)` treats **rows as variables**. For a table with one row for each sample, write `np.cov(X.T)`, or `rowvar=False`.

**Quick check 2:** For two columns that are standardised (mean 0, standard deviation 1), what are the numbers on the diagonal of `C`, and what is the number outside it?

**Interview answer:**
> "The covariance matrix holds the variance of each column on the diagonal and the covariance of each pair outside it. I compute it as the centred data transposed times the centred data, divided by n minus 1. It is symmetric."

---

## 3. The eigenvectors of C: the directions of the spread

**Why we care.** Take any direction, as a vector `v` of length 1. Project every row on it: `z = Xc v`, one number for each row. The **variance of z** is `vᵀ C v`. If `v` is an eigenvector, `C v = λ v`, so `vᵀ C v = λ`. Therefore:

- the **eigenvalue** is the **variance of the data along its eigenvector**;
- the eigenvector with the **largest** eigenvalue is the direction of the **biggest spread**;
- the eigenvectors of the symmetric `C` are at **right angles**, so they make **new axes**;
- the eigenvalues add up to the **trace** of `C`, the **total variance**.

**By hand,** with the four points: trace 5, determinant `1.6667 × 3.3333 − 2.3333² = 0.1111`. So `λ² − 5λ + 0.1111 = 0`, `λ = (5 ± √(25 − 0.4444)) ÷ 2 = 4.9777` and `0.0223`. For `λ = 4.9777`: `(1.6667 − 4.9777) v₁ + 2.3333 v₂ = 0`, so `v₂ = 1.419 v₁`, and the length-1 vector is `(0.576, 0.817)`.

```python
import numpy as np

X = np.array([[1, 2], [2, 3], [3, 5], [4, 6]], dtype=float)      # the same four points
Xc = X - X.mean(axis=0)
C = Xc.T @ Xc / (len(X) - 1)
values, vectors = np.linalg.eigh(C)                               # eigh is for symmetric tables; it sorts from small to large
values, vectors = values[::-1], vectors[:, ::-1]                  # biggest first
print("eigenvalues:", values.round(4).tolist(), "| sum", values.sum().round(4), "= trace of C", np.trace(C).round(4))
for i in range(2):
    v = vectors[:, i] * np.sign(vectors[0, i])                    # the sign is free: make the first number positive
    print(f"eigenvector {v.round(4).tolist()}: variance of the rows along it = {(Xc @ v).var(ddof=1):.4f}, share of the total {values[i] / values.sum():.4f}")
print("the two eigenvectors are at a right angle: dot product", round(abs(float(vectors[:, 0] @ vectors[:, 1])), 6))
```
```output
eigenvalues: [4.9777, 0.0223] | sum 5.0 = trace of C 5.0
eigenvector [0.576, 0.8174]: variance of the rows along it = 4.9777, share of the total 0.9955
eigenvector [0.8174, -0.576]: variance of the rows along it = 0.0223, share of the total 0.0045
the two eigenvectors are at a right angle: dot product 0.0
```

The four points lie almost on a line, so **99.55%** of the variance sits along one direction.

**A real example.** The standardised flipper length and body mass of the 239 training penguins. For two standardised columns, `C = [[1, r], [r, 1]]` (`r` = the Pearson r of Day 3). Its eigenvalues are `1 + r` and `1 − r`, and, when r is not 0, its eigenvectors are `(1, 1)` and `(1, −1)` (divided by √2): the "both big together" direction and the "one big, one small" direction.

```python
import numpy as np
from svd_tools import penguin_train, standardise

train = penguin_train()
Z = standardise(train[["flipper_length_mm", "body_mass_g"]].values)           # two columns, standardised
C = Z.T @ Z / (len(Z) - 1)
r = np.corrcoef(Z.T)[0, 1]
values, vectors = np.linalg.eigh(C)
print("covariance matrix of the standardised columns:", C.round(4).tolist(), "| Pearson r:", round(r, 4))
print("eigenvalues:", values[::-1].round(4).tolist(), "| 1 + r and 1 - r:", round(1 + r, 4), round(1 - r, 4))
for i in [1, 0]:
    v = vectors[:, i] * np.sign(vectors[0, i])
    print(f"eigenvector {v.round(4).tolist()}: the variance of the rows along it is {(Z @ v).var(ddof=1):.4f}")
```
```output
covariance matrix of the standardised columns: [[1.0, 0.869], [0.869, 1.0]] | Pearson r: 0.869
eigenvalues: [1.869, 0.131] | 1 + r and 1 - r: 1.869 0.131
eigenvector [0.7071, 0.7071]: the variance of the rows along it is 1.8690
eigenvector [0.7071, -0.7071]: the variance of the rows along it is 0.1310
```

With r = 0.869, **93%** of the variance (1.869 of 2) lies along the "size" direction, shown in the right picture above (each arrow is `2·√λ` long: two standard deviations). The second direction (0.131) is the leftover, "heavy for its flipper length or not".

**Finding the biggest eigenvector from scratch: power iteration.** Multiply a vector by `C` again and again, and shorten it to length 1 after each step. The part of the vector along the biggest eigenvector grows `λ₁ ÷ λ₂` times faster than the rest, so the vector turns towards it. We use all 4 penguin columns.

```python
import numpy as np
from svd_tools import PENGUIN_COLS, penguin_train, standardise

Z = standardise(penguin_train()[PENGUIN_COLS].values)       # 239 training penguins, 4 columns, mean 0 and spread 1
C = Z.T @ Z / (len(Z) - 1)                                   # the covariance matrix of section 3 (here: the correlation matrix)
values, vectors = np.linalg.eigh(C)                          # eigh: for symmetric tables. Values come from small to large
best = values[-1]


def power_iteration(A, steps):
    v = np.ones(len(A)) / np.sqrt(len(A))                    # any start vector
    for _ in range(steps):
        v = A @ v                                            # stretch: the direction of the biggest eigenvalue grows fastest
        v = v / np.linalg.norm(v)                            # keep the length at 1
    return v @ A @ v, v


print("steps   estimate of the biggest eigenvalue   error")
for steps in [1, 2, 3, 5, 10]:
    estimate, v = power_iteration(C, steps)
    print(f"{steps:5d}   {estimate:30.6f}   {abs(estimate - best):.1e}")
print("eigh gives", round(best, 6), "| the direction agrees (cosine):", round(abs(float(v @ vectors[:, -1])), 6))
```
```output
steps   estimate of the biggest eigenvalue   error
    1                         2.540251   2.3e-01
    2                         2.749933   1.8e-02
    3                         2.766681   1.3e-03
    5                         2.768016   7.4e-06
   10                         2.768023   1.7e-11
eigh gives 2.768023 | the direction agrees (cosine): 1.0
```

After 10 steps the error is about `10⁻¹¹`. The speed depends on `λ₂ ÷ λ₁` (here 0.27): each step, the direction gets closer by about this factor, and the eigenvalue estimate by its square (0.07). A small ratio means a fast result. (Libraries use better methods, but this idea is behind many of them.)

**Quick check 3:** A direction has variance 1.869 and the total variance is 2. What share of the variance is along it?

**Interview answer:**
> "The eigenvectors of the covariance matrix are the directions of the data's spread, at right angles to each other. Each eigenvalue is the variance along its eigenvector, so the biggest eigenvalue marks the direction of the largest spread. That is the idea of PCA."

---

## 4. Why we centre the data first

The covariance matrix is made from the **differences from the mean**, so it ignores where the cloud sits. If we forget to centre, the biggest "direction" is often just **the direction from the origin to the cloud**. A simulated cloud (made for practice) sits around (10, 10) and is long along (1, −1):

```python
import numpy as np

rng = np.random.default_rng(0)                                    # a simulation: a cloud around (10, 10), long along the direction (1, -1)
along = rng.normal(0, 2.0, 300)
across = rng.normal(0, 0.5, 300)
X = np.array([10.0, 10.0]) + np.outer(along, [1, -1]) / np.sqrt(2) + np.outer(across, [1, 1]) / np.sqrt(2)
for name, M in [("not centred", X), ("centred", X - X.mean(axis=0))]:
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    v = Vt[0] * np.sign(Vt[0][0])
    print(f"{name:12s} first direction {v.round(3).tolist()} | share of the energy {s[0] ** 2 / (s ** 2).sum():.4f}")
print("the true long direction is [0.707, -0.707]; the mean points along [0.707, 0.707]")
```
```output
not centred  first direction [0.704, 0.711] | share of the energy 0.9797
centred      first direction [0.715, -0.699] | share of the energy 0.9458
the true long direction is [0.707, -0.707]; the mean points along [0.707, 0.707]
```

**Without centring,** the first direction is (0.704, 0.711): it points at the **mean** (0.707, 0.707) and carries 98% of the "energy" (the sum of squares). That tells us where the cloud is and nothing about its shape. **With centring,** the first direction is (0.715, −0.699), near the true long direction (0.707, −0.707). Standardising (dividing by the standard deviation) is a second step: it makes the columns count equally (Day 11). It is needed when the columns have different units.

**Quick check 4:** After centring, what is the mean of every column of `Xc`?

**Interview answer:**
> "I centre the data first because the covariance describes the spread around the mean. Without centring, the first direction just points from the origin to the mean of the data, so it shows the location and not the shape."

---

## 5. SVD: rotate, stretch, rotate

Eigenvectors need a **square** matrix. Most tables are **not** square (239 rows, 4 columns). The **singular value decomposition (SVD)** works for **every** matrix:

```text
A = U S Vᵀ        A: m × n       Vᵀ: a turn (of the inputs)       S: a stretch, with σ₁ ≥ σ₂ ≥ ... ≥ 0 on the diagonal       U: a turn (of the outputs)
```

The numbers `σ` are the **singular values**. The columns of `V` are the **right singular vectors** (directions in the input space), and the columns of `U` are the **left singular vectors**. They are linked by `A vᵢ = σᵢ uᵢ`. And `AᵀA = V S² Vᵀ`, so **σᵢ² are the eigenvalues of AᵀA**, and we can find the SVD with eigenvalues.

**By hand,** `A = [[3, 0], [4, 5]]`. `AᵀA = [[25, 20], [20, 25]]`: trace 50, determinant `625 − 400 = 225`, so `λ² − 50λ + 225 = 0`, `λ = 45` and `5`. The singular values are `σ₁ = √45 = 6.708` and `σ₂ = √5 = 2.236`. The eigenvectors of `AᵀA` are `v₁ = (1, 1) ÷ √2` and `v₂ = (1, −1) ÷ √2`. Then `uᵢ = A vᵢ ÷ σᵢ`: `u₁ = (3, 9) ÷ √2 ÷ 6.708 = (0.316, 0.949)` and `u₂ = (3, −1) ÷ √2 ÷ 2.236 = (0.949, −0.316)`.

```python
import numpy as np

A = np.array([[3.0, 0.0], [4.0, 5.0]])                            # made for practice
U, s, Vt = np.linalg.svd(A)
print("singular values:", s.round(4).tolist(), "| eigenvalues of A^T A:", np.sort(np.linalg.eigvalsh(A.T @ A))[::-1].round(4).tolist(), "= s squared:", (s ** 2).round(4).tolist())
flip = np.sign(Vt[:, 0])                                          # make the first number of each row of V^T positive: the signs are free
U, Vt = U * flip, Vt * flip[:, None]
print("U =", U.round(4).tolist())
print("V^T =", Vt.round(4).tolist())
print("U S V^T gives A back:", bool(np.allclose(U @ np.diag(s) @ Vt, A)))
A1 = s[0] * np.outer(U[:, 0], Vt[0])                              # the rank-1 approximation
print("rank 1:", A1.round(4).tolist(), "| error", round(np.linalg.norm(A - A1), 4), "= the second singular value", round(s[1], 4))
```
```output
singular values: [6.7082, 2.2361] | eigenvalues of A^T A: [45.0, 5.0] = s squared: [45.0, 5.0]
U = [[0.3162, 0.9487], [0.9487, -0.3162]]
V^T = [[0.7071, 0.7071], [0.7071, -0.7071]]
U S V^T gives A back: True
rank 1: [[1.5, 1.5], [4.5, 4.5]] | error 2.2361 = the second singular value 2.2361
```

(The signs of a column of `U` and the matching row of `Vᵀ` can both flip: we made the first numbers positive.) The picture shows the three steps.

![The SVD of a 2 x 2 matrix: turn, stretch, turn](plots/svd_steps.png)

**Rank-k approximation.** A matrix is a **sum of layers**: `A = σ₁ u₁ v₁ᵀ + σ₂ u₂ v₂ᵀ + ...`. Each layer is a column times a row (a "rank-1" matrix), and the **first layers are the largest**. `A_k` keeps the first k layers. **Eckart–Young:** `A_k` is the **best** possible rank-k approximation of `A`, and its error is exactly `‖A − A_k‖² = σ_{k+1}² + σ_{k+2}² + ...`. Here `A₁ = [[1.5, 1.5], [4.5, 4.5]]` and the error is `σ₂ = 2.2361`, as the output shows.

**Quick check 5:** For `A = [[3, 0], [4, 5]]`, what is the size `‖A‖`? (Hint: `‖A‖² = σ₁² + σ₂²`.)

**Interview answer:**
> "SVD writes any matrix as U times S times V transpose: a rotation, a stretch along the axes, and another rotation. The singular values say how important each direction is. Keeping the biggest k gives the best rank-k approximation of the matrix."

---

## 6. SVD and PCA: the same answer

Take the centred table `Xc` (n rows, p columns) with `Xc = U S Vᵀ`. Then `Xcᵀ Xc = V S² Vᵀ`, so

```text
C = Xcᵀ Xc ÷ (n − 1) = V · (S² ÷ (n − 1)) · Vᵀ         the eigenvectors of C are the columns of V, and  λᵢ = σᵢ² ÷ (n − 1)
```

We check this on the 4 standardised penguin columns:

```python
import numpy as np
from svd_tools import PENGUIN_COLS, penguin_train, standardise

Z = standardise(penguin_train()[PENGUIN_COLS].values)             # centred, 239 rows, 4 columns
C = Z.T @ Z / (len(Z) - 1)
values, vectors = np.linalg.eigh(C)
values, vectors = values[::-1], vectors[:, ::-1]                  # biggest first
U, s, Vt = np.linalg.svd(Z, full_matrices=False)
print("eigenvalues of C:      ", values.round(4).tolist())
print("s squared / (n - 1):   ", (s ** 2 / (len(Z) - 1)).round(4).tolist())
print("cosine between each eigenvector and each row of V^T:", [round(abs(float(vectors[:, i] @ Vt[i])), 6) for i in range(4)])
print("share of the variance for each direction:", (values / values.sum()).round(4).tolist(), "| the first two:", round(values[:2].sum() / values.sum(), 4))
```
```output
eigenvalues of C:       [2.768, 0.7551, 0.3693, 0.1076]
s squared / (n - 1):    [2.768, 0.7551, 0.3693, 0.1076]
cosine between each eigenvector and each row of V^T: [1.0, 1.0, 1.0, 1.0]
share of the variance for each direction: [0.692, 0.1888, 0.0923, 0.0269] | the first two: 0.8808
```

The eigenvalues agree. The eigenvectors agree up to the sign (the cosine is 1). So the SVD of the centred data **is** the eigen-decomposition of `C`, and it is more exact because we never form `XᵀX` (scikit-learn's PCA often uses the SVD; Day 37 says when). The first two directions hold **88%** of the variance of the four columns: this is the **explained variance** of Day 37.

**Quick check 6:** The centred data has the singular values 10 and 2, and n = 101 rows. What are the variances along the two directions?

**Interview answer:**
> "For centred data X, the right singular vectors of X are the eigenvectors of its covariance matrix, and the eigenvalues are the squared singular values divided by n minus 1. So PCA can be computed with an SVD of the centred data, which is more accurate than forming the covariance matrix."

---

## 7. Compress a picture with SVD

A grey picture **is** a matrix: one number for each pixel. **First a tiny one:** the 8 × 8 picture of a hand-written "0" (the scikit-learn digits, grey levels 0 to 16). We draw it with characters, from light to dark, and then keep only the first k layers of its SVD:

```python
import numpy as np
from sklearn.datasets import load_digits

A = load_digits().images[0]                          # a hand-written "0": 8 x 8 pixels, grey levels from 0 to 16
U, s, Vt = np.linalg.svd(A)
shade = " .:-=+*#%@"                                 # from light to dark


def draw(M):                                         # one text line for each pixel row, two characters for each pixel
    return ["".join(shade[min(int(v / 16 * 10), 9)] * 2 for v in np.clip(M, 0, 16)[i]) for i in range(8)]


approx = [(U[:, :k] * s[:k]) @ Vt[:k] for k in (1, 2, 3)]
print("   ".join(f"{name:16s}" for name in ["original", "k = 1", "k = 2", "k = 3"]))
for lines in zip(draw(A), *[draw(M) for M in approx]):
    print("   ".join(lines))
print("singular values:", s.round(1).tolist(), "| rank:", np.linalg.matrix_rank(A))
print("relative error for k = 1, 2, 3:", [round(float(np.linalg.norm(A - M) / np.linalg.norm(A)), 3) for M in approx])
```
```output
original           k = 1              k = 2              k = 3
    --%%++             ==::::--..         ::##++..           ::%%++
    %%@@**@@--       ..@@++==%%==       ..@@%%####::       ..@@%%**##::
  ..@@..  **++       ..##==--**--       ::%%    ##==       ::%%..  ##++
  ::##    ++++       ..++--::==::       ::**    **==       ::**    ++++
  --++    ++++         ++::::==::       ..++    ++--       ::++    ++==
  ::**    ##==       ..**----++::       ::##    ##==       ::##    ##==
  ..%%--**##         ..%%==--##--       ..##++==**::         %%--++%%
    --%%**             ==::::--..         --##**..           ::%%++
singular values: [48.3, 25.0, 8.0, 6.0, 3.5, 0.6, 0.0, 0.0] | rank: 6
relative error for k = 1, 2, 3: [0.49, 0.192, 0.127]
```

With **three layers** of six, a "0" is easy to read (relative error 0.127). **Now a real photo.** Each pixel is a number from 0 (black) to 255 (white). We use `flower.jpg` of scikit-learn (427 × 640 pixels), in grey. **Rank-k storage:** instead of the 273,280 pixels we keep `k` columns of `U` (427 numbers each), `k` rows of `Vᵀ` (640 numbers each) and `k` values of `S`: `k × (427 + 640 + 1)` numbers. **Energy** is the sum of squares, `‖A‖² = Σσᵢ²`. We do **not** centre a picture: we want the pixels back.

```python
import numpy as np
from svd_tools import flower_grey

A = flower_grey()                                              # a grey picture: 427 rows and 640 columns of numbers from 0 to 255
U, s, Vt = np.linalg.svd(A, full_matrices=False)
print("picture:", A.shape, "| mean grey level", round(A.mean(), 1), "| numbers stored:", A.size)
print("shapes: U", U.shape, "s", s.shape, "V^T", Vt.shape, "| biggest singular values:", s[:5].round(0).tolist())
energy = np.cumsum(s ** 2) / (s ** 2).sum()                   # the share of the energy (sum of squares) kept by the first k terms
for share in [0.95, 0.99]:
    k = int(np.searchsorted(energy, share)) + 1
    print(f"{share:.0%} of the energy needs k = {k} terms")
print("energy kept by k = 1, 5, 20:", energy[[0, 4, 19]].round(4).tolist())
```
```output
picture: (427, 640) | mean grey level 61.9 | numbers stored: 273280
shapes: U (427, 427) s (427,) V^T (427, 640) | biggest singular values: [38048.0, 9332.0, 8020.0, 5023.0, 3476.0]
95% of the energy needs k = 5 terms
99% of the energy needs k = 30 terms
energy kept by k = 1, 5, 20: [0.8415, 0.9512, 0.9843]
```

The first singular value (38048) is far above the others, because it carries the **average brightness** of the picture. Now the rank-k pictures. **Relative error** is `‖A − A_k‖ ÷ ‖A‖`; "mistake per pixel" is the root of the mean squared pixel error, in grey levels.

```python
import numpy as np
from svd_tools import flower_grey, rank_k

A = flower_grey()
U, s, Vt = np.linalg.svd(A, full_matrices=False)
energy = np.cumsum(s ** 2) / (s ** 2).sum()
print("  k   energy kept   relative error   sqrt(1 - energy)   mistake per pixel   numbers stored")
for k in [1, 5, 20, 30, 50, 100]:
    Ak = rank_k(U, s, Vt, k)
    error = np.linalg.norm(A - Ak) / np.linalg.norm(A)         # Frobenius norms
    rmse = np.sqrt(((A - Ak) ** 2).mean())
    stored = k * (A.shape[0] + A.shape[1] + 1)                 # k columns of U, k rows of V^T, k singular values
    print(f"{k:3d}   {energy[k - 1]:11.4f}   {error:14.4f}   {np.sqrt(1 - energy[k - 1]):16.4f}   {rmse:11.1f} levels   {stored / A.size:9.1%}")
```
```output
  k   energy kept   relative error   sqrt(1 - energy)   mistake per pixel   numbers stored
  1        0.8415           0.3981             0.3981          31.6 levels        0.4%
  5        0.9512           0.2209             0.2209          17.5 levels        2.0%
 20        0.9843           0.1255             0.1255          10.0 levels        7.8%
 30        0.9904           0.0982             0.0982           7.8 levels       11.7%
 50        0.9955           0.0674             0.0674           5.4 levels       19.5%
100        0.9990           0.0323             0.0323           2.6 levels       39.1%
```

![The picture with k = 1, 5, 20 and 30 layers](plots/flower_ranks.png)

![The error and the energy against k](plots/error_vs_k.png)

- The two error columns are the same: **error = √(1 − energy)**, as Eckart–Young says. So **95% of the energy is not a 5% error**: it is a **0.22** relative error (22%), and the picture at k = 5 is a blur of the flower. 99% of the energy (k = 30) gives a relative error of 0.098, and the picture looks good.
- The error falls fast at first and then slowly: the first layers hold the broad shapes (k = 1 is a grid made from one column times one row), and the later layers hold fine detail.
- It saves space only while `k × 1068 < 273,280`, so for `k < 256`.

**Quick check 7:** For a picture of 100 × 200 pixels, how many numbers does the rank-5 form store, and how many does the picture have?

**Interview answer:**
> "I take the SVD of the picture, keep the k biggest singular values with their columns and rows, and store only those: k times (m plus n plus 1) numbers. The error is the square root of the energy I throw away, so I choose k from the error I accept, not only from a percentage of energy."

---

## 8. The improve ladder: how many layers?

Every number comes from section 7 (picture 427 × 640; stored numbers are a share of 273,280).

| Version | k | Energy kept | Relative error | Mistake per pixel (grey levels) | Numbers stored |
|---|---|---|---|---|---|
| V1 | 1 | 0.8415 | 0.3981 | 31.6 | 0.4% |
| V2 | 5 (95% of the energy) | 0.9512 | 0.2209 | 17.5 | 2.0% |
| V3 | 20 | 0.9843 | 0.1255 | 10.0 | 7.8% |
| V4 | 30 (99% of the energy) | 0.9904 | 0.0982 | 7.8 | 11.7% |
| V5 | 50 | 0.9955 | 0.0674 | 5.4 | 19.5% |

The map's rule ("keep 95% of the energy") picks **k = 5**, which still has a relative error of 0.22. For a picture, I would choose by the **error I can accept** (say 0.10: k = 30) and by the storage I can pay. The same rule on **centred** data ("keep 95% of the **variance**", Day 37) is stricter and needs more layers, because the energy of a centred table is its variance, and no average brightness inflates the first term. The error is still `√(1 − 0.95) = 0.22` of the centred data, so for PCA too we look at the error and not only at the percentage. In real software, photos are stored with other methods (such as JPEG), which are cheaper to compute; SVD is the teaching tool.

**Quick check 8:** A designer says the relative error must stay below 0.10. Which k of the table do you take?

**Interview answer:**
> "I build the ladder of k, and for each k I look at the relative error, the energy kept and the share of numbers stored. I take the smallest k that meets the error I can accept. The error is the square root of one minus the energy kept, so a percentage of energy alone can mislead."

---

## 9. Error analysis: where is the picture wrong?

At k = 20 (a relative error of 0.1255), which pixels are wrong?

```python
import numpy as np
from svd_tools import flower_grey, rank_k

A = flower_grey()
U, s, Vt = np.linalg.svd(A, full_matrices=False)
A20 = rank_k(U, s, Vt, 20)
error = (A - A20) ** 2                                             # squared error of each pixel
edge = np.hypot(*np.gradient(A))                                   # how fast the grey level changes around each pixel
edge_pixels = edge >= np.quantile(edge, 0.9)                       # the 10% of pixels with the sharpest change
print(f"the 10% sharpest pixels hold {error[edge_pixels].sum() / error.sum():.0%} of the squared error")
print(f"mean error in grey levels: sharp pixels {np.sqrt(error[edge_pixels].mean()):.1f}, the other pixels {np.sqrt(error[~edge_pixels].mean()):.1f}")
print(f"the 10% of pixels with the largest error hold {np.sort(error.ravel())[::-1][:A.size // 10].sum() / error.sum():.0%} of the squared error")
print("pixels that went below 0 or above 255 after the approximation:", int(((A20 < 0) | (A20 > 255)).sum()), "of", A.size)
```
```output
the 10% sharpest pixels hold 58% of the squared error
mean error in grey levels: sharp pixels 23.9, the other pixels 6.8
the 10% of pixels with the largest error hold 80% of the squared error
pixels that went below 0 or above 255 after the approximation: 556 of 273280
```

- The errors sit at **edges**: the 10% sharpest pixels hold 58% of the squared error (about 24 grey levels of error against 7). The petal edges need many layers, the smooth background needs few.
- A rank-k picture can go outside 0 to 255 (here 556 pixels), so we **clip** the numbers before we show the picture.
- The worst 10% of the pixels hold 80% of the squared error: a few hard places make most of the error.

**Quick check 9:** Would a picture of one flat colour need 1 layer or many?

**Interview answer:**
> "Low-rank approximation is good on smooth, correlated data and weak on sharp details. I look at where the error sits: here at the edges. If the sharp details matter, I need more layers, or another method."

---

## 10. Libraries, common mistakes and summary

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `np.linalg.eig(A)` | eigenvalues and eigenvectors of any square matrix | a general matrix | not sorted; may give complex numbers; eigenvectors are in the **columns** |
| `np.linalg.eigh(C)` | the same, for a **symmetric** matrix | covariance matrices | values from **small to large**; reverse them |
| `np.linalg.svd(A, full_matrices=False)` | `U`, `s`, `Vt` | any table, any shape | it returns `Vt` (V transposed), and `s` as a list |
| `np.cov(X.T)` | the covariance matrix | exploring | rows are variables unless you transpose |
| `sklearn.decomposition.TruncatedSVD`, `scipy.sparse.linalg.svds` | only the top k terms | very big or sparse matrices | no centring |

**Common mistakes:** not centring · reading the eigenvalues in the wrong order · comparing eigenvectors without allowing a sign flip · using `Vt` as if it were `V` · using `eig` on a symmetric matrix and trusting the order · choosing k by energy alone.

| Idea | One line |
|---|---|
| Eigenvector | `A v = λ v`: a direction that is only stretched; λ is the stretch |
| Covariance matrix | `C = Xcᵀ Xc ÷ (n − 1)`; variances on the diagonal |
| Eigen of C | eigenvector = direction of spread; eigenvalue = variance along it |
| Centring | the covariance describes the spread around the mean |
| SVD | `A = U S Vᵀ`: rotate, stretch, rotate; `σ² = eigenvalues of AᵀA` |
| SVD and C | `λ = σ² ÷ (n − 1)`, eigenvectors = the columns of V |
| Rank-k | the best k layers; error² = the energy that is left out |

**Done when:** you can find the eigenvalues of a 2 × 2 matrix by hand, you can show that the SVD of centred data gives the eigenvectors of its covariance matrix, and you can compress a picture with SVD and **report the error** (for example: k = 30 keeps 99% of the energy, has a relative error of 0.098, and stores 11.7% of the numbers).

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
