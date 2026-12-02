# Day 25 — Support vector machines: the widest street

[← Chapter page](../README.md)

Logistic regression (Day 18) looks at **all** rows to place a boundary. A support vector machine (SVM) asks a different
question: **which boundary leaves the widest empty street between the classes?** Only the rows nearest to the street matter.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

| Symbol | Meaning |
|---|---|
| `w`, `b`, `‖w‖` | the weights and the bias of a line (`w · x + b`); `‖w‖ = √(w₁² + w₂² + ...)`, the length of `w` |
| `y` | the class, written **−1 or +1** in this day (not 0 and 1) |
| `C`, `γ`, `ε` | the price of a mistake; the width of the RBF bell; the half-width of the SVR tube |

---

## 1. The idea: the widest street

**A story.** Two villages want a road between them. The road should be as far as possible from the nearest houses on both
sides. Only the **nearest houses** decide where the road goes. Houses far away do not matter.

**Definition:** a **support vector machine** draws the line (in many columns: a **hyperplane**) that separates the classes
with the **widest margin**. The **margin** is the width of the empty street. The **support vectors** are the training rows
that touch the edges of the street. **Kernels** bend the line, and **SVR** uses the same idea for numbers (section 9).

| Step | What happens | When | Who |
|---|---|---|---|
| 1 Choose | the kernel, `C` (and `γ`) | before training | **you** |
| 2 Train | find `w` and `b` for the widest street: an optimisation | training | computer |
| 3 Keep | only the support vectors are needed for later | after training | computer |
| 4 Predict | the sign of `w · x + b`: which side of the line | prediction | computer |

**Good choice** for small and medium tables with many columns and a clear gap between the classes. **Bad choice** for
millions of rows (section 12), for raw columns that were not scaled, and when you need probabilities (SVM gives a distance
to the line, not a probability).

**Quick check 1:** Which training rows decide where the line goes: all of them, or only some?

**Interview answer:**
> "An SVM finds the separating line with the widest margin. Only the support vectors, the rows that touch the margin, decide the line. Kernels let it draw curved boundaries."

---

## 2. The data, the positive class and the baseline

**Two moons** is a made-up simulation (`make_moons`): two half-circles that overlap a little. We split like Day 1 (seed 42).
**Breast cancer** is real. We want to find **malignant** (the **positive class**). scikit-learn codes malignant as 0, so we check
by code. Only training and validation rows are used.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer, make_moons

X, y = make_moons(n_samples=600, noise=0.25, random_state=0)             # made for practice
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]                                       # the other rows are the test set: not used
print("moons: rows", n, " train", len(train), " validation", len(val), " test", n - b, " classes in train", np.bincount(y[train]))
print("moons baseline 'always class 0': validation errors", int(np.sum(y[val] == 1)), "of", len(val))

data = load_breast_cancer()
print("scikit-learn's classes 0 and 1:", data.target_names)
yb = (data.target == 0).astype(int)                                      # 1 = malignant = positive class
n, order = len(yb), np.random.default_rng(42).permutation(len(yb))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
print("breast cancer: rows", n, " train", len(train), " validation", len(val), " malignant in validation", yb[val].sum())
print("baseline 'always benign': validation errors", int(yb[val].sum()), "of", len(val))
```
```output
moons: rows 600  train 420  validation 90  test 90  classes in train [210 210]
moons baseline 'always class 0': validation errors 45 of 90
scikit-learn's classes 0 and 1: ['malignant' 'benign']
breast cancer: rows 569  train 398  validation 85  malignant in validation 29
baseline 'always benign': validation errors 29 of 85
```

**Quick check 2:** In `yb`, which number means malignant? What is the baseline accuracy on the 85 validation rows?

**Interview answer:**
> "I name the positive class and check how scikit-learn codes it. Then I measure a majority-class baseline, so I know what a useless model scores."

---

## 3. New maths 1: the line, the margin and `‖w‖`

In two columns, the set of points with `w · x + b = 0` is a **line**. The vector `w` points at right angles to it. The
**distance** of a point `x` to the line is `|w · x + b| ÷ ‖w‖`. A row is on the correct side when `y × (w · x + b) > 0`.

**The scale rule.** We may multiply `w` and `b` by any number without moving the line. So we choose the scale so that
the **closest rows** have `y × (w · x + b) = 1`, and every other row has a bigger number:

```text
y_i × (w · x_i + b)  ≥  1  for every row        closest rows: exactly 1        distance of those rows to the line: 1 ÷ ‖w‖
margin (the width of the street) = 2 ÷ ‖w‖      so the widest street means the SMALLEST ‖w‖
```

**By hand (made for practice).** Class −1: (1,1), (1,3), (0,2). Class +1: (3,2), (4,3), (5,1). Take the line `x₁ = 2`,
that is `w = (1, 0)` and `b = −2`:

| Row | `w · x + b` | `y × (w · x + b)` | Is it on the street edge? |
|---|---|---|---|
| (1,1) class −1 | 1 − 2 = −1 | **1** | yes |
| (1,3) class −1 | −1 | **1** | yes |
| (0,2) class −1 | 0 − 2 = −2 | 2 | no |
| (3,2) class +1 | 3 − 2 = 1 | **1** | yes |
| (4,3) class +1 | 2 | 2 | no |
| (5,1) class +1 | 3 | 3 | no |

All numbers are at least 1, so the rule holds. The margin is `2 ÷ ‖(1,0)‖ = 2`. Could a shorter `w` work? `w = (0.5, 0)` with `b = −1` gives
`y × f = 0.5` for the edge rows: the rule fails. So `w = (1, 0)` is the smallest, and the three edge rows are the **support vectors**.
**Check:** `w` is a sum of the support vectors, each with a weight `α` (alpha): `w = Σ α_i y_i x_i`. Here
`0.5·(3,2) − 0.25·(1,1) − 0.25·(1,3) = (1.5 − 0.25 − 0.25, 1 − 0.25 − 0.75) = (1, 0)`. ✓

```python
import numpy as np
from sklearn.svm import SVC

X = np.array([[1, 1], [1, 3], [0, 2], [3, 2], [4, 3], [5, 1]], float)       # made for practice
y = np.array([-1, -1, -1, 1, 1, 1])
svm = SVC(kernel="linear", C=1e6).fit(X, y)                                   # a huge C: almost no mistakes allowed
w, b = svm.coef_[0], svm.intercept_[0]
print("w =", w.round(2) + 0.0, " b =", round(b, 2), " margin 2 / ||w|| =", round(2 / np.linalg.norm(w), 2))
print("y * (w.x + b) for the six rows:", (y * (X @ w + b)).round(2))
print("support vectors:", svm.support_vectors_.tolist(), " alpha * y:", svm.dual_coef_[0].round(2))
```
```output
w = [1. 0.]  b = -2.0  margin 2 / ||w|| = 2.0
y * (w.x + b) for the six rows: [1. 1. 2. 1. 2. 3.]
support vectors: [[1.0, 1.0], [1.0, 3.0], [3.0, 2.0]]  alpha * y: [-0.25 -0.25  0.5 ]
```

![A linear SVM on six points: the boundary, the margin edges and the support vectors](plots/margin.png)

**Quick check 3:** What is the margin width if `w = (3, 4)`?

**Interview answer:**
> "The margin is two divided by the length of w. To get the widest margin I minimise the length of w, while every row stays on its correct side with y times the score at least one. The rows that touch the margin are the support vectors."

---

## 4. New maths 2: hinge loss and the soft margin

Real classes overlap, and no street is empty. We allow rows to enter the street, or even cross the line, and we **charge a
price**. For one row, the price (**slack**) is the **hinge loss**:

```text
hinge = max(0, 1 − y × (w · x + b))        soft-margin objective:   J = ½ ‖w‖²  +  C × (sum of the hinge losses)
```

`max(0, ...)` means "never negative". `½‖w‖²` makes the street wide. `C` is the **price of one unit of mistake**: a big `C`
punishes mistakes and gives a narrow street that fits the training rows closely. A small `C` accepts mistakes for a wide street.

| `y × score` | 2.0 | 0.4 | −0.5 | 1.5 (a −1 row) |
|---|---|---|---|---|
| meaning | correct, outside the street | correct, **inside** the street | **wrong** side | correct, outside |
| hinge loss | **0** | 0.6 | 1.5 | **0** |

**By hand: the price of `C`.** On the six rows of section 3, compare the street 2 wide (`w = (1,0)`, `b = −2`: hinge sum 0)
with a street 4 wide (`w = (0.5, 0)`, `b = −1`). The wide street puts the 3 edge rows inside it, each with `y × f = 0.5`, so
the hinge sum is 3 × 0.5 = 1.5 (the other rows are at 1.0 or more). `J = ½‖w‖² + C × hinge sum`:

```text
street 2 wide:  J = ½ × 1    + C × 0   = 0.5
street 4 wide:  J = ½ × 0.25 + C × 1.5 = 0.125 + 1.5 C        C = 0.05: 0.2 (wins)      C = 1: 1.625 (loses)
```

```python
import numpy as np

margin = np.array([1, 1, 1, -1]) * np.array([2.0, 0.4, -0.5, -1.5])       # made for practice: y * score
print("y * score:", margin, "\nhinge    :", np.maximum(0, 1 - margin))
print("log loss :", np.log(1 + np.exp(-margin)).round(3), " (Day 18, never exactly 0)\nzero-one :", (margin <= 0).astype(int))
X = np.array([[1, 1], [1, 3], [0, 2], [3, 2], [4, 3], [5, 1]], float)
y = np.array([-1, -1, -1, 1, 1, 1])
def objective(w, b, C):
    return 0.5 * w @ w + C * np.maximum(0, 1 - y * (X @ w + b)).sum()
for C in [0.05, 1]:
    print(f"C = {C}: street 2 wide {objective(np.array([1.0, 0.0]), -2.0, C):.3f}   street 4 wide {objective(np.array([0.5, 0.0]), -1.0, C):.3f}")
```
```output
y * score: [ 2.   0.4 -0.5  1.5]
hinge    : [0.  0.6 1.5 0. ]
log loss : [0.127 0.513 0.974 0.201]  (Day 18, never exactly 0)
zero-one : [0 0 1 0]
C = 0.05: street 2 wide 0.500   street 4 wide 0.200
C = 1: street 2 wide 0.500   street 4 wide 1.625
```

Hinge is **exactly 0** for rows outside the street. So those rows have **no say**: only rows on or inside the street (the support vectors) shape the line.

**Quick check 4:** A row has `y × score = 0.3`. Is it correct? What is its hinge loss?

**Interview answer:**
> "The hinge loss is zero for rows that are correct and outside the margin, and grows linearly for rows inside the margin or on the wrong side. The soft-margin objective adds this loss, times C, to half the squared length of w. A large C means few mistakes and a narrow margin, a small C a wide margin."

---

## 5. A linear SVM from scratch: sub-gradient descent

The hinge has a **corner** at `y × score = 1`, so it has no gradient there. A **sub-gradient** is any valid slope at the corner. We
use: rows with `y × score < 1` pull, rows with `y × score ≥ 1` do nothing. For `J = ½‖w‖² + C Σ hinge`:

```text
gradient for w = w − C × Σ over rows with y×score < 1 of (y_i × x_i)        gradient for b = −C × Σ over those rows of y_i
repeat:  w ← w − lr × (gradient for w)      b ← b − lr × (gradient for b)          lr = the step size (Day 6)
```

We train on the scaled breast cancer rows (`+1` = malignant) and compare with `SVC(kernel="linear")`, which solves `J` exactly.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, target = load_breast_cancer(return_X_y=True)
y = np.where(target == 0, 1, -1)                                          # +1 = malignant = positive class
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
Xtr, Xva, ytr, yva = scaler.transform(X[train]), scaler.transform(X[val]), y[train], y[val]
C = 1.0
def objective(w, b):
    return 0.5 * w @ w + C * np.maximum(0, 1 - ytr * (Xtr @ w + b)).sum()
w, b = np.zeros(30), 0.0
for step in range(1, 3001):
    inside = ytr * (Xtr @ w + b) < 1                                      # rows in the street or on the wrong side: they pull
    grad_w, grad_b = w - C * (ytr[inside, None] * Xtr[inside]).sum(axis=0), -C * ytr[inside].sum()
    w, b = w - 0.002 * grad_w, b - 0.002 * grad_b
    if step in (1, 10, 100, 1000, 3000):
        print(f"step {step:>4}: J = {objective(w, b):8.3f}   rows pulling: {inside.sum()}")
library = SVC(kernel="linear", C=C).fit(Xtr, ytr)
print(f"SVC linear: J = {objective(library.coef_[0], library.intercept_[0]):.3f}   support vectors {library.n_support_.sum()}")
mine, theirs = np.where(Xva @ w + b >= 0, 1, -1), library.predict(Xva)
print(f"same answers on {np.sum(mine == theirs)} of {len(yva)} validation rows;  errors: mine {np.sum(mine != yva)}, SVC {np.sum(theirs != yva)}")
print("cosine between my w and the library w:", round(w @ library.coef_[0] / (np.linalg.norm(w) * np.linalg.norm(library.coef_[0])), 4))
```
```output
step    1: J =   84.608   rows pulling: 398
step   10: J =   29.762   rows pulling: 36
step  100: J =   21.277   rows pulling: 29
step 1000: J =   19.551   rows pulling: 26
step 3000: J =   19.461   rows pulling: 24
SVC linear: J = 19.212   support vectors 34
same answers on 85 of 85 validation rows;  errors: mine 2, SVC 2
cosine between my w and the library w: 0.9998
```

`J` falls quickly and ends about 1 % above the exact minimum, with the same answers. We used a **constant** step: near the minimum it
keeps jumping around it a little, so we do not reach the exact value. This is the same idea as the gradient descent of Day 6.

**Quick check 5:** Which rows change `w` in one step of the algorithm?

**Interview answer:**
> "I minimise half the squared norm of w plus C times the hinge losses by sub-gradient descent. Only the rows inside the margin or on the wrong side contribute to the gradient. I check that my objective is close to the library's and that the predictions agree."

---

## 6. New maths 3: the kernel trick

A line cannot split a **ring** from its centre. But in a **new column** such as `x²` it can. A **kernel** gives the dot product
`k(x, z) = φ(x) · φ(z)` of rows in such a bigger space **without building the new columns**. The SVM uses rows only through dot
products (this is the `α` form of section 3), so we can swap the dot product for a kernel.

| Kernel | Formula | The boundary |
|---|---|---|
| linear | `x · z` | straight |
| polynomial | `(γ x · z + r)^d` | curves of degree `d` |
| **RBF** | `exp(−γ ‖x − z‖²)` | smooth, any shape. **1** for the same point, near **0** for far points |

**By hand:** `x = (1, 2)`, `z = (3, 1)`. The polynomial kernel of degree 2 (with `γ = 1`, `r = 0`): `(x · z)² = (3 + 2)² = 25`. The explicit
columns `φ(x) = (x₁², √2·x₁x₂, x₂²)` give `φ(x) = (1, 2.83, 4)` and `φ(z) = (9, 4.24, 1)`, and `φ(x) · φ(z) = 9 + 12 + 4 = 25`. ✓
RBF with `γ = 0.5`: `‖x − z‖² = 4 + 1 = 5`, so `exp(−2.5) = 0.082`.

```python
import numpy as np
from sklearn.metrics.pairwise import polynomial_kernel, rbf_kernel
from sklearn.svm import SVC

x, z = np.array([[1.0, 2.0]]), np.array([[3.0, 1.0]])
phi = lambda v: np.array([v[0] ** 2, np.sqrt(2) * v[0] * v[1], v[1] ** 2])
print("polynomial kernel:", polynomial_kernel(x, z, degree=2, gamma=1, coef0=0)[0, 0], "  explicit columns:", round(phi(x[0]) @ phi(z[0]), 6))
print("RBF, gamma 0.5: x and z", round(rbf_kernel(x, z, gamma=0.5)[0, 0], 4), "  x and x", rbf_kernel(x, x, gamma=0.5)[0, 0],
      "  x and (10, 10)", f"{rbf_kernel(x, [[10.0, 10.0]], gamma=0.5)[0, 0]:.1e}")
line = np.arange(-3.0, 4.0)[:, None]                                        # made for practice: one column
label = np.array([1, 1, -1, -1, -1, 1, 1])                                  # +1 on the outside, -1 in the middle
both = np.hstack([line, line ** 2])
print("one column, linear SVM: errors", int(np.sum(SVC(kernel="linear", C=1000).fit(line, label).predict(line) != label)),
      "  adding the column x squared: errors", int(np.sum(SVC(kernel="linear", C=1000).fit(both, label).predict(both) != label)))
```
```output
polynomial kernel: 25.0   explicit columns: 25.0
RBF, gamma 0.5: x and z 0.0821   x and x 1.0   x and (10, 10) 3.3e-32
one column, linear SVM: errors 3   adding the column x squared: errors 0
```

**Quick check 6:** For which rows is the RBF kernel close to 1, and for which close to 0?

**Interview answer:**
> "The kernel trick replaces the dot product by a kernel function that equals a dot product in a bigger feature space. The SVM only needs dot products, so it fits a straight boundary in that space, which is a curved boundary in the original columns, without building the new columns."

---

## 7. SVC with three kernels (two moons)

We scale the columns with the **training** rows, then fit the same SVM with three kernels. The default `C = 1`; for RBF the default
`γ = "scale"` = `1 ÷ (columns × variance of the scaled data)` = 0.5 here.

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_moons(n_samples=600, noise=0.25, random_state=0)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:420], order[420:510]
scaler = StandardScaler().fit(X[train])
A, B = scaler.transform(X[train]), scaler.transform(X[val])
print("kernel        train errors  validation errors  support vectors (of 420)")
for name, model in [("linear", SVC(kernel="linear")), ("poly, deg 3", SVC(kernel="poly", degree=3)), ("RBF", SVC(kernel="rbf"))]:
    model.fit(A, y[train])
    print(f"{name:<14}{np.sum(model.predict(A) != y[train]):>9}{np.sum(model.predict(B) != y[val]):>16}{model.n_support_.sum():>20}")
```
```output
kernel        train errors  validation errors  support vectors (of 420)
linear               49              16                 123
poly, deg 3          50              15                 135
RBF                  24               8                 101
```

![Linear, polynomial and RBF SVM on two moons](plots/kernels.png)

The **linear** and **polynomial** boundaries cannot follow the bend (about 49 errors in 420). The **RBF** boundary does (24). The polynomial of degree 3
is not much better than a line here. On 90 validation rows, **one row is 1.1 points**.

**Quick check 7:** The RBF model has about 100 support vectors out of 420. What happens to the other rows if we delete them and train again?

**Interview answer:**
> "A linear kernel gives a straight boundary, a polynomial kernel curves of fixed degree, and the RBF kernel smooth boundaries of almost any shape. RBF is the usual first choice for non-linear data. I always scale the columns first, because the kernel is built from distances."

---

## 8. The two settings: `C` and `γ`

`C` is the price of a mistake (section 4). `γ` is the **width of the RBF bell**: a big `γ` makes each support vector affect only a tiny
region, so the boundary can wiggle around single rows. A small `γ` makes very smooth boundaries. Each cell shows
`train errors / validation errors / support vectors`.

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_moons(n_samples=600, noise=0.25, random_state=0)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:420], order[420:510]
scaler = StandardScaler().fit(X[train])
A, B = scaler.transform(X[train]), scaler.transform(X[val])
print(f"{'C':<8}" + "".join(f"gamma = {g:<10}" for g in [0.03, 0.3, 3, 30]))
for C in [0.1, 1, 10, 1000]:
    cells = []
    for gamma in [0.03, 0.3, 3, 30]:
        m = SVC(C=C, gamma=gamma).fit(A, y[train])
        cells.append(f"{np.sum(m.predict(A) != y[train])}/{np.sum(m.predict(B) != y[val])}/{m.n_support_.sum()}")
    print(f"{C:<8}" + "".join(f"{c:<18}" for c in cells))
```
```output
C       gamma = 0.03      gamma = 0.3       gamma = 3         gamma = 30
0.1     48/16/280         41/13/184         20/8/236          16/10/420
1       46/16/159         34/11/115         20/6/99           13/7/298
10      46/15/126         21/7/81           16/7/83           7/8/270
1000    30/11/99          19/5/57           12/9/58           0/10/245
```

![Nine SVMs: C = 0.1, 10, 1000 (rows) and gamma = 0.03, 0.3, 30 (columns)](plots/c_gamma.png)

- **γ = 0.03:** too smooth. The boundary is almost a line: 30 to 48 training errors, whatever `C` is. This is **underfitting** (high bias).
- **γ = 30:** each row has its own island. With `C = 1000`, **0 training errors** but 10 validation errors, and **245 of 420** rows are support
  vectors. This is **overfitting** (high variance, Day 13). With `C = 0.1`, all 420 rows are support vectors.
- **γ = 0.3 with a large C** (10 to 1000) is a good area: 7 and 5 validation errors, and fewer support vectors (81 and 57).
- More support vectors means a more complex model, and slower prediction.

**Quick check 8:** Which setting gives 0 training errors but is not the best on validation rows? What is the name of this problem?

**Interview answer:**
> "C controls how much a mistake costs: a large C gives a narrow margin and can overfit, a small C gives a wide margin and can underfit. Gamma sets how far the influence of one support vector reaches: a large gamma gives a wiggly boundary that overfits, a small gamma an almost linear one. I tune both together on validation data."

---

## 9. SVR: a tube instead of a line

**Support vector regression (SVR)** predicts a number. It fits a curve with a **tube** of half-width `ε` (epsilon) around it. Errors **inside the
tube cost nothing**. Outside, the cost grows with the distance from the tube:

```text
loss = max(0, |y − ŷ| − ε)         objective:  ½ ‖w‖²  +  C × (sum of the losses)          rows inside the tube are NOT support vectors
```

**By hand:** `ε = 0.2`, true `y = 1, 2, 3`, predicted `ŷ = 1.05, 1.7, 2.2`. The errors are 0.05, 0.3, 0.8. The losses are
`max(0, 0.05 − 0.2) = 0`, `max(0, 0.3 − 0.2) = 0.1` and `max(0, 0.8 − 0.2) = 0.6`.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

rng = np.random.default_rng(0)                                              # made for practice: a noisy sine curve
xs = np.sort(rng.uniform(0, 6, 120))
ys = np.sin(xs) + rng.normal(0, 0.15, 120)                                  # the noise has std 0.15
order = np.random.default_rng(42).permutation(120)
train, val = order[:84], order[84:102]                                      # the Day 1 split; the other 18 rows are not used
rmse = lambda pred, rows: np.sqrt(np.mean((pred - ys[rows]) ** 2))
line = LinearRegression().fit(xs[train, None], ys[train])
print("linear regression: validation RMSE", round(rmse(line.predict(xs[val, None]), val), 3))
print("epsilon  support vectors  rows on or outside the tube  train RMSE  validation RMSE")
for eps in [0.01, 0.1, 0.3, 0.6]:
    model = SVR(C=10, gamma=1, epsilon=eps).fit(xs[train, None], ys[train])
    outside = np.sum(np.abs(ys[train] - model.predict(xs[train, None])) >= eps - 1e-3)
    print(f"{eps:<9}{len(model.support_):>10}{outside:>25}{rmse(model.predict(xs[train, None]), train):>16.3f}{rmse(model.predict(xs[val, None]), val):>12.3f}")
```
```output
linear regression: validation RMSE 0.398
epsilon  support vectors  rows on or outside the tube  train RMSE  validation RMSE
0.01             80                       81           0.145       0.171
0.1              43                       43           0.141       0.175
0.3               8                        8           0.181       0.192
0.6               6                        6           0.393       0.365
```

![SVR with a narrow and a wide tube on a noisy sine curve](plots/svr.png)

- The support vectors are the rows **on or outside the tube**. The two counts agree, except for 1 row at `ε = 0.01` (80 and 81). We counted a row as "outside" when it is within 0.001 of the edge, because the solver stops with a small tolerance.
- A wider tube means **fewer support vectors** and a smoother, simpler curve. With `ε = 0.6`, far wider than the noise (0.15), the curve is too flat and
  the validation RMSE jumps to 0.365.
- A straight line cannot follow a sine (0.398): the RBF kernel can, as in classification.

On real data: the diabetes table (Day 1 split, scaled columns). The baseline and the linear regression are the same numbers as on Day 23.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

X, y = load_diabetes(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:309], order[309:375]                                    # test rows not used
scaler = StandardScaler().fit(X[train])
A, B = scaler.transform(X[train]), scaler.transform(X[val])
rmse = lambda pred: np.sqrt(np.mean((pred - y[val]) ** 2))
print(f"baseline (training mean) {rmse(y[train].mean()):.2f}   linear regression {rmse(LinearRegression().fit(A, y[train]).predict(B)):.2f}")
default = SVR().fit(A, y[train])
print(f"SVR, defaults (C = 1): {rmse(default.predict(B)):.2f}   support vectors {len(default.support_)} of {len(train)}")
best = min(((rmse(SVR(C=C, gamma=g).fit(A, y[train]).predict(B)), C, g) for C in [1, 10, 100, 1000] for g in [0.001, 0.003, 0.01, 0.03]))
print(f"SVR, best of 16 settings: {best[0]:.2f}   at C = {best[1]}, gamma = {best[2]}")
```
```output
baseline (training mean) 75.30   linear regression 48.53
SVR, defaults (C = 1): 67.52   support vectors 309 of 309
SVR, best of 16 settings: 47.82   at C = 10, gamma = 0.03
```

With a target in the hundreds, the default `C = 1` is **far too small**: the SVR is almost flat. After tuning, SVR matches linear regression and does
not clearly beat it, because this problem is close to linear. A difference below 1 on 66 rows is noise.

**Quick check 9:** Why is a row inside the tube not a support vector?

**Interview answer:**
> "SVR fits a tube of width epsilon around the prediction and ignores errors inside it, so only the rows on or outside the tube are support vectors. Compared with linear regression it uses an epsilon-insensitive loss instead of squared error, can use kernels for curves, and is less sensitive to small errors."

---

## 10. Scaling and the improve ladder

SVMs work with **distances** (like KNN, Day 23), so unscaled columns hurt. One change at a time, on the same 85 validation rows:
the positive class is malignant (29 of 85). For V5, we try 20 pairs of `C` and `γ` and keep the fewest validation errors; if equal, the **smaller `C`**,
then the **smaller `γ`**. We scale with the training rows only.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)                                              # 1 = malignant
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
raw, scaled = (X[train], X[val]), (scaler.transform(X[train]), scaler.transform(X[val]))
def report(name, model, pair):
    pred = model.fit(pair[0], y[train]).predict(pair[1])
    found = f"{np.sum((pred == 1) & (y[val] == 1))}/{y[val].sum()}"
    print(f"{name:<38}{np.sum(pred != y[val]):>7}{found:>14}{np.sum((pred == 1) & (y[val] == 0)):>14}{model.n_support_.sum():>17}")
print(f"{'rung':<38}{'errors':>7}{'cancer found':>14}{'false alarms':>14}{'support vectors':>17}")
print(f"{'V0 always benign':<38}{y[val].sum():>7}{'0/' + str(y[val].sum()):>14}{0:>14}{'-':>17}")
report("V1 linear, raw columns", SVC(kernel="linear"), raw)
report("V2 RBF, raw columns", SVC(), raw)
report("V3 linear, scaled", SVC(kernel="linear"), scaled)
report("V4 RBF, scaled, defaults", SVC(), scaled)
errors = {(C, g): np.sum(SVC(C=C, gamma=g).fit(scaled[0], y[train]).predict(scaled[1]) != y[val]) for C in [0.1, 1, 10, 100] for g in [0.001, 0.003, 0.01, 0.03, 0.1]}
C, gamma = min(errors, key=lambda k: (errors[k], k[0], k[1]))
report(f"V5 RBF, scaled, C = {C}, gamma = {gamma}", SVC(C=C, gamma=gamma), scaled)
print("settings with the fewest errors:", [k for k in errors if errors[k] == errors[(C, gamma)]], "  default gamma =", round(1 / (30 * scaled[0].var()), 4))
```
```output
rung                                   errors  cancer found  false alarms  support vectors
V0 always benign                           29          0/29             0                -
V1 linear, raw columns                      4         25/29             0               41
V2 RBF, raw columns                        13         19/29             3              107
V3 linear, scaled                           2         27/29             0               34
V4 RBF, scaled, defaults                    2         28/29             1              105
V5 RBF, scaled, C = 10, gamma = 0.003       1         28/29             0               61
settings with the fewest errors: [(10, 0.003), (10, 0.01), (100, 0.001)]   default gamma = 0.0333
```

- **V1 → V2:** the RBF kernel on raw columns is **much worse** (13 errors). Two columns have huge numbers and make almost all of the distance (Day 23).
  This is the classic "RBF without scaling" mistake.
- **V2 → V4:** scaling brings the same kernel to 2 errors. **Scaling is the big gain.**
- **V3 against V4:** the linear and the RBF model both have 2 errors. This data is almost linearly separable.
- **V5:** 1 error. It looks better, but we chose it among 20 settings on 85 rows (3 settings tie), so 1 against 2 is **noise-sized** and
  probably a little optimistic. We keep V5 because it ties for the best score, and it uses fewer support vectors than V4. The test rows stay closed.

**Quick check 10:** Why does the RBF kernel fail on the raw columns?

**Interview answer:**
> "SVMs are distance based, so I scale the features, fitting the scaler on the training data only. On this data the RBF kernel on raw columns made 13 errors, and after scaling it made 2. Then I tune C and gamma on validation data, and I keep in mind that a gain of one row is noise."

---

## 11. Measure and error analysis

Our model: scaled columns, RBF, `C = 10`, `γ = 0.003`. We look at the confusion matrix, at the support vectors, and at each wrong row.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
model = SVC(C=10, gamma=0.003).fit(scaler.transform(X[train]), y[train])
score = model.decision_function(scaler.transform(X[val]))                  # distance-like number: > 0 means malignant
pred = (score > 0).astype(int)
tn, fp, fn, tp = confusion_matrix(y[val], pred).ravel()
print(f"TP {tp}  FN {fn}  FP {fp}  TN {tn}   accuracy {(tp + tn) / len(val):.3f}   recall {tp / (tp + fn):.3f}   precision {tp / (tp + fp):.3f}")
inside = (2 * y[train] - 1) * model.decision_function(scaler.transform(X[train])) < 1
print("support vectors:", model.n_support_.sum(), "of", len(train), "  (benign", model.n_support_[0], ", malignant", model.n_support_[1], ")",
      "  training rows inside the street or wrong:", inside.sum())
print("validation rows with |score| < 1 (inside the street):", np.sum(np.abs(score) < 1), "of", len(val))
for i in np.flatnonzero(pred != y[val]):
    print(f"wrong: row {val[i]}, truth {y[val][i]}, score {score[i]:.2f}")
    print(f"  to catch it we would flag every row with score >= {score[i]:.2f}: benign rows flagged {np.sum((score >= score[i]) & (y[val] == 0))} of {np.sum(y[val] == 0)}")
for name, other in [("linear, scaled", SVC(kernel="linear")), ("RBF, scaled, defaults", SVC())]:
    other.fit(scaler.transform(X[train]), y[train])
    print(f"{name:<24} wrong rows:", [int(val[i]) for i in np.flatnonzero(other.predict(scaler.transform(X[val])) != y[val])])
```
```output
TP 28  FN 1  FP 0  TN 56   accuracy 0.988   recall 0.966   precision 1.000
support vectors: 61 of 398   (benign 31 , malignant 30 )   training rows inside the street or wrong: 52
validation rows with |score| < 1 (inside the street): 10 of 85
wrong: row 297, truth 1, score -2.06
  to catch it we would flag every row with score >= -2.06: benign rows flagged 26 of 56
linear, scaled           wrong rows: [297, 190]
RBF, scaled, defaults    wrong rows: [297, 81]
```

- Only **61 of 398** training rows are support vectors. The 85 validation rows have no say in the line, and 10 of them fall inside the street.
- The one error is row **297**, a **missed cancer** with a score of −2.06: far on the benign side, so it is not a close call. The same row is
  missed by the linear model, by the RBF model with defaults, and by the KNN model of Day 23. Its measurements look benign. Row 81 and row 190 are
  the other errors of the simpler models.
- A missed cancer is the costly mistake. To catch row 297 with a lower threshold (Day 22), we would flag 26 of the 56 benign
  validation rows. **Do not tune on this row**: it may be a case that these 30 columns cannot show.

**Quick check 11:** Why can the score of an SVM not be read as a probability?

**Interview answer:**
> "I look at the support vectors, the score of each wrong row and whether other models miss the same row. If many different models miss the same row, the features probably do not separate it, so I would look for better features, not more tuning. The SVM score is a distance to the boundary, and it needs calibration to become a probability."

---

## 12. Why SVM training is slow, and the libraries

SVC needs the kernel value of **every row with every other row**: a table of `n × n` values. For 398 rows that is 158,404 numbers. For 10,000 rows it is
100 million numbers (0.8 GB as 8-byte numbers). For 1,000,000 rows it is 10¹² numbers (8,000 GB), too big to keep. scikit-learn keeps only a cache of fixed
size (`cache_size`, 200 MB by default) and calculates the other values again when it needs them. So the **time** grows fast: the usual advice is "at least like `n²`",
and our own test (dataset practice, lesson 4) shows 3 to 4 times longer each time the rows double. So SVC is for **small and medium** tables. For a linear model on very big data, use `LinearSVC` or `SGDClassifier(loss="hinge")`. Prediction needs one kernel value per
support vector. [Dataset practice, lesson 4](dataset_practice.md) measures the time.

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `SVC` | kernel SVM for classes | up to some tens of thousands of rows | scale first; `probability=True` is slow and adds a cross-validation |
| `SVR` | kernel SVM for numbers | small and medium tables | the default `C = 1` is tiny for a target in the hundreds |
| `LinearSVC` | linear SVM, fast on many rows | large, sparse data such as text | no kernels; stops after `max_iter` with a warning |
| `StandardScaler`, `make_pipeline` | scale inside the model | always for SVMs | fit on **training** rows only; the pipeline does it for you |
| `decision_function` | the signed distance-like score | ranking, threshold choice | not a probability |

**Quick check 12:** A table has 1,000,000 rows. Why is `SVC` with an RBF kernel a bad first choice?

**Interview answer:**
> "A kernel SVM needs an n by n table of kernel values. It cannot keep it all for big data, so it recomputes values, and the training time grows at least like n squared. It is great for small and medium data, but for millions of rows I would use a linear SVM, a tree model or a neural network."

---

## 13. Common mistakes, summary and "Done when"

**Common mistakes:** RBF without scaling; a huge `C` with a big `γ` (overfit); fitting the scaler on all rows; reading the SVM score as a probability;
choosing `C` and `γ` on the test rows; `SVC` on millions of rows.

| Idea | One line |
|---|---|
| Margin | the width of the street: `2 ÷ ‖w‖`; widest street = smallest `‖w‖` |
| Support vectors | the rows on or inside the street (or on the wrong side); only they shape the line |
| Hinge loss | `max(0, 1 − y × score)`; 0 outside the street |
| Soft margin | `½‖w‖² + C × Σ hinge`; big `C` = narrow street, few mistakes |
| Kernel trick | a dot product in a bigger space, without the new columns; RBF = `exp(−γ‖x − z‖²)` |
| `γ` | the width of the bell; big = wiggly and overfit, small = smooth |
| SVR | a tube of half-width `ε`; loss `max(0, \|y − ŷ\| − ε)`; rows inside the tube are not support vectors |
| Scaling | needed; RBF on raw columns made 13 errors, scaled 2 |
| Cost | `n × n` kernel table: small and medium data only |

**Done when:** you can draw the line, the two margin edges and the support vectors for a small data set on paper, and say what `C` and `γ` do.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
Day 26 compares logistic regression, KNN, Naive Bayes and SVM on the same data.
