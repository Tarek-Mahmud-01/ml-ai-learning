# Day 7 — Vectors, matrices and the normal equation

[← Day page](README.md)

On Day 4 your line used **one feature**. Today your model uses **many**. To write that in a short way, you need vectors and matrices.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

---

## 1. The idea: many features, one table

**Story.** You guess the price of a flat. Size matters. The number of rooms and the age matter too.

**Definition:** **Multiple linear regression** predicts a number from **many features**. Each feature has its own weight.

```text
ŷ = b + w₁x₁ + w₂x₂ + ... + wₚxₚ
```

`ŷ` is the prediction. `x₁ ... xₚ` are the features of **one row**. `w₁ ... wₚ` are the **weights**. `b` is the **intercept**.
`p` is the number of features and `n` is the number of rows.

Our data is the **diabetes** data from Day 1. One row is one patient. The target measures **how much the disease progressed one year later**.
We use the original units (`scaled=False`) and the Day 1 split: **309 training, 66 validation, 67 test rows**. The test rows stay closed until Day 15.

```python
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
print(data.shape)
print(data.head(3).to_string(index=False))
```
```output
(442, 11)
 age  sex  bmi    bp    s1    s2   s3  s4     s5   s6  target
59.0  2.0 32.1 101.0 157.0  93.2 38.0 4.0 4.8598 87.0   151.0
48.0  1.0 21.6  87.0 183.0 103.2 70.0 3.0 3.8918 69.0    75.0
72.0  2.0 30.5  93.0 156.0  93.6 41.0 4.0 4.6728 85.0   141.0
```

The features are `age` (years), `sex` (codes 1 and 2), `bmi` (body mass index), `bp` (average blood pressure) and six blood measures:
`s1` total cholesterol, `s2` LDL, `s3` HDL, `s4` total cholesterol ÷ HDL, `s5` "possibly log of serum triglycerides level", `s6` blood sugar.

**Quick check:** with 10 features, how many numbers does the model learn?

**Interview answer:**
> "Multiple linear regression predicts a number as a weighted sum of several features plus an intercept."

---

## 2. Vectors and matrices

**Definition:** a **vector** is an **ordered list of numbers**. One patient is a vector of 10 numbers. The 10 weights are another vector.

**Definition:** the **dot product** of two vectors of the **same length** means: multiply pair by pair, then add.

```text
a · b = Σ aᵢbᵢ                 (aᵢ is item i of a; Σ means "add them all")
[2, 3] · [4, 1] = 2×4 + 3×1 = 11
```

**A prediction is a dot product plus `b`.** Practice numbers: `w = [3, 2]`, one row `x = [5, 1]`, `b = 4`:
`ŷ = (3×5 + 2×1) + 4 = 21`.

**Definition:** the **norm** (the "L2 norm") of a vector is its **length**.

```text
‖a‖ = √(Σ aᵢ²)                 ‖[3, 4]‖ = √(9 + 16) = 5
```

If `e` is the list of all errors, `‖e‖²` is the **sum of squared errors**. A small cost means a **short** error vector.

**Definition:** a **matrix** is a **table of numbers**. Its **shape** is `rows × columns` (rows first). `Aᵢⱼ` is the number in row i, column j.
Our training features are one matrix **X** of shape **309 × 10**. For SQL users: a table with only number columns.

**Definition:** the **transpose** `Aᵀ` turns **rows into columns**.

```text
A = | 1 2 3 |   (2×3)        Aᵀ = | 1 4 |   (3×2)
    | 4 5 6 |                     | 2 5 |
                                  | 3 6 |
```

```python
import numpy as np

def dot(a, b):
    return sum(a_i * b_i for a_i, b_i in zip(a, b))

A = [[1, 2, 3], [4, 5, 6]]
print("dot: ", dot([2, 3], [4, 1]), np.dot([2, 3], [4, 1]))
print("norm:", dot([3, 4], [3, 4]) ** 0.5, np.linalg.norm([3, 4]))
print("transpose:", [list(column) for column in zip(*A)])
print("NumPy .T: ", np.array(A).T.tolist())
```
```output
dot:  11 11
norm: 5.0 5.0
transpose: [[1, 4], [2, 5], [3, 6]]
NumPy .T:  [[1, 4], [2, 5], [3, 6]]
```

**Quick check:** what is `[1, 2, 3] · [4, 0, 2]`? What is the shape of Xᵀ if X is 309 × 10?

**Interview answer:**
> "The dot product multiplies matching items and adds them. A linear prediction is the weights dotted with the features, plus the intercept."

---

## 3. The matrix product

**Definition:** in `C = AB`, the number `Cᵢⱼ` is the **dot product of row i of A and column j of B**.

```text
Cᵢⱼ = Σₖ Aᵢₖ Bₖⱼ        (k walks along row i of A and down column j of B)

shape rule:   (n × m) · (m × p) = (n × p)       the two m's must be equal
```

### By hand: (2 × 3) · (3 × 2)
```text
A = | 1 2 3 |       B = |  7  8 |
    | 4 5 6 |           |  9 10 |
                        | 11 12 |
```

| Cell | Row of A · column of B | Result |
|---|---|---|
| C₁₁ | 1×7 + 2×9 + 3×11 | **58** |
| C₁₂ | 1×8 + 2×10 + 3×12 | **64** |
| C₂₁ | 4×7 + 5×9 + 6×11 | **139** |
| C₂₂ | 4×8 + 5×10 + 6×12 | **154** |

`BA` would have shape **3 × 3**. So in general **AB is not the same as BA**.
In Python, `@` is the matrix product. `*` is **different**: it multiplies cell by cell.

### Three loops, then `@`: same answer, very different speed
Times change from run to run, so the block prints only a yes or no.

```python
import time
import numpy as np

def matmul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    C = [[0] * p for _ in range(n)]
    for i in range(n):              # each row of A
        for j in range(p):          # each column of B
            for k in range(m):      # walk along both
                C[i][j] += A[i][k] * B[k][j]
    return C

print("by hand example:", matmul([[1, 2, 3], [4, 5, 6]], [[7, 8], [9, 10], [11, 12]]))

rng = np.random.default_rng(0)
A, B = rng.random((200, 200)), rng.random((200, 200))
start = time.perf_counter()
slow = matmul(A.tolist(), B.tolist())
middle = time.perf_counter()
fast = A @ B
end = time.perf_counter()
print("same answer at 200 x 200:", np.allclose(slow, fast))
print("@ at least 50 times faster:", (middle - start) > 50 * (end - middle))
```
```output
by hand example: [[58, 64], [139, 154]]
same answer at 200 x 200: True
@ at least 50 times faster: True
```

In test runs on the computer used to write this lesson, `@` was more than **1,000 times** faster at this size. Your number will differ.
`@` runs compiled, optimised code. The loops run one slow Python step at a time.

### Read shape errors
```python
import numpy as np

try:
    np.ones((309, 10)) @ np.ones(11)
except ValueError as error:
    print("error ...", str(error).split("(size")[1])

print("(3,1) - (3,) gives shape:", (np.ones((3, 1)) - np.ones(3)).shape)
```
```output
error ...  11 is different from 10)
(3,1) - (3,) gives shape: (3, 3)
```

- Line 1: **size 11 is different from 10**. X has 10 columns, but w has 11 numbers. Read the **end** of the message.
- Line 2 is **worse**: there is **no error**. NumPy "broadcasts" (stretches) the arrays and makes a **3 × 3** table. **Print the shapes** when a number looks strange.

**Quick check:** can you multiply (309 × 11) by (11 × 1)? What shape comes out?

**Interview answer:**
> "Each cell of a matrix product is a row of the first matrix dotted with a column of the second. The inner sizes must match, and the order matters."

---

## 4. The model and its gradient in matrix form

Put the intercept **inside** the weights: add a **column of 1s** to X. Then `b × 1 = b` in every row.

**Tiny practice data** (made for hand work): `x = 1, 2, 3` and `y = 2, 3, 5`. We try the guess `b = 1`, `w₁ = 1`.

```text
X = | 1 1 |    w = | 1 |    ŷ = Xw = | 2 |    y = | 2 |    errors ŷ − y = |  0 |
    | 1 2 |        | 1 |             | 3 |        | 3 |                   |  0 |
    | 1 3 |                          | 4 |        | 5 |                   | −1 |
```

The cost from Day 5 now fits on one line:

```text
J(w) = (1 / 2n) × ‖Xw − y‖²          here: (0 + 0 + 1) / (2×3) = 0.1667
```

The same code works for 1 feature or 1,000 features.

### The gradient
On Day 5 you found the slope of the cost for **one weight at a time**:

```text
∂J/∂wⱼ = (1/n) × Σᵢ (ŷᵢ − yᵢ) × Xᵢⱼ
```

That sum is **column j of X** dotted with the **error vector**. Column j of X is **row j of Xᵀ**. So all the slopes together are:

```text
∇J = (1/n) × Xᵀ (Xw − y)            shapes: (p+1 × n) · (n × 1) = (p+1 × 1)
```

`∇J` (say "grad J") is the **gradient**: the list of all the partial derivatives.

**By hand**, at `w = [1, 1]`:

```text
Xᵀ = | 1 1 1 |      row 1 · errors = −1
     | 1 2 3 |      row 2 · errors = −3          ∇J = [−1, −3] / 3 = [−0.333, −1.000]
```

Both slopes are negative. So **raising** both weights **a little** lowers the cost. (A very big step can make the cost go up again.)

**Quick check:** every error is 0. What is the gradient?

**Interview answer:**
> "I add a column of ones, so all predictions are X times w. The gradient of the squared-error cost is X transpose times the errors, divided by n."

---

## 5. Solving Ax = b: the inverse and Gaussian elimination

Soon we must solve this: **find the vector x** that makes `Ax = b` true.

**Definition:** the **identity matrix** `I` has 1s on the diagonal and 0s elsewhere. `AI = A`, like multiplying by 1.

**Definition:** the **inverse** `A⁻¹` is the matrix with `A⁻¹A = I`. Only **square** matrices can have one, and not all of them do.

```text
for a 2 × 2 matrix:   A = | a b |      A⁻¹ = 1/(ad − bc) × |  d −b |
                          | c d |                          | −c  a |
```

`ad − bc` is the **determinant**. If it is **0**, there is **no inverse**: the matrix is **singular**.

**By hand:** for `A = [[3, 6], [6, 14]]`: determinant `= 3×14 − 6×6 = 6`, so `A⁻¹ = 1/6 × [[14, −6], [−6, 3]]`.

### Gaussian elimination
**Definition:** **Gaussian elimination** solves `Ax = b` **without** the inverse.
**Step 1:** subtract multiples of a row from lower rows, to make **zeros under the diagonal**.
**Step 2 (back substitution):** solve the **last** row first, then move up. These row changes do not change the answer.

**By hand** (practice numbers):

```text
R1:  2x +  y +  z =  7
R2:  4x + 3y + 2z = 16
R3:  2x + 2y + 4z = 18

R2 ← R2 − 2×R1:             y      =  2
R3 ← R3 − 1×R1:             y + 3z = 11
R3 ← R3 − 1×(new R2):           3z =  9

back:   z = 3     y = 2     2x + 2 + 3 = 7  →  x = 1
```

### Partial pivoting
The **pivot** is the number you divide by. If it is 0, you cannot divide. If it is **very tiny**, the computer loses accuracy.
**Partial pivoting:** at each step, **swap rows** so the pivot is the **largest** value (by size) available in that column.

```python
import numpy as np

def gaussian_solve(A, b, pivot=True):
    A, b = np.array(A, dtype=float), np.array(b, dtype=float)
    n = len(b)
    for col in range(n):
        if pivot:                                   # bring the best row up
            best = col + np.argmax(np.abs(A[col:, col]))
            A[[col, best]], b[[col, best]] = A[[best, col]], b[[best, col]]
        for row in range(col + 1, n):               # make zeros below
            factor = A[row, col] / A[col, col]
            A[row] -= factor * A[col]
            b[row] -= factor * b[col]
    x = np.zeros(n)
    for row in range(n - 1, -1, -1):                # back substitution
        x[row] = (b[row] - A[row, row + 1:] @ x[row + 1:]) / A[row, row]
    return x

A, b = [[2, 1, 1], [4, 3, 2], [2, 2, 4]], [7, 16, 18]
print("ours: ", gaussian_solve(A, b))
print("NumPy:", np.linalg.solve(A, b))

tiny = [[1e-20, 1], [1, 1]]                         # the true answer is about [1, 1]
print("tiny pivot, no swap:  ", gaussian_solve(tiny, [1, 2], pivot=False))
print("tiny pivot, with swap:", gaussian_solve(tiny, [1, 2]))
```
```output
ours:  [1. 2. 3.]
NumPy: [1. 2. 3.]
tiny pivot, no swap:   [0. 1.]
tiny pivot, with swap: [1. 1.]
```

Without the swap, the first number is **completely wrong**, with no error message.
This short version does not check for a singular matrix. In `practice.py` you add that check.

**Quick check:** find the determinant of `[[1, 2], [2, 4]]`. What does it tell you?

**Interview answer:**
> "To solve Ax = b I use elimination with pivoting, which is what standard solvers do. I do not compute the inverse first: it is extra work and can be less accurate."

---

## 6. The normal equation

On Day 5 the cost was a **bowl**. At the **bottom**, every slope is 0. So set the gradient to zero:

```text
(1/n) Xᵀ(Xw − y) = 0
XᵀXw = Xᵀy                 ← the normal equation (it has the form "Aw = b")
w = (XᵀX)⁻¹ Xᵀy            ← the same thing, written with the inverse
```

**Definition:** the **normal equation** gives the best least-squares weights **directly**: no learning rate, no repeated steps.

### By hand, with the tiny data
```text
XᵀX = | 1 1 1 | · | 1 1 |  =  | 3   6 |        Xᵀy = | 2+3+5  |  =  | 10 |
      | 1 2 3 |   | 1 2 |     | 6  14 |              | 2+6+15 |     | 23 |
                  | 1 3 |

with the inverse:   w = 1/6 × | 14×10 − 6×23 |  = 1/6 × | 2 |  =  | 0.333 |  ← b
                              | −6×10 + 3×23 |          | 9 |     | 1.500 |  ← w₁

with elimination:   3b +  6w₁ = 10
                    6b + 14w₁ = 23      R2 − 2×R1:  2w₁ = 3  →  w₁ = 1.5,  b = 0.333
```

The Day 4 formula `w = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)²` gives the same line.

**A nice check.** The equation says `Xᵀe = 0`, where `e = y − Xw` are the **residuals**.
Row 1 of `Xᵀ` is all 1s. So **the residuals add up to 0** (Day 4).

```python
import numpy as np

X = np.array([[1, 1], [1, 2], [1, 3]])
y = np.array([2, 3, 5])
w = np.linalg.solve(X.T @ X, X.T @ y)
print("w:", w.round(4))
print("residuals:", (y - X @ w).round(4))
print("X.T @ residuals is zero:", np.allclose(X.T @ (y - X @ w), 0))
```
```output
w: [0.3333 1.5   ]
residuals: [ 0.1667 -0.3333  0.1667]
X.T @ residuals is zero: True
```

### What does it cost?
Building `XᵀX` takes work that grows like **n × p²**. Solving the p × p system grows like **p³**.
`O(p³)` (say "order p cubed") means: **double p, and the solving work grows about 2³ = 8 times**.
For 10 times more features: about 10³ = **1,000 times** more solving work.

| A good choice when | A poor choice when |
|---|---|
| p is small or medium, and the data fits in memory | p is very large |
| you want a direct answer with no settings | columns are collinear, or almost collinear (section 9) |
| the cost is least squares | the model has no such formula (for example logistic regression) |

**Quick check:** p grows from 100 to 200. About how many times larger is the solving work?

**Interview answer:**
> "The normal equation sets the gradient to zero and solves XᵀXw = Xᵀy. It needs no learning rate, but solving costs about p cubed, and it fails when columns are exactly collinear."

---

## 7. Gradient descent in matrix form, and the three-way check

Day 6 taught gradient descent. In matrix form the method is one repeated line (`α` is the learning rate):

```text
w ← w − α × (1/n) Xᵀ(Xw − y)
```

Our columns have very different sizes (`s5` is about 5, `s1` about 190). This makes gradient descent very slow.
So we first **standardise** each feature with the **training** mean `μ` and standard deviation `σ` (the z-score of Day 2): `z = (x − μ) / σ`.
Day 11 teaches scaling fully. Now gradient descent learns weights `v` for `z`. Put `z` into `ŷ = v₀ + Σ vⱼzⱼ` and group the terms to get the old units back:

```text
wⱼ = vⱼ / σⱼ          b = v₀ − Σ wⱼμⱼ
```

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
X, y = train.drop(columns="target").to_numpy(), train["target"].to_numpy()
X1 = np.column_stack([np.ones(len(X)), X])          # column of 1s first

normal = np.linalg.solve(X1.T @ X1, X1.T @ y)       # 1) normal equation

mu, sigma = X.mean(axis=0), X.std(axis=0)           # 2) gradient descent
Z1 = np.column_stack([np.ones(len(X)), (X - mu) / sigma])
v = np.zeros(11)
for step in range(10_000):
    v -= 0.4 * Z1.T @ (Z1 @ v - y) / len(y)
w = v[1:] / sigma
descent = np.concatenate([[v[0] - np.sum(w * mu)], w])

model = LinearRegression().fit(X, y)                # 3) scikit-learn
library = np.concatenate([[model.intercept_], model.coef_])

print("normal equation  = sklearn within 1e-6:", np.abs(normal - library).max() < 1e-6)
print("gradient descent = sklearn within 1e-6:", np.abs(descent - library).max() < 1e-6)
print(f"{'':<10}{'normal eq':>11}{'descent':>11}{'sklearn':>11}")
for name, a, b, c in zip(["intercept", *data.columns[:-1]], normal, descent, library):
    print(f"{name:<10}{a:>11.4f}{b:>11.4f}{c:>11.4f}")
```
```output
normal equation  = sklearn within 1e-6: True
gradient descent = sklearn within 1e-6: True
            normal eq    descent    sklearn
intercept   -349.4099  -349.4099  -349.4099
age           -0.0250    -0.0250    -0.0250
sex          -20.2172   -20.2172   -20.2172
bmi            5.4532     5.4532     5.4532
bp             1.1630     1.1630     1.1630
s1            -1.0358    -1.0358    -1.0358
s2             0.6528     0.6528     0.6528
s3             0.4962     0.4962     0.4962
s4             9.4434     9.4434     9.4434
s5            66.5387    66.5387    66.5387
s6             0.3084     0.3084     0.3084
```

The three columns **agree**.

### The same loop without scaling
We now run the loop on the **raw** columns, with a step size that is safe for them.
The picture compares both runs. It shows **how far each cost is from the best possible cost**.

![Gradient descent with and without scaling](plots/gd_scaling.png)

With z-scores, the gap becomes almost zero within some thousands of steps. With raw columns, after **100,000** steps the cost is still about **1622**, while the best cost is about **1504**.
The raw intercept has moved only to about **−1**, although the best value is **−349**.

### Then why use gradient descent?
With **huge** data, `XᵀX` itself can be too big. It has p × p numbers of 8 bytes:

```text
p =   1,000:   1,000² × 8 bytes = 8,000,000 bytes  = 0.008 GB
p = 100,000: 100,000² × 8 bytes = 80,000,000,000 bytes = 80 GB
```

Gradient descent builds no `XᵀX`. With **mini-batches** (Day 6) it reads only a few rows at each step.

**Quick check:** after gradient descent on z-scores, `v` for `bmi` is 24 and the training std of `bmi` is 4. What is the weight in raw units?

**Interview answer:**
> "For huge data I use gradient descent, often with mini-batches, because it does not build or solve a p by p system. It needs a good learning rate, and scaled features help a lot."

---

## 8. Reading the coefficients

**Definition:** the coefficient `wⱼ` is **how much the prediction changes when feature j goes up by 1, while the other features stay the same**.

| Feature | Weight | How to say it |
|---|---|---|
| `bmi` | 5.4532 | "With the other 9 values the same, one more BMI point goes with a prediction about 5.45 higher." |
| `sex` | −20.2172 | "With the other values the same, code 2 goes with a prediction about 20.2 lower than code 1." |

Three warnings:

1. **Units matter.** `s5` has the largest weight (66.5), but one whole unit of `s5` is a big step: in the training rows its values only run from about 3.5 to 6.1. A big weight does **not** mean an important feature.
2. **It is not a cause.** It does not show what happens if you change a patient's BMI.
3. **"Others fixed" changes the question.** Look at `s1`:

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
features = list(data.columns[:-1])
alone = LinearRegression().fit(train[["s1"]], train["target"])
full = LinearRegression().fit(train[features], train["target"])
print("s1 weight, s1 alone:      ", round(alone.coef_[0], 3))
print("s1 weight, with all 10:   ", round(full.coef_[features.index("s1")], 3))
print("r between s1 and s2:      ", round(train["s1"].corr(train["s2"]), 3))
```
```output
s1 weight, s1 alone:       0.423
s1 weight, with all 10:    -1.036
r between s1 and s2:       0.892
```

The sign **turned around**. Alone, the question is "Do patients with higher `s1` have higher targets?"
In the full model it is "Among patients with the **same** `s2`, `s5` and so on, does higher `s1` go with a higher target?"
`s1` and `s2` move together strongly, so patients with different `s1` but the same `s2` give less information. That weight is hard to trust.

**Quick check:** a flat-price model has weight −500 for `age_in_years`. Say what it means.

**Interview answer:**
> "A coefficient is the change in the prediction for one more unit of that feature, with the other features fixed. It depends on units and on the other features, and it does not prove a cause."

---

## 9. Collinear columns: when XᵀX is singular

**Definition:** columns are **collinear** when one can be built from the others: **exactly**, or **almost** (near collinearity). This is also called **multicollinearity**.

With the same BMI column twice, these weight pairs give **the same predictions**:

| weight of `bmi` | weight of the copy | total effect of one BMI point |
|---|---|---|
| 5 | 0 | 5 |
| 2.5 | 2.5 | 5 |
| 105 | −100 | 5 |

There is **no single best answer**, so `XᵀX` has **no inverse**. The **rank** (the number of columns that bring something new) is smaller than the number of columns.

Now on real data: we add (a) a copy of `bmi`, or (b) a "health score" = `0.3×bmi + 0.1×bp`.

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
y = train["target"].to_numpy()
X1 = np.column_stack([np.ones(309), train.drop(columns="target")])

extra = {"copy of bmi": train["bmi"], "health score": 0.3 * train["bmi"] + 0.1 * train["bp"]}
methods = {
    "inv": lambda A: np.linalg.inv(A.T @ A) @ (A.T @ y),
    "solve": lambda A: np.linalg.solve(A.T @ A, A.T @ y),
    "lstsq": lambda A: np.linalg.lstsq(A, y, rcond=None)[0],
}
print(f"mean baseline: train RMSE {y.std():.2f}")
for label, column in extra.items():
    A = np.column_stack([X1, column])
    print(f"{label}: {A.shape[1]} columns, rank {np.linalg.matrix_rank(A)}")
    for name, method in methods.items():
        try:
            w = method(A)
            print(f"  {name:<6}train RMSE {np.sqrt(np.mean((A @ w - y) ** 2)):.2f}")
        except np.linalg.LinAlgError as error:
            print(f"  {name:<6}error: {error}")
```
```output
mean baseline: train RMSE 76.52
copy of bmi: 12 columns, rank 11
  inv   error: Singular matrix
  solve error: Singular matrix
  lstsq train RMSE 54.85
health score: 12 columns, rank 11
  inv   train RMSE 111.90
  solve train RMSE 54.85
  lstsq train RMSE 54.85
```

Look at the health score. `inv` gave **no error**, but its model is **worse than guessing the mean**.
**Why?** A computer keeps only about 16 digits. A number that should be exactly 0 can become a tiny non-zero number, and dividing by it gives nonsense.
(The exact bad numbers can differ on another computer or even with another column layout.)
`solve` happened to fit well. Do not count on that: its weights are only one of endlessly many sets.

**`lstsq`** makes `‖Xw − y‖` as small as possible **without** building `XᵀX`. When many answers are equally good, it picks the one with the **smallest norm `‖w‖`**.
`np.linalg.pinv(X) @ y` (the "pseudo-inverse") does the same job. Predictions are good, but neither can say which of two identical columns "matters".

### Near collinearity: unstable weights
`s1` and `s2` are not exact copies, so there **is** one best answer. But is it **stable**?
We refit 200 times, each time on a random re-sample of the training rows with repeats (a **bootstrap** sample).

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
features = list(data.columns[:-1])
rng = np.random.default_rng(0)
weights = []
for _ in range(200):
    sample = train.iloc[rng.integers(0, 309, 309)]
    weights.append(LinearRegression().fit(sample[features], sample["target"]).coef_)
weights = np.array(weights)

print("middle 90% of each weight over 200 re-samples")
for name in ["bmi", "bp", "s1", "s2"]:
    column = weights[:, features.index(name)]
    low, high = np.percentile(column, [5, 95])
    print(f"  {name:<4}{low:7.2f} to {high:5.2f}   share above 0: {np.mean(column > 0):.2f}")
s1, s2 = weights[:, features.index("s1")], weights[:, features.index("s2")]
print("r between the s1 weight and the s2 weight:", round(np.corrcoef(s1, s2)[0, 1], 3))
```
```output
middle 90% of each weight over 200 re-samples
  bmi    3.72 to  6.67   share above 0: 1.00
  bp     0.64 to  1.66   share above 0: 1.00
  s1    -2.08 to  0.17   share above 0: 0.10
  s2    -0.42 to  1.68   share above 0: 0.83
r between the s1 weight and the s2 weight: -0.959
```

`bmi` and `bp` stay **positive** every time. The `s1` and `s2` weights can be **positive or negative**.
When one goes down, the other goes up, and the two changes partly cancel.

![The s1 and s2 weights over 200 re-samples](plots/s1_s2_weights.png)

**What you can do:** drop or combine columns and check validation; use **regularisation** (Day 14); measure the problem with **VIF** (Day 8).

**Quick check:** a table has `x2 = 3 × x1`. Does `XᵀX` have an inverse?

**Interview answer:**
> "With exact collinearity, XᵀX is singular and the weights are not unique. With near collinearity the weights are unstable and hard to explain, even when predictions are fine."

---

## 10. Measure: is the model better?

We compare three models. The **best single feature** (Day 4) is chosen by **training** correlation (Day 3): `bmi`.
Then we ask a second question: how much does a validation score depend on **which rows** are in validation?
For that, we re-split only the 375 training and validation rows. **The test rows stay closed.**

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]
features = list(data.columns[:-1])

def rmse(actual, predicted):
    return np.sqrt(np.mean((actual - predicted) ** 2))

guess = train["target"].mean()
print(f"{'model':<17}{'train RMSE':>11}{'val RMSE':>10}{'val MAE':>9}")
print(f"{'mean baseline':<17}{rmse(train['target'], guess):>11.2f}"
      f"{rmse(val['target'], guess):>10.2f}{np.mean(np.abs(val['target'] - guess)):>9.2f}")
for label, columns in [("bmi only", ["bmi"]), ("all 10 features", features)]:
    model = LinearRegression().fit(train[columns], train["target"])
    pred = model.predict(val[columns])
    print(f"{label:<17}{rmse(train['target'], model.predict(train[columns])):>11.2f}"
          f"{rmse(val['target'], pred):>10.2f}{np.mean(np.abs(val['target'] - pred)):>9.2f}")

rng, scores = np.random.default_rng(1), []
for _ in range(200):
    mix = data.iloc[rng.permutation(order[:375])]
    model = LinearRegression().fit(mix[features][:309], mix["target"][:309])
    scores.append(rmse(mix["target"][309:], model.predict(mix[features][309:])))
low, mid, high = np.percentile(scores, [5, 50, 95])
print(f"all-10 val RMSE over 200 re-splits: 5% {low:.1f}, middle {mid:.1f}, 95% {high:.1f}")
```
```output
model             train RMSE  val RMSE  val MAE
mean baseline          76.52     75.30    65.07
bmi only               63.63     59.28    48.43
all 10 features        54.85     48.53    39.24
all-10 val RMSE over 200 re-splits: 5% 49.5, middle 55.2, 95% 62.5
```

Validation RMSE goes from **75.30** (baseline) to **59.28** (one feature) to **48.53** (all 10).

**A surprise:** for the full model, validation RMSE (48.53) is **lower** than training RMSE (54.85). It is not a mistake.
With only 66 rows, the score **moves a lot** with the split. Our split is among the **easy** ones: 48.53 is below the 5% value of the re-splits.
So 48.53 is not a promise about new patients, and a gap of one or two points between two models may be **luck**.

**Quick check:** why did the re-split experiment not use the 67 test rows?

**Interview answer:**
> "I compare with a mean baseline and a one-feature model. A small validation set gives a noisy score, so I do not trust small differences."

---

## 11. Error analysis

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]
features = list(data.columns[:-1])
model = LinearRegression().fit(train[features], train["target"])

report = val[["age", "bmi", "bp", "s5", "target"]].copy()
report["predicted"] = model.predict(val[features]).round(1)
report["error"] = (report["target"] - report["predicted"]).round(1)
print(report.sort_values("error", key=abs, ascending=False).head(5).to_string())
for column in ["target", "predicted"]:
    groups = pd.qcut(report[column], 3, labels=["low", "middle", "high"])
    means = report.groupby(groups, observed=True)["error"].mean().round(1)
    print(f"mean error, grouped by {column + ':':<11}", means.to_dict())
```
```output
      age   bmi      bp      s5  target  predicted  error
382  62.0  32.0   88.00  5.7838   132.0      244.9 -112.9
274  53.0  24.1  105.00  4.8122    66.0      176.1 -110.1
123  50.0  29.6   94.33  4.8122    84.0      183.5  -99.5
209  59.0  24.7  114.00  4.5109    77.0      175.8  -98.8
199  60.0  22.2  104.67  5.6276    90.0      179.2  -89.2
mean error, grouped by target:     {'low': -37.0, 'middle': -10.1, 'high': 33.0}
mean error, grouped by predicted:  {'low': 2.8, 'middle': 2.3, 'high': -19.3}
```

(`error = actual − predicted`. A **negative** error means the model predicted **too high**.)

- The five biggest errors are all patients whose real value is **much lower** than predicted. Row 382 has a high BMI and a high `s5`, so the model predicts 244.9. The real value is 132.
- Grouped by the **real** value: low patients are predicted too high, and high patients too low.
- Grouped by the **prediction**: the pattern is **different**.

**Be careful.** The first grouping shows this shape for almost **any** imperfect model: rows with very high real values often have reasons that the features do not know.
To ask "can I trust a high **prediction**?", group by the **prediction**, because that is all you know in real use.
With about 22 rows per group, the −19.3 in the high group is weak evidence.

**Quick check:** the prediction is 180 and the real value is 77. Is the error positive or negative?

**Interview answer:**
> "I read the largest errors and the mean error by group. Grouping by the true value makes imperfect models look biased, so I also group by the prediction."

---

## 12. Improve: two ladders

### Ladder 1: more features
We add one feature at a time. The order comes from the **training** |r| of Day 3.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]
ranking = train.corr()["target"].drop("target").abs().sort_values(ascending=False)

used = []
for version, name in enumerate(ranking.index, start=1):
    used.append(name)
    model = LinearRegression().fit(train[used], train["target"])
    scores = [np.sqrt(np.mean((part["target"] - model.predict(part[used])) ** 2))
              for part in (train, val)]
    print(f"V{version:<3} add {name:<4} train {scores[0]:6.2f}   validation {scores[1]:6.2f}")
```
```output
V1   add bmi  train  63.63   validation  59.28
V2   add s5   train  57.81   validation  52.99
V3   add bp   train  56.62   validation  51.80
V4   add s4   train  56.48   validation  51.73
V5   add s6   train  56.44   validation  51.84
V6   add s3   train  55.94   validation  49.99
V7   add s1   train  55.60   validation  50.26
V8   add s2   train  55.55   validation  49.99
V9   add age  train  55.54   validation  49.96
V10  add sex  train  54.85   validation  48.53
```

| What happened | What it teaches |
|---|---|
| **Training** RMSE went down at every step | in least squares, an extra column cannot make the training fit worse. So it proves nothing |
| V2 (add `s5`) gave a big gain: 59.28 → 52.99 | the second feature brings much **new** information |
| V5 (`s6`) and V7 (`s1`) made validation **slightly worse** | "more features" is not always better |
| V10 (add `sex`) helped, although `sex` has the **weakest** r | r looks at one feature alone; a feature can help **together** with others |

Many steps are very small. **One split cannot show if such a small step is real:** on another split it can go the other way. Read small steps as "no clear change". Overfitting is the topic of Day 13.

### Ladder 2: how to solve

| Version | Code | Good | Weak |
|---|---|---|---|
| V1 | `inv(X.T @ X) @ X.T @ y` | looks like the formula | extra work; can silently return nonsense |
| V2 | `solve(X.T @ X, X.T @ y)` | no inverse needed | still builds `XᵀX`, which makes rounding trouble worse |
| V3 | `lstsq(X, y)` | no `XᵀX`; handles collinear columns | usually slower than V2 on large, well-behaved tables |

On our 10 normal columns, **V1, V2 and V3 give the same weights** to more than 6 decimals. The difference appears in hard cases (section 9). **Use `lstsq` or a library model by default.**

**Quick check:** training RMSE fell after you added a column of random numbers. Does that show the column is useful?

**Interview answer:**
> "I judge new features on validation data. Training error cannot do it, because in least squares it does not go up when I add a column."

---

## 13. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `a @ b` | dot and matrix product | all matrix maths | `*` is cell by cell; check shapes |
| `np.linalg.norm` | length of a vector | error size, distances | on a vector, the default is the L2 norm |
| `A.T` | transpose | formulas such as `XᵀX` | on a 1-D array, `.T` does nothing |
| `np.linalg.solve(A, b)` | solves a **square** system | `A` is well behaved | it may not notice a nearly singular `A` |
| `np.linalg.inv` | the inverse | you really need the inverse | do not use it only to solve a system |
| `np.linalg.lstsq(X, y, rcond=None)` | least squares | regression from scratch | returns 4 things; the weights are first |
| `np.linalg.pinv` | pseudo-inverse | singular or non-square cases | very small values are treated as 0 |
| `np.linalg.matrix_rank` | number of independent columns | checking exact collinearity | uses a tolerance |
| `LinearRegression` (scikit-learn) | least-squares model | real projects | adds the intercept itself: **no** column of 1s needed |

---

## 14. Summary

| Idea | One line |
|---|---|
| Dot product, norm | multiply pairs and add; the length of a vector |
| Matrix product | row · column; inner sizes must match |
| Inverse | undoes a square matrix; a singular matrix has none |
| Gaussian elimination | make zeros, then go back up; swap for a good pivot |
| Model, gradient | `ŷ = Xw`; `∇J = (1/n)Xᵀ(Xw − y)` |
| Normal equation | `XᵀXw = Xᵀy`; solving costs about p³ |
| Gradient descent | repeated steps; no `XᵀX`; scaling helps a lot |
| Coefficient | change in `ŷ` per +1 in that feature, others fixed |
| Collinearity | exact: weights not unique; near: weights unstable |
| Real data | validation RMSE: baseline 75.30, `bmi` 59.28, all 10 features 48.53 |

**Done when:** the normal equation, gradient descent and scikit-learn agree within 1e-6, **and** you can multiply a 2 × 3 matrix by a 3 × 2 matrix on paper.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
Day 8 asks: **can we trust these weights?**
