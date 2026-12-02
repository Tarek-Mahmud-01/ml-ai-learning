# Day 25 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. All choices use **training and validation** rows only.

| Data | One row is... | From |
|---|---|---|
| breast cancer | one tumour sample (positive class = malignant) | built into scikit-learn (`load_breast_cancer`) |
| digits | one 8 × 8 picture of a handwritten digit, 10 classes | built into scikit-learn (`load_digits`) |
| two moons, a noisy line | made for practice (a simulation) | NumPy and scikit-learn |

---

## Lesson 1 — `C` changes the width of the street
We train a **linear** SVM on the scaled breast cancer rows. **Predict:** when `C` grows from 0.001 to 1000, what happens to the
margin width `2 ÷ ‖w‖`, to the number of support vectors, and to the training errors?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)                                       # 1 = malignant
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
A, B = scaler.transform(X[train]), scaler.transform(X[val])
print("C        margin 2/||w||  support vectors  train errors  validation errors")
for C in [0.001, 0.01, 0.1, 1, 10, 100, 1000]:
    model = SVC(kernel="linear", C=C).fit(A, y[train])
    print(f"{C:<9g}{2 / np.linalg.norm(model.coef_[0]):>10.3f}{model.n_support_.sum():>16}{np.sum(model.predict(A) != y[train]):>14}{np.sum(model.predict(B) != y[val]):>18}")
```

<details><summary>Check after you try</summary>

| C | Margin | Support vectors | Train errors | Validation errors |
|---|---|---|---|---|
| 0.001 | 6.417 | 199 | 27 | 4 |
| 0.01 | 3.022 | 97 | 14 | 3 |
| 0.1 | 1.459 | 51 | 9 | 1 |
| 1 | 0.584 | 34 | 4 | 2 |
| 10 | 0.247 | 28 | 1 | 3 |
| 100 | 0.111 | 24 | 0 | 4 |
| 1000 | 0.111 | 24 | 0 | 4 |

A bigger `C` gives a **narrower street** (6.417 down to 0.111), **fewer support vectors** (199 down to 24) and fewer training errors
(27 down to 0). From `C = 100` nothing changes: a straight line can separate the training rows, so the model is the **hard-margin**
one. On the 85 validation rows the errors go from 4 to 1 to 4, but one row is 1.2 points: this is noise-sized. The reliable lesson is the
direction: small `C` gives a wide street that accepts mistakes (underfitting), large `C` fits the training rows (risk of overfitting).
</details>

---

## Lesson 2 — Ten classes, and scaling again (digits)
SVC handles more than two classes by training one SVM for **each pair** of classes (**one-vs-one**) and letting them vote. All 64 pixel
columns are already on one scale (0 to 16). **Predict:** does standardizing help? How many pair-SVMs are trained?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
scaler = StandardScaler().fit(X[train])
print("rows:", n, " train:", len(train), " validation:", len(val))
print("columns        kernel   validation errors   support vectors")
for name, A, B in [("raw pixels", X[train], X[val]), ("standardized", scaler.transform(X[train]), scaler.transform(X[val]))]:
    for kernel in ["linear", "poly", "rbf"]:
        model = SVC(kernel=kernel).fit(A, y[train])
        print(f"{name:<15}{kernel:<9}{np.sum(model.predict(B) != y[val]):>10}{model.n_support_.sum():>20}")
pairs = SVC(kernel="linear", decision_function_shape="ovo").fit(X[train], y[train]).decision_function(X[val[:1]])
print("pair-SVMs: scores for one row:", pairs.shape[1], "  = 10 x 9 / 2 =", 10 * 9 // 2)
```

<details><summary>Check after you try</summary>

| Columns | Linear | Polynomial | RBF |
|---|---|---|---|
| raw pixels | 6 errors | 2 | 2 |
| standardized | 6 | **10** | 2 |

Standardizing does **not** help: RBF stays at 2 errors, and the polynomial kernel gets much worse (10). The pixels already share one
scale (0 to 16). A likely reason is the one from Day 23: standardizing gives every pixel the same say, including the border pixels that are almost always 0
(we did not test this reason for SVC). The number of support vectors also grows (RBF 617 to 694, polynomial 410 to 744). So: scale when the units differ, and always check
on validation data. The number of pair-SVMs is `10 × 9 ÷ 2 = 45`; the 10 classes vote.
</details>

---

## Lesson 3 — Probabilities from an SVM
An SVM gives a **score**, not a probability. `SVC(probability=True)` fits a small sigmoid on the scores (Platt scaling), using an
internal 5-fold cross-validation. **Predict:** do `predict` and the 0.5 threshold on `predict_proba` always agree? Is the ranking of the rows the same
for the score and for the probability?

```python
import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
A, B = scaler.transform(X[train]), scaler.transform(X[val])
model = SVC(C=10, gamma=0.003, probability=True, random_state=0).fit(A, y[train])
score, p = model.decision_function(B), model.predict_proba(B)[:, 1]
print("rows where predict() and the 0.5 threshold on predict_proba disagree:", np.sum(model.predict(B) != (p > 0.5).astype(int)))
print("rank correlation of score and probability:", round(spearmanr(score, p)[0], 4))
print(f"validation log loss {log_loss(y[val], p):.3f}   probabilities: smallest {p.min():.4f}, largest {p.max():.4f}")
```

<details><summary>Check after you try</summary>

The two rules **agree on all 85 rows** here, and the rank correlation is **1.0**: the probability is a smooth increasing function (a sigmoid)
of the score, so it does not change the order. The validation log loss is 0.094. The smallest probability is 0.0000 and the largest 1.0000: the
SVM is often "sure". In general `predict` and the 0.5 threshold on `predict_proba` **can** disagree, because the sigmoid is fitted
separately (with cross-validation inside the training rows). `probability=True` also makes training slower. If you need good probabilities, check the
calibration (Day 22).
</details>

---

## Lesson 4 — Training time against the number of rows
**Predict:** if you double the rows, does `SVC` take about 2 times longer, or more? And `LinearSVC`? Times change from run to run
and between computers, so no output is shown: **look at your own numbers**.

```python
import time

import numpy as np
from sklearn.datasets import make_moons
from sklearn.svm import SVC, LinearSVC

for n in [1000, 2000, 4000, 8000, 16000]:
    X, y = make_moons(n_samples=n, noise=0.25, random_state=0)           # made for practice
    results = []
    for model in [SVC(), LinearSVC()]:
        best = float("inf")
        for _ in range(3):                                             # keep the fastest of 3 runs
            start = time.perf_counter()
            model.fit(X, y)
            best = min(best, time.perf_counter() - start)
        results.append(best)
    print(f"n = {n:>6}   SVC {results[0] * 1000:8.1f} ms   LinearSVC {results[1] * 1000:6.1f} ms")
```

<details><summary>Check after you try</summary>

On the computer used to write this day, `SVC` took about 4 ms for 1,000 rows, 13 ms for 2,000, 47 ms for 4,000, 177 ms for 8,000 and
748 ms for 16,000. Each time the rows doubled, the time became **3 to 4 times longer**, more than the 2 times of a model that grows with
`n`. `LinearSVC` grew slowly (0.6 ms to 3.9 ms), because it has no `n × n` table of kernel values. Your numbers will be different, but the pattern
should be the same.
</details>

---

## Lesson 5 — SVR and outliers
We make a straight line `y = 2x + 1` with noise (std 1), 100 rows, Day 1 split (70 for training). Then we add **40** to the `y` of the first
5 training rows (a wrong measurement). **Predict:** how much does the slope of linear regression change? And the slope of a linear-kernel SVR?

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR

rng = np.random.default_rng(0)                                        # made for practice
x = rng.uniform(0, 10, 100)
y = 2 * x + 1 + rng.normal(0, 1, 100)
order = np.random.default_rng(42).permutation(100)
train, val = order[:70], order[70:85]                                  # the other 15 rows are not used
bad = y.copy()
bad[train[:5]] += 40                                                   # 5 wrong measurements in the training rows
print("training rows                  slope LR  slope SVR  validation RMSE LR  validation RMSE SVR  (validation rows are clean)")
for name, target in [("clean", y), ("5 wrong rows (+40)", bad)]:
    lin = LinearRegression().fit(x[train, None], target[train])
    svr = SVR(kernel="linear", C=1, epsilon=0.5).fit(x[train, None], target[train])
    rmse = lambda m: np.sqrt(np.mean((m.predict(x[val, None]) - y[val]) ** 2))
    print(f"{name:<30}{lin.coef_[0]:>8.2f}{svr.coef_[0][0]:>11.2f}{rmse(lin):>20.3f}{rmse(svr):>21.3f}")
```

<details><summary>Check after you try</summary>

| Training rows | Slope LR | Slope SVR | Validation RMSE LR | Validation RMSE SVR |
|---|---|---|---|---|
| clean | 2.01 | 1.99 | 0.617 | 0.588 |
| 5 wrong rows (+40) | **1.33** | **1.99** | **3.377** | 0.587 |

Five wrong rows in 70 pull the linear regression line far away (the true slope is 2): squared error makes a wrong row of size 40 cost
`40² = 1600`, so the line bends toward it. The SVR loss grows only **linearly** outside the tube, so each wrong row can pull with a
force of at most `C`, and the SVR line stays where it was. This is the same reason why the hinge loss is less sensitive to a few wrong labels
than a squared loss. It is **not** magic: a large share of wrong rows can still move the SVR line.
</details>

---

## Final task — advise a colleague
A colleague wants to train an **RBF SVC** on a table with **2 million customers and 40 columns** to predict who will leave, and says:
"SVMs are the best classifiers, so it must be the best here too."

Write 4 sentences:
1. What will happen to the training time and the memory? (use the numbers of section 12 in the lesson)
2. Which models would you try first instead, and why?
3. What must be done to the 40 columns before any SVM, and what could go wrong if you forget?
4. If the business needs the probability that a customer leaves, what is the problem with an SVM, and what could you do?

Put your answer in [results_log.md](results_log.md).
