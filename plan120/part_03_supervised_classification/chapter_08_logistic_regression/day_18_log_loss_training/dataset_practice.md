# Day 18 — Practice by topic with a real dataset

[← Chapter page](../README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The blocks fit and explore with the **training rows** (398) and check with the
**validation rows** (85). The 86 test rows are not used today.

| Dataset | One row is... | From |
|---|---|---|
| Breast Cancer Wisconsin (Diagnostic) | one lump, described by 30 numbers from an image of cells | built into scikit-learn (`load_breast_cancer`) |

In every block, `y = 1` means **malignant** (the positive class), because in scikit-learn the original target is the
other way round. Lessons 4, 5, 6 and 8 import `train_logistic` from `logistic_tools.py` (lesson section 7).

---

## Lesson 1 — The MLE of a share, from different rows
**Predict:** the training rows have 152 malignant lumps of 398. Will the 85 validation rows give the same MLE of the
malignant probability?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer

y = (load_breast_cancer(as_frame=True).target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
grid = np.linspace(0.001, 0.999, 999)
for name, rows in [("training", order[:398]), ("validation", order[398:483])]:
    malignant, n = y[rows].sum(), len(rows)
    log_likelihood = malignant * np.log(grid) + (n - malignant) * np.log(1 - grid)
    print(f"{name:<11} {malignant} of {n}   grid MLE {grid[np.argmax(log_likelihood)]:.3f}   formula {malignant / n:.4f}")
```

<details><summary>Check after you try</summary>

No. The training rows give **0.382** (formula 0.3819). The validation rows give **0.341** (29 of 85). Both are the
share, as the formula says, but 85 rows are few, so the share moves by about 4 points. The MLE depends on the
rows that you give it.
</details>

---

## Lesson 2 — Entropy of the label is the baseline loss
**Predict:** the entropy of the training label (malignant 0.3819, benign 0.6181) in nats: is it above or below
`ln 2 = 0.6931`? How does it relate to the log loss of "always say 0.3819"?

```python
import numpy as np
from scipy.stats import entropy
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import log_loss

y = (load_breast_cancer(as_frame=True).target == 0).astype(int).to_numpy()
train = np.random.default_rng(42).permutation(len(y))[:398]
share = y[train].mean()
print(f"entropy of the label {entropy([share, 1 - share]):.4f}    ln 2 = {np.log(2):.4f}")
print(f"log loss of always saying {share:.4f}: {log_loss(y[train], np.full(398, share)):.4f}")
```

<details><summary>Check after you try</summary>

The entropy is **0.6650**, below ln 2 (0.6931), because the classes are not 50 / 50. It is **equal** to the log loss of
the constant guess: a model that knows only the share has exactly the surprise of the label itself. This is the
number a real model must beat.
</details>

---

## Lesson 3 — Same labels, different log loss
**Predict:** take the validation probabilities of the model of lesson section 7. Make them **sharper** (more sure),
**flatter** (less sure) or **hard** (0.99 or 0.01). Does the accuracy change? Does the log loss?

```python
import numpy as np
from scipy.special import expit, logit
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

data = load_breast_cancer(as_frame=True)
X, y = data.data.to_numpy(), (data.target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
p = LogisticRegression(C=1.0, tol=1e-12, max_iter=100_000).fit(Z[train], y[train]).predict_proba(Z[val])[:, 1]
versions = {"as the model gives": p,
            "sharper (log-odds x 3)": expit(3 * logit(p)),
            "flatter (log-odds x 0.5)": expit(0.5 * logit(p)),
            "hard 0.99 or 0.01": np.where(p >= 0.5, 0.99, 0.01),
            "hard 0.999 or 0.001": np.where(p >= 0.5, 0.999, 0.001)}
for name, q in versions.items():
    print(f"{name:<26} validation log loss {log_loss(y[val], q):.4f}   right {((q >= 0.5) == y[val]).sum()} of 85")
```

<details><summary>Check after you try</summary>

The accuracy is **83 of 85** for every version, because no probability crosses 0.5. The log loss changes a lot:
**0.1110** as the model gives it, 0.1302 flatter, 0.2287 sharper, 0.1182 hard at 0.99 and 0.1635 hard at 0.999. The
model's own probabilities are the best of the five. A label alone, or a probability that is too sure, hides
or hurts. This is why we predict probabilities (Day 16).
</details>

---

## Lesson 4 — The trained weights sit at the bottom
**Predict:** train the model of lesson section 7 (`C = 1`). Move the weight with the largest size a little up or down.
Does the penalised loss rise in both directions? How long is the gradient at the trained point?

```python
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from logistic_tools import mean_log_loss, train_logistic

data = load_breast_cancer(as_frame=True)
X, y = data.data.to_numpy(), (data.target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
train = order[:398]
Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
lam = 1 / 398
w, b, _ = train_logistic(Z[train], y[train], alpha=2.0, steps=20_000, lam=lam, tol=1e-7)

def penalised_loss(w_try):                               # what training minimises
    return mean_log_loss(y[train], expit(Z[train] @ w_try + b)) + 0.5 * lam * (w_try @ w_try)

k = np.argmax(np.abs(w))
print("weight with the largest size:", data.feature_names[k], round(w[k], 3))
for shift in [-0.5, -0.1, 0.0, 0.1, 0.5]:
    moved = w.copy()
    moved[k] += shift
    print(f"  shift {shift:+.1f}: penalised loss {penalised_loss(moved):.5f}")
p = expit(Z[train] @ w + b)
slope = np.hypot(np.linalg.norm(Z[train].T @ (p - y[train]) / 398 + lam * w), np.mean(p - y[train]))
print("length of the gradient at the trained point is below 1e-6:", slope < 1e-6)
```

<details><summary>Check after you try</summary>

Yes. The loss is **0.06845** at the trained weight and higher on both sides (0.06857 for ±0.1, about 0.0714 for
±0.5). The gradient there is almost zero. This is the "log-likelihood peaks at the MLE" check on a real model. (Here
"the MLE" includes the penalty, so strictly it is the penalised maximum likelihood.)
</details>

---

## Lesson 5 — Find Day 17's weights yourself
**Predict:** on Day 17 scikit-learn found `radius 1.1054, texture 0.1809, intercept −19.7153` for the two features.
Train your own gradient descent on the **scaled** two features, and move the weights back to the original units.
Do you get the same numbers? What happens on the raw numbers, with the same number of steps?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from logistic_tools import train_logistic

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
train = np.random.default_rng(42).permutation(len(y))[:398]
mean, std = X[train].mean(axis=0), X[train].std(axis=0)

w, b, history = train_logistic(((X - mean) / std)[train], y[train], alpha=1.0, steps=5000)
w_original = w / std                                     # undo the scaling: w_scaled * (x - mean) / std
b_original = b - np.sum(w * mean / std)
print("scaled numbers, 5000 steps:", w_original.round(4), round(b_original, 4), "  final loss", round(history[-1], 4))
library = LogisticRegression(C=1e6, tol=1e-10, max_iter=10_000).fit(X[train], y[train])
print("scikit-learn, Day 17:      ", library.coef_[0].round(4), round(library.intercept_[0], 4))
w_raw, b_raw, history_raw = train_logistic(X[train], y[train], alpha=0.001, steps=20_000)
print("raw numbers, 20000 steps:  ", w_raw.round(4), round(b_raw, 4), "  final loss", round(history_raw[-1], 4))
```

<details><summary>Check after you try</summary>

The scaled run gives **1.1054, 0.1809 and −19.7153**: the same as scikit-learn, to 4 decimals, after 5,000 steps. Your
own training found the Day 17 weights. The raw run, even with 20,000 steps, ends at 0.2339 and −0.1216 with a
much higher loss (0.5556 against 0.2539). With two features the data is not perfectly separable, so here the
unpenalised answer exists (lesson section 8 explains the 30-feature case).
</details>

---

## Lesson 6 — The learning rate changes the speed, not the answer
**Predict:** with the penalty `C = 1`, how many steps does gradient descent need for `α = 0.1, 0.5, 2, 8, 16`?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from logistic_tools import train_logistic

data = load_breast_cancer(as_frame=True)
X, y = data.data.to_numpy(), (data.target == 0).astype(int).to_numpy()
train = np.random.default_rng(42).permutation(len(y))[:398]
Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
settled = []
for alpha in [0.1, 0.5, 2, 8, 16]:
    w, b, history = train_logistic(Z[train], y[train], alpha, 50_000, lam=1 / 398, tol=1e-7)
    if len(history) < 50_000:
        settled.append(w)
    note = f"settled after about {round(len(history), -2):,} steps" if len(history) < 50_000 else "did not settle in 50,000 steps"
    print(f"alpha {alpha:>4}: {note}")
print("the runs that settled have the same weights (largest gap below 0.001):",
      max(np.abs(w - settled[0]).max() for w in settled) < 1e-3)
```

<details><summary>Check after you try</summary>

About **34,900**, **7,000**, **1,700** and **400** steps for α = 0.1, 0.5, 2 and 8. The steps fall in about the same
proportion as α grows (α five times bigger: five times fewer steps). At **α = 16** the loss jumps around and never
settles in 50,000 steps. The last line confirms that the settled answer is the same for the working values of α, because
the penalised loss has only one minimum.
</details>

---

## Lesson 7 — Scale before you penalise
**Predict:** fit `LogisticRegression(C=1)` on the **raw** numbers and on the **scaled** numbers. Which gives the lower
validation log loss? Why might the penalty act unfairly on raw numbers?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

data = load_breast_cancer(as_frame=True)
X, y = data.data.to_numpy(), (data.target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
for name, F in [("raw numbers", X), ("scaled numbers", Z)]:
    model = LogisticRegression(C=1.0, tol=1e-10, max_iter=100_000).fit(F[train], y[train])
    print(f"{name:<15} validation log loss {log_loss(y[val], model.predict_proba(F[val])[:, 1]):.4f}   "
          f"right {(model.predict(F[val]) == y[val]).sum()} of 85   size of the weights {np.linalg.norm(model.coef_):.2f}")
```

<details><summary>Check after you try</summary>

The scaled numbers win: **0.1110** and 83 right, against **0.1333** and 81 right on the raw numbers. The penalty
`½λΣw²` counts every weight in the same way. A feature measured in thousands (such as area) needs only a tiny weight, so
the penalty hardly touches it, while a feature measured in hundredths needs a huge weight and is punished hard.
Scaling makes the penalty fair (Day 14).
</details>

---

## Lesson 8 — Early stopping
**Predict:** train **without** a penalty (`α = 0.1`). As the steps grow, the training loss falls. What does the
validation loss do, and at which step is it the lowest?

```python
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from logistic_tools import mean_log_loss

data = load_breast_cancer(as_frame=True)
X, y = data.data.to_numpy(), (data.target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
w, b, seen = np.zeros(30), 0.0, {}
for step in range(1, 10_001):
    p = expit(Z[train] @ w + b)
    w, b = w - 0.1 * Z[train].T @ (p - y[train]) / 398, b - 0.1 * np.mean(p - y[train])
    seen[step] = (mean_log_loss(y[train], expit(Z[train] @ w + b)), mean_log_loss(y[val], expit(Z[val] @ w + b)))
best = min(seen, key=lambda step: seen[step][1])
print("step   training loss   validation loss")
for step in [50, 200, 500, 1000, 2000, 5000, 10_000]:
    print(f"{step:>5}{seen[step][0]:>14.4f}{seen[step][1]:>16.4f}")
print(f"lowest validation loss {seen[best][1]:.4f} at step {best}")
```

<details><summary>Check after you try</summary>

The training loss keeps falling (0.1293 at step 50, 0.0356 at step 10,000). The validation loss falls first and then
**rises**: its lowest value, **0.1058**, is at **step 651**, and by step 10,000 it is 0.1744. The model starts to fit
the training rows too closely. Stopping near the lowest validation loss is **early stopping**. Only validation rows
may choose the step. The L2 penalty reaches a similar result without a stopping rule (lesson section 8).
</details>

---

## Final task — by hand, on one page
Three rows: the labels are `y = 1, 0, 1`, and the model says `p = 0.8, 0.3, 0.6`.

1. What probability does the model give to the **true** label of each row? What is the **likelihood** of the three
   labels together?
2. What are the log-likelihood and the **log loss**? Which row costs the most?
3. The second row changes to `p = 0.99` (a very sure mistake). What is the new log loss?
4. Write 3 sentences: why does maximising the likelihood mean minimising the log loss?

Write your work in [results_log.md](results_log.md) **before** you open the answers.
