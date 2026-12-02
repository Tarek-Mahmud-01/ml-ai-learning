# Day 19 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. All splits use seed 42. We do not use test rows.

| Dataset | One row is... | From |
|---|---|---|
| `digits` | one hand-written digit, 8×8 pixels | built into scikit-learn |
| `wine` | one wine, 13 measurements | built into scikit-learn |
| `breast_cancer` | one breast mass, 30 measurements | built into scikit-learn |

---

## Lesson 1 — Only the gaps matter
**Predict:** which of these four score lists give the **same** probabilities: `[1, 2, 3]`, `[101, 102, 103]`, `[10, 20, 30]`, `[-3, -2, -1]`?

```python
from scipy.special import softmax

for scores in [[1, 2, 3], [101, 102, 103], [10, 20, 30], [-3, -2, -1]]:
    print(f"{str(scores):<16}", softmax(scores).round(4))
```

<details><summary>Check after you try</summary>

`[1, 2, 3]`, `[101, 102, 103]` and `[-3, -2, -1]` give the same result, because each differs from the others by adding one number. `[10, 20, 30]` has gaps of 10, so almost all the probability goes to the last class.
</details>

---

## Lesson 2 — Safe and unsafe softmax
**Predict:** with scores `[800, 0, -800]`, what does the naive formula return?

```python
import numpy as np

z = np.array([800.0, 0.0, -800.0])
with np.errstate(over="ignore", invalid="ignore"):
    print("naive:", np.exp(z) / np.exp(z).sum())
shifted = np.exp(z - z.max())
print("safe: ", shifted / shifted.sum())
```

<details><summary>Check after you try</summary>

The naive version prints `[nan  0.  0.]`: the first term is `inf ÷ inf`. The safe version prints `[1. 0. 0.]`. The two small probabilities are too small for the computer, so they become exactly 0. That is why we compute **log**-softmax from the scores when we need a logarithm.
</details>

---

## Lesson 3 — Two classes: softmax is the sigmoid (breast cancer)
**Predict:** if binary logistic regression gives the score `z`, which softmax input gives the same two probabilities?

```python
import numpy as np
from scipy.special import softmax
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, y = data.data, data.target
order = np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * len(y)), int(0.70 * len(y)) + int(0.15 * len(y))
train, val = order[:a], order[a:b]
print("class 0 =", data.target_names[0], "| class 1 =", data.target_names[1])

scaler = StandardScaler().fit(X[train])
model = LogisticRegression(max_iter=10000).fit(scaler.transform(X[train]), y[train])
z = model.decision_function(scaler.transform(X[val]))
two_scores = np.column_stack([np.zeros_like(z), z])          # score 0 for class 0, z for class 1
print("same as predict_proba:",
      np.allclose(softmax(two_scores, axis=1), model.predict_proba(scaler.transform(X[val]))))
```

<details><summary>Check after you try</summary>

It prints `True`. Class 0 is **malignant** and class 1 is **benign** in this table, so here the "positive" class of the model (class 1) is **benign**. The scores are `[0, z]`: softmax gives `σ(z)` for class 1.
</details>

---

## Lesson 4 — Softmax regression on the digits, from scratch
**Predict:** will 3,000 steps of gradient descent with momentum give the **same predicted digits** as scikit-learn?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X, y = load_digits(return_X_y=True)
X = X / 16                                   # a fixed rule: 16 is the largest possible pixel
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:1257], order[1257:1526]

def softmax(Z):
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

n, C, alpha, beta = len(train), 1.0, 1.0, 0.9
W, b = np.zeros((64, 10)), np.zeros(10)
vW, vb = 0, 0
Y = np.eye(10)[y[train]]
for step in range(3000):
    P = softmax(X[train] @ W + b)
    vW = beta * vW + X[train].T @ (P - Y) / n + W / (C * n)
    vb = beta * vb + (P - Y).mean(axis=0)
    W, b = W - alpha * vW, b - alpha * vb

library = LogisticRegression(C=C, max_iter=10000, tol=1e-10).fit(X[train], y[train])
mine = softmax(X[val] @ W + b)
print("weights and intercepts:", W.size + b.size)
print("largest probability difference:", f"{np.abs(mine - library.predict_proba(X[val])).max():.3f}")
print("same predicted digit:", int((mine.argmax(1) == library.predict(X[val])).sum()), "of", len(val))
print("validation accuracy:", round(np.mean(mine.argmax(1) == y[val]), 4))
```

<details><summary>Check after you try</summary>

There are **650** weights and intercepts. The largest probability difference rounds to **0.000**, and all **269** predicted digits are the same. The validation accuracy is 0.9665. Now set `beta = 0.0` and run again. Without momentum, 3,000 steps stop farther from the library: the largest difference is about 0.086, and one predicted digit is different (268 of 269).
</details>

---

## Lesson 5 — The most expensive mistake (digits)
**Predict:** in the validation set, what probability does the model give to the **true** digit in its worst row?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:1257], order[1257:1526]
P = LogisticRegression(C=0.1, max_iter=10000).fit(X[train], y[train]).predict_proba(X[val])

losses = -np.log(P[np.arange(len(val)), y[val]])
worst = np.argmax(losses)
print("mean loss:", losses.mean().round(3))
print("worst row: true", y[val][worst], "| predicted", P[worst].argmax(),
      "| p(true)", P[worst, y[val][worst]].round(3), "| loss", losses[worst].round(2))
print("share of the total loss from the 5 worst rows:", (np.sort(losses)[-5:].sum() / losses.sum()).round(2))
```

<details><summary>Check after you try</summary>

The mean loss is **0.085**. In the worst row the true digit is 3, the model says 2, and it gives the true digit only **0.004** (loss 5.47). The 5 worst rows of 269 make **52%** of the whole loss. A few bad rows can dominate the log loss.
</details>

---

## Lesson 6 — When One-vs-Rest numbers do not add to 1
**Predict:** can all ten yes/no models say "no" for the same picture?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:1257], order[1257:1526]
ovr = OneVsRestClassifier(LogisticRegression(max_iter=10000)).fit(X[train], y[train])
raw = np.column_stack([m.predict_proba(X[val])[:, 1] for m in ovr.estimators_])

for label, i in [("smallest sum", raw.sum(1).argmin()), ("largest sum ", raw.sum(1).argmax())]:
    print(label, "| true", y[val][i], "| raw:", raw[i].round(3), "| sum", raw[i].sum().round(3))
    print("              after dividing, the top probability is", ovr.predict_proba(X[val][[i]]).max().round(3))
```

<details><summary>Check after you try</summary>

Yes. In the row with the smallest sum (0.001), **no** model says "yes". After dividing by the sum, one class still gets a top probability of **0.69**. So the divided numbers can look fairly sure although every model said no. In the row with the largest sum (1.98), **two** models say "yes" (for 2 and for 3; the truth is 2), and after dividing, the top probability is only about 0.50.
</details>

---

## Lesson 7 — The penalty and the confidence (digits)
**Predict:** with a **stronger** penalty (smaller C), are the top probabilities higher or lower?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:1257], order[1257:1526]
for C in [0.0001, 0.001, 0.01, 0.1, 1, 10]:
    m = LogisticRegression(C=C, max_iter=10000).fit(X[train], y[train])
    P = m.predict_proba(X[val])
    print(f"C={C:<7} mean top probability {P.max(1).mean():.3f} | accuracy {np.mean(P.argmax(1) == y[val]):.3f} "
          f"| log loss {log_loss(y[val], P):.3f} | sum of W squared {np.sum(m.coef_ ** 2):.2f}")
```

<details><summary>Check after you try</summary>

**Lower.** A strong penalty keeps the weights small, so the scores are close together and softmax is less sure. At `C=0.0001` the mean top probability is only 0.510, although the accuracy is still 0.918. With a weak penalty the model becomes more and more sure. The best validation log loss in this list is at `C=0.1`.
</details>

---

## Lesson 8 — Do "similar on average" digits get confused?
**Predict:** which two digits have the most similar **average** pictures?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, cross_val_predict

X, y = load_digits(return_X_y=True)
train = np.random.default_rng(42).permutation(len(y))[:1257]
means = np.array([X[train][y[train] == d].mean(axis=0) for d in range(10)])
pred = cross_val_predict(LogisticRegression(C=0.1, max_iter=10000), X[train], y[train],
                         cv=KFold(5, shuffle=True, random_state=42))
cm = confusion_matrix(y[train], pred)

pairs = sorted((np.linalg.norm(means[a] - means[b]), a, b) for a in range(10) for b in range(a + 1, 10))
for distance, a, b in pairs[:5]:
    print(f"{a} and {b}: distance between average pictures {distance:.1f} | confusions {cm[a, b] + cm[b, a]}")
```

<details><summary>Check after you try</summary>

**3 and 9** have the closest averages (21.2), but they have **0** confusions. 1 and 8 are second (21.4) and have **7**. So the distance between averages is a weak guide. The model learns weights that look mostly at the pixels that **differ**.
</details>

---

## Lesson 9 — Is V4 really a tie with V4r? (digits)
**Predict:** if two models have CV log losses 0.1036 and 0.1049, is one better in **every** fold?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
train = np.random.default_rng(42).permutation(len(y))[:1257]
cv = KFold(5, shuffle=True, random_state=42)
models = {"raw C=0.1 ": LogisticRegression(C=0.1, max_iter=10000),
          "scaled C=3": make_pipeline(StandardScaler(), LogisticRegression(C=3, max_iter=10000))}
for name, model in models.items():
    r = cross_validate(model, X[train], y[train], cv=cv, scoring=["neg_log_loss", "accuracy"])
    print(name, "log loss per fold:", (-r["test_neg_log_loss"]).round(3))
    print(name, "accuracy per fold:", r["test_accuracy"].round(3))
```

<details><summary>Check after you try</summary>

No. On **log loss** the raw model is better in folds 1, 3 and 5, and the scaled model in folds 2 and 4. The folds differ much more than the two means: that is a tie. On **accuracy** the scaled model is equal or a little higher in every fold. Say this honestly: the two measures do not fully agree, so we decide by the measure we chose before (log loss) and then by simplicity.
</details>

---

## Lesson 10 — PyTorch wants raw scores
**Predict:** what happens if you apply softmax **before** `CrossEntropyLoss`?

```python
import numpy as np
import torch

scores = torch.tensor([[2.0, 1.0, 0.0]])
true_class = torch.tensor([0])
loss = torch.nn.CrossEntropyLoss()
print("raw scores (correct):      ", round(loss(scores, true_class).item(), 3))
print("softmax first (a mistake): ", round(loss(torch.softmax(scores, dim=1), true_class).item(), 3))
p = np.exp([2.0, 1.0, 0.0]) / np.exp([2.0, 1.0, 0.0]).sum()
print("by hand, -ln p(A):         ", round(-np.log(p[0]), 3))
```

<details><summary>Check after you try</summary>

With raw scores the loss is **0.408**, as in lesson section 5. If you apply softmax first, PyTorch applies softmax **again** and gives **0.797**. There is no error message. In PyTorch, pass the **raw scores**.
</details>

---

## Lesson 11 — "No penalty" depends on when the solver stops (digits)
**Predict:** if you train the same model for longer (a smaller `tol`), do the weights stay the same?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

X, y = load_digits(return_X_y=True)
train = np.random.default_rng(42).permutation(len(y))[:1257]

for C in [np.inf, 0.1]:
    for tol in [1e-4, 1e-8]:                  # when to stop: a smaller tol means "train longer"
        m = LogisticRegression(C=C, tol=tol, max_iter=100000).fit(X[train], y[train])
        print(f"C={C:<4} tol={tol:.0e}: training errors {(m.predict(X[train]) != y[train]).sum():>2} | "
              f"sum of squared weights {np.sum(m.coef_ ** 2):.0f}")
```

<details><summary>Check after you try</summary>

**No.** With `C=inf` (no penalty), the sum of squared weights is about **359** after the default stopping rule and about **1,692** after training much longer (your numbers may differ a little on another computer). The model has 0 errors on the training pictures in both cases: the pictures can be separated perfectly, so bigger weights always lower the loss a little. With `C=0.1` the sum stays at about **6**. A penalty gives one stable answer.
</details>

---

## Lesson 12 — Why standardizing hurts a rare pixel (digits)
**Predict:** which pixel has the **smallest** spread in the training pictures, and what happens to its value when it is standardized?

```python
import numpy as np
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
train = np.random.default_rng(42).permutation(len(y))[:1257]
std = X[train].std(axis=0)
rare = np.flatnonzero(std > 0)[np.argmin(std[std > 0])]
value = X[train, rare].max()
print(f"pixel row {rare // 8}, column {rare % 8}: not empty in {(X[train, rare] > 0).sum()} of {len(train)} training pictures")
print(f"its value there is {value:.0f} of 16; after standardizing it is {(value - X[train, rare].mean()) / std[rare]:.1f}")
```

<details><summary>Check after you try</summary>

The pixel in row 7, column 0 (bottom left) is not empty in only **1** of 1,257 training pictures. Its value there is 1 of 16, and after standardizing it is **35.4**. A picture with a faint mark in that corner would get a huge input. Some pixels are never used in training (spread 0); we skipped them.
</details>

---

## Final task — explain the confusion matrix
A teammate who has never seen a confusion matrix asks: **"Is your digit reader good, and where does it fail?"**

Write 5 sentences:
1. The accuracy, next to the baseline.
2. How to read one cell of the matrix.
3. The most confused pair, with its direction and count.
4. What the wrong pictures look like, and the limit of a linear model.
5. One thing you would try next, and how you would test it **without** the test rows.

Put your answer in [results_log.md](results_log.md).
