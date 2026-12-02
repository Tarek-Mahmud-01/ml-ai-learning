# Day 17 — Practice by topic with a real dataset

[← Chapter page](../README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. Every block uses the **training rows** (398) to fit and explore. Lessons 7, 8
and 9 also use the **validation rows** (85). The 86 test rows are not used today.

| Dataset | One row is... | From |
|---|---|---|
| Breast Cancer Wisconsin (Diagnostic) | one lump, described by 30 numbers from an image of cells | built into scikit-learn (`load_breast_cancer`) |

In every block, `y = 1` means **malignant** (the positive class). In scikit-learn the original target is the other
way round, so the blocks flip it with `(data.target == 0)`.

---

## Lesson 1 — Odds from counts
**Predict:** 152 of the 398 training lumps are malignant. Are the odds of malignant above or below 1?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer(as_frame=True)
y = (data.target == 0).astype(int).to_numpy()
train = np.random.default_rng(42).permutation(len(y))[:398]
malignant, total = y[train].sum(), len(train)
p = malignant / total
odds = p / (1 - p)
print(f"malignant {malignant} of {total}   p = {p:.4f}   odds = {odds:.4f}   log-odds = {np.log(odds):.4f}")
print("back to p:", round(odds / (1 + odds), 4), "  odds from counts:", round(malignant / (total - malignant), 4))
```

<details><summary>Check after you try</summary>

The odds are **0.6179**, below 1: there are fewer malignant lumps than benign ones (152 against 246). The
log-odds are negative (**−0.4815**), as always when the odds are below 1. The three ways agree: from p, back to p,
and `152 / 246` straight from the counts.
</details>

---

## Lesson 2 — A line on one feature leaves 0 to 1
**Predict:** fit a straight line to the 0/1 labels with **only** `mean radius`. Will some training rows get a
"probability" below 0 or above 1? At which radius does the line cross 0 and 1?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LinearRegression

data = load_breast_cancer(as_frame=True)
radius = data.data[["mean radius"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
train = np.random.default_rng(42).permutation(len(y))[:398]
line = LinearRegression().fit(radius[train], y[train])
out = line.predict(radius[train])
print(f"smallest {out.min():.3f}  largest {out.max():.3f}  below 0: {(out < 0).sum()}  above 1: {(out > 1).sum()}")
print(f"the line is 0 at radius {-line.intercept_ / line.coef_[0]:.2f} and 1 at radius {(1 - line.intercept_) / line.coef_[0]:.2f}")
print(f"training radius goes from {radius[train].min():.2f} to {radius[train].max():.2f}")
```

<details><summary>Check after you try</summary>

Yes. **44** training rows get a value below 0 (the smallest is −0.349) and **28** get a value above 1 (the largest
is 1.754). The line is 0 at radius 10.38 and 1 at radius 20.09, but the radius of the rows goes from 6.98 to 27.42,
so both ends fall outside. A probability can be neither below 0 nor above 1.
</details>

---

## Lesson 3 — Where is the sigmoid steepest?
**Predict:** the slope of σ(z) is `σ(z)(1 − σ(z))`. At which z is it the largest, and how small is it far away?

```python
import numpy as np
from scipy.special import expit

for z in [0, 1, 2, 4, 8]:
    step = 1e-5
    measured = (expit(z + step) - expit(z - step)) / (2 * step)       # slope, measured with a tiny step
    formula = expit(z) * (1 - expit(z))
    print(f"z = {z}:  slope measured {measured:.6f}   formula {formula:.6f}")
```

<details><summary>Check after you try</summary>

It is largest at z = 0: slope **0.25**. It falls to 0.105 at z = 2, 0.0177 at z = 4 and 0.000335 at z = 8. The
curve is symmetric, so −z gives the same slopes. Far from 0 a change in the score hardly moves the probability.
The measured slope and the formula `σ(1 − σ)` agree. Day 18 uses this formula in training.
</details>

---

## Lesson 4 — The odds ratio for more than one step
**Predict:** one more unit of `mean texture` multiplies the odds by `e^w`. What multiplies the odds for **5** more
units: `5 × e^w` or `(e^w)^5`?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
train = np.random.default_rng(42).permutation(len(y))[:398]
model = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[train], y[train])
w = model.coef_[0][1]                                    # the weight of mean texture
print(f"texture weight {w:.4f}   e^w = {np.exp(w):.4f}")
print(f"5 more units: e^(5w) = {np.exp(5 * w):.4f}   (e^w)^5 = {np.exp(w) ** 5:.4f}   5 * e^w = {5 * np.exp(w):.4f}")
low = model.predict_proba([[15.0, 18.0]])[0, 1]
high = model.predict_proba([[15.0, 23.0]])[0, 1]
print(f"radius 15, texture 18 -> 23:  p {low:.3f} -> {high:.3f}   odds ratio {(high / (1 - high)) / (low / (1 - low)):.4f}")
```

<details><summary>Check after you try</summary>

**(e^w)^5 = 2.4702**, the same as e^(5w). The guess `5 × e^w = 5.9913` is wrong: odds are **multiplied** once for
each step, they are not added. The last line checks it with the model (texture 18 to 23): the odds ratio is 2.4702.
Look at p: it goes from 0.530 to 0.736, a change of 0.206. That change depends on where you start. The odds ratio
does not.
</details>

---

## Lesson 5 — One standard deviation as the step
**Predict:** which feature has the bigger odds ratio for a step of **one standard deviation**: `mean radius` or
`mean texture`? (The weight of radius is about 6 times bigger than that of texture.)

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
train = np.random.default_rng(42).permutation(len(y))[:398]
model = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[train], y[train])
std = X[train].std(axis=0)
for name, w, s in zip(["mean radius", "mean texture"], model.coef_[0], std):
    print(f"{name:<13} weight {w:.4f}  std {s:.2f}   e^w per unit {np.exp(w):.3f}   e^(w * std) per std {np.exp(w * s):.2f}")
```

<details><summary>Check after you try</summary>

**Radius.** For one standard deviation the odds are multiplied by **47.56** for radius and by **2.22** for texture.
The log-odds step is 1.1054 × 3.49 = 3.86 for radius and 0.1809 × 4.40 = 0.80 for texture, so the radius step is
about 4.9 times bigger. The weights alone suggested 6.1 times. The two comparisons differ because a unit of radius
and a unit of texture are not the same size of step. This is a statement about this model and these two features. It
is not a statement about the lumps in general.
</details>

---

## Lesson 6 — What if the other class is "positive"?
**Predict:** fit the same model, but with benign as the positive class (`y = 1` for benign). What happens to the
weights and to the odds ratios?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
malignant = (data.target == 0).astype(int).to_numpy()
train = np.random.default_rng(42).permutation(len(malignant))[:398]
for name, labels in [("malignant is positive", malignant), ("benign is positive   ", 1 - malignant)]:
    model = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[train], labels[train])
    w = model.coef_[0]
    print(f"{name}  weights {w.round(4)}  intercept {model.intercept_[0]:.4f}  e^w {np.exp(w).round(3)}")
print("1 / 3.020 =", round(1 / 3.020, 3), "  1 / 1.198 =", round(1 / 1.198, 3))
```

<details><summary>Check after you try</summary>

The model is the same. Every weight changes its **sign** (−1.1054 and −0.1809) and the intercept too (+19.7153).
The odds ratios become the **reciprocals**: 0.331 = 1 / 3.020 and 0.835 = 1 / 1.198. The odds of benign are one
divided by the odds of malignant. So always say **which class is positive** when you report an odds ratio.
</details>

---

## Lesson 7 — Is logistic regression really better than the thresholded line?
In the lesson the gain was 3 rows on one split. Repeat it on **200 random splits** of the 483 rows that are not
test rows (398 to fit, 85 to check). **Predict:** will logistic win on most splits?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LinearRegression, LogisticRegression

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
pool = np.random.default_rng(42).permutation(len(y))[:483]       # training + validation rows only
wins = ties = losses = 0
line_right, logistic_right = [], []
for seed in range(200):
    mix = np.random.default_rng(seed).permutation(483)
    fit_rows, check_rows = pool[mix[:398]], pool[mix[398:]]
    line = LinearRegression().fit(X[fit_rows], y[fit_rows])
    model = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[fit_rows], y[fit_rows])
    a = ((line.predict(X[check_rows]) >= 0.5) == y[check_rows]).sum()
    b = (model.predict(X[check_rows]) == y[check_rows]).sum()
    line_right.append(a)
    logistic_right.append(b)
    wins, ties, losses = wins + (b > a), ties + (b == a), losses + (b < a)
print("logistic better / equal / worse:", wins, ties, losses)
print(f"mean right answers of 85:  line {np.mean(line_right):.2f}   logistic {np.mean(logistic_right):.2f}")
```

<details><summary>Check after you try</summary>

Logistic is **better on 118** splits, equal on 43 and worse on 39. The mean number of right answers of 85 is 74.31
for the line and 75.36 for logistic: about **1 row** more. So logistic wins more often than it loses, but the gain in
accuracy is small. That is why the lesson says that the main gain is a real probability between 0 and 1.
</details>

---

## Lesson 8 — Move the probability limit
**Predict:** on the validation rows, what happens to the missed cancers and to the false alarms when the limit goes
from 0.5 down to 0.2, 0.1 and 0.05?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
model = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[train], y[train])
p = model.predict_proba(X[val])[:, 1]
print("limit  missed cancers  false alarms  right")
for limit in [0.5, 0.3, 0.2, 0.1, 0.05]:
    says = p >= limit
    print(f"{limit:>5}{(~says & (y[val] == 1)).sum():>16}{(says & (y[val] == 0)).sum():>14}{(says == y[val]).sum():>7}")
```

<details><summary>Check after you try</summary>

When the limit goes down, the model **misses fewer cancers** (7, 6, 4, 3, 2) but raises **many more false alarms**
(1, 11, 14, 20, 31). At 0.2 it misses 4 cancers and has 14 false alarms. Accuracy (the "right" column) falls from 77
to 68 at limit 0.3, to 67 at 0.2 and to 52 at 0.05, because accuracy treats both mistakes alike. Which limit is best
depends on what each mistake costs (Day 22).
Here the limits were only compared on validation rows.
</details>

---

## Lesson 9 — A curved boundary from new features
**Predict:** the boundary of logistic regression is straight in the features you give it. If you also give it
`radius²`, `texture²` and `radius × texture`, can it bend? Will validation accuracy rise?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
straight = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[train], y[train])
curved = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                       LogisticRegression(C=1e6, tol=1e-10, max_iter=10000)).fit(X[train], y[train])
print("validation right of 85:  straight", (straight.predict(X[val]) == y[val]).sum(),
      "  with squares and product", (curved.predict(X[val]) == y[val]).sum())
radius = np.linspace(8, 24, 1601)
for name, m in [("straight", straight), ("curved", curved)]:
    at = []
    for texture in [15.0, 20.0, 25.0]:                             # the radius where p reaches 0.5
        row = np.column_stack([radius, np.full(len(radius), texture)])
        at.append(radius[np.argmax(m.predict_proba(row)[:, 1] >= 0.5)])
    bend = abs(at[1] - (at[0] + at[2]) / 2)                        # 0 means the three points lie on a straight line
    print(f"{name:<8} radius at p = 0.5 for texture 15, 20, 25: {at[0]:.2f}, {at[1]:.2f}, {at[2]:.2f}   bend = {bend:.1f}")
```

<details><summary>Check after you try</summary>

**No.** Both models get **77** of 85. The curved model does bend: along texture 15, 20, 25 the radius where p = 0.5
is 15.76, 14.35, 13.79, and the middle point is **0.4** radius units away from the straight line through the outer
two points. For the straight model this bend is 0. But the bend did not help here. The two features do not contain
enough information to separate the missed cancers (lesson section 11). A more flexible boundary can also overfit,
and only validation rows can tell you.
</details>

---

## Final task — answer a manager
A manager reads the weights of the lesson model: **radius 1.105, texture 0.181**. She says: **"Texture is
unimportant, because its weight is so small."**

Write 4 sentences:
1. Say what the texture weight means for the **odds** (one unit, and five units).
2. Compare the two features with a step of **one standard deviation**.
3. Why can you not rank the features by the size of the weight alone?
4. Why can you not say that texture "causes" a lump to be malignant?

Put your answer in [results_log.md](results_log.md) **before** you open the answers.
