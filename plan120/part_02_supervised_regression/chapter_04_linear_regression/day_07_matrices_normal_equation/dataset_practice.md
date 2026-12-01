# Day 7 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| diabetes | one patient | built into scikit-learn (Day 1 split, `scaled=False`) |
| `datasets/penguins.csv` | one penguin | Palmer Penguins (the same file as Day 3) |

In the penguin lessons we use all rows. We only **read weights** there. We do not claim any prediction score.

---

## Lesson 1 — A prediction is a dot product (diabetes)
**Predict:** if you take the dot product of the 10 weights with one patient and add the intercept, will it equal `model.predict`?

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]
features = list(data.columns[:-1])
model = LinearRegression().fit(train[features], train["target"])

patient = val[features].iloc[0]
for name, weight, value in zip(features, model.coef_, patient):
    print(f"{name:<4}{weight:9.3f} x {value:8.3f} = {weight * value:9.2f}")
print("dot product + intercept:", round(np.dot(model.coef_, patient) + model.intercept_, 3))
print("model.predict:          ", round(model.predict(val[features].iloc[[0]])[0], 3))
print("real value:             ", val["target"].iloc[0])
```

<details><summary>Check after you try</summary>

Both ways give the **same** number. The table of 10 products shows how the prediction is built.
Be careful: a big product is not "importance". `age × weight` and `s5 × weight` depend on the units and on the intercept.
</details>

---

## Lesson 2 — Shapes (diabetes)
**Predict:** write the shapes of `X`, `X.T`, `X.T @ X` and `X.T @ y` before you run the code. X has 309 rows and 10 features, plus the column of 1s.

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
X = np.column_stack([np.ones(309), train.drop(columns="target")])
y = train["target"].to_numpy()

for label, array in [("X", X), ("X.T", X.T), ("X.T @ X", X.T @ X), ("X.T @ y", X.T @ y)]:
    print(f"{label:<9}{array.shape}")
print("X.T @ X is symmetric:", np.allclose(X.T @ X, (X.T @ X).T))
print("top-left number of X.T @ X:", (X.T @ X)[0, 0])
try:
    y @ X
    X @ y
except ValueError:
    print("X @ y fails: the inner sizes are 11 and 309")
```

<details><summary>Check after you try</summary>

`X` is (309, 11), `X.T` is (11, 309), `X.T @ X` is (11, 11) and `X.T @ y` is (11,).
**Symmetric** means: the matrix is equal to its own transpose.
The size of `XᵀX` depends only on the number of **columns**, not rows.
The top-left number is **309**: it is the column of 1s dotted with itself, so it counts the rows.
`y @ X` works (sizes 309 and 309). `X @ y` does not.
</details>

---

## Lesson 3 — Your own normal equation (penguins)
**Predict:** will the normal equation and `np.linalg.lstsq` give the same weights for body mass from flipper length and bill depth?

```python
import numpy as np
import pandas as pd

p = pd.read_csv("datasets/penguins.csv").dropna(subset=["flipper_length_mm", "bill_depth_mm", "body_mass_g"])
X = np.column_stack([np.ones(len(p)), p["flipper_length_mm"], p["bill_depth_mm"]])
y = p["body_mass_g"].to_numpy()

normal = np.linalg.solve(X.T @ X, X.T @ y)
library = np.linalg.lstsq(X, y, rcond=None)[0]
print("rows used:", len(p))
print("normal equation:", normal.round(3))
print("lstsq:          ", library.round(3))
print("residuals add to about 0:", abs((y - X @ normal).sum()) < 1e-6)
```

<details><summary>Check after you try</summary>

342 rows are used (2 rows have no measurements). The two answers match:
intercept about −6541.9, flipper weight about 51.5 grams per mm, bill depth weight about 22.6 grams per mm.
The residuals add to about 0 because X has a column of 1s.
</details>

---

## Lesson 4 — "Others fixed" can flip a sign (penguins)
**Predict:** is the weight of `bill_depth_mm` positive or negative when it is alone? What about when flipper length is in the model too?

```python
import numpy as np
import pandas as pd

p = pd.read_csv("datasets/penguins.csv").dropna(subset=["flipper_length_mm", "bill_depth_mm", "body_mass_g"])

def weights(table, columns):
    X = np.column_stack([np.ones(len(table))] + [table[c] for c in columns])
    return np.linalg.lstsq(X, table["body_mass_g"], rcond=None)[0][1:].round(1)

print("depth alone, all penguins:   ", weights(p, ["bill_depth_mm"]))
print("depth + flipper, all:        ", weights(p, ["bill_depth_mm", "flipper_length_mm"]))
for name, group in p.groupby("species"):
    print(f"depth alone, {name:<17}", weights(group, ["bill_depth_mm"]))
print(p.groupby("species")[["bill_depth_mm", "body_mass_g", "flipper_length_mm"]].mean().round(1).to_string())
```

<details><summary>Check after you try</summary>

Alone, over all penguins, the weight is **−191.6**: deeper bills seem to go with **lighter** birds.
With flipper length in the model it is **+22.6**. Inside **each species** (alone) it is also positive.
The table shows why: Gentoo penguins have **shallower** bills but are **heavier** and have longer flippers.
So the meaning of one weight depends on **what else is in the model**. You saw the same kind of reversal on Day 3.
</details>

---

## Lesson 5 — The same measurement twice (penguins)
**Predict:** you add `flipper_cm = flipper_mm / 10` as a new column. What will happen to the three solvers? Will you always get an error?

```python
import numpy as np
import pandas as pd

p = pd.read_csv("datasets/penguins.csv").dropna(subset=["flipper_length_mm", "body_mass_g"])
mm = p["flipper_length_mm"].to_numpy()
y = p["body_mass_g"].to_numpy()
X = np.column_stack([np.ones(len(p)), mm, mm / 10])
print("columns:", X.shape[1], " rank:", np.linalg.matrix_rank(X))

def report(name, w):
    rmse = np.sqrt(np.mean((X @ w - y) ** 2))
    print(f"{name:<6}RMSE {rmse:7.1f}   effect of 1 mm: {w[1] + w[2] / 10:6.2f}")

for name, solver in [("inv", lambda: np.linalg.inv(X.T @ X) @ (X.T @ y)),
                     ("solve", lambda: np.linalg.solve(X.T @ X, X.T @ y)),
                     ("lstsq", lambda: np.linalg.lstsq(X, y, rcond=None)[0])]:
    try:
        report(name, solver())
    except np.linalg.LinAlgError as error:
        print(name, "error:", error)
```

<details><summary>Check after you try</summary>

The rank is 2, but there are 3 columns. On the computer used to write this, **no solver raised an error**.
`solve` and `lstsq` give RMSE 393.1 and about 49.69 grams per mm. `inv` gives a **worse** RMSE of 455.5 and a different effect.
The exact numbers from `inv` can differ on another computer. The lesson is: **no error message does not mean a correct answer.** Check the rank, or use `lstsq`.
</details>

---

## Lesson 6 — Gradient descent without scaling (diabetes)
**Predict:** with raw columns and a safe learning rate, will 100,000 steps reach the best weights?

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
X = np.column_stack([np.ones(309), train.drop(columns="target")])
y = train["target"].to_numpy()

best = np.linalg.solve(X.T @ X, X.T @ y)
rate = 1 / np.linalg.eigvalsh(X.T @ X / 309).max()      # a safe step size for this data
w = np.zeros(11)
for step in range(1, 100_001):
    w -= rate * X.T @ (X @ w - y) / 309
    if step in (1_000, 10_000, 100_000):
        print(f"step {step:>7,}: cost {np.mean((X @ w - y) ** 2) / 2:7.1f}  intercept {w[0]:8.2f}")
print(f"best        : cost {np.mean((X @ best - y) ** 2) / 2:7.1f}  intercept {best[0]:8.2f}")
print(f"safe learning rate: {rate:.7f}")
```

<details><summary>Check after you try</summary>

No. After 100,000 steps the cost is about **1621.9**, but the best cost is about **1504.4**. The intercept is about **−0.99**, not **−349.41**.
(`eigvalsh` gives **eigenvalues**. For now you only need this: the largest one limits the safe step size.)
The big columns force a tiny step. Then the weights of the small columns, such as the column of 1s, move very slowly.
With z-scores (lesson section 7), 10,000 steps are enough.
</details>

---

## Final task — explain to a teammate
A teammate says: **"In the diabetes model, `s5` has weight 66.5 and `bmi` has 5.45. So `s5` is 12 times more important."**

Write 4 sentences:
1. What does the `bmi` weight mean?
2. Why can you not compare the two raw weights?
3. What would you compare instead, or what would you check?
4. What does neither weight show?

Put your answer in [results_log.md](results_log.md).
