# Day 6 — Practice by topic with real datasets

[← Chapter page](../README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| `tips.csv` | one restaurant bill | seaborn example data |
| `penguins.csv` | one penguin | Palmer Penguins |
| `mpg.csv` | one car | seaborn example data |
| diabetes | one patient | built into scikit-learn |

When a lesson splits rows, it uses seed 42, and the test part is not used.

---

## Lesson 1 — Predict the learning-rate limit (tips)
Predict `tip` from the raw `total_bill`.
**Predict:** calculate the limit `2 / λ_largest`. What happens just below it, and just above it?

```python
import numpy as np
import pandas as pd

t = pd.read_csv("datasets/tips.csv")
order = np.random.default_rng(42).permutation(len(t))
train = t.iloc[order[:170]]
x, y = train["total_bill"].to_numpy(), train["tip"].to_numpy()

H = np.array([[np.mean(x ** 2), np.mean(x)], [np.mean(x), 1.0]])
limit = 2 / np.linalg.eigvalsh(H)[1]
print("mean(x^2):", round(H[0, 0], 1), "  limit:", round(limit, 6))
print("best line (w, b):", np.polyfit(x, y, 1).round(4))

for factor in [0.9, 1.1]:
    w = b = 0.0
    for step in range(1, 1001):
        d = w * x + b - y
        w, b = w - factor * limit * np.mean(d * x), b - factor * limit * np.mean(d)
        if step in (10, 100, 1000):
            J = np.mean((w * x + b - y) ** 2) / 2
            print(f"{factor} x limit, step {step:>4}: w = {w:.3g}  b = {b:.3g}  J = {J:.3g}")
```

<details><summary>Check after you try</summary>

The limit is about **0.00435**. At 0.9 × limit the cost **falls**. At 1.1 × limit it **explodes** to
astronomical numbers. But look: even below the limit, after 1,000 steps **b is about 0.45**, and the best b is
**0.976**. "It does not diverge" is not the same as "it has arrived". b moves along the flat direction of the bowl,
so it is slow.
</details>

---

## Lesson 2 — Scaling saves millions of steps (penguins)
**Predict:** with raw flipper length (about 200 mm), will 100,000 steps reach the best line?

```python
import numpy as np
import pandas as pd

p = pd.read_csv("datasets/penguins.csv").dropna(subset=["flipper_length_mm", "body_mass_g"])
x, y = p["flipper_length_mm"].to_numpy(), p["body_mass_g"].to_numpy()
low, high = np.linalg.eigvalsh([[np.mean(x ** 2), np.mean(x)], [np.mean(x), 1.0]])
print(f"raw: limit {2 / high:.2e}, condition number {high / low:,.0f}")
print("best line (w, b):", np.polyfit(x, y, 1).round(2))

w = b = 0.0
alpha = 0.9 * 2 / high
for step in range(100_000):
    d = w * x + b - y
    w, b = w - alpha * np.mean(d * x), b - alpha * np.mean(d)
print(f"raw, after 100,000 steps:  w = {w:.2f}  b = {b:.2f}")

mu, sigma = x.mean(), x.std()
z = (x - mu) / sigma
wz = bz = 0.0
for step in range(1, 10_000):
    d = wz * z + bz - y
    if np.hypot(np.mean(d * z), np.mean(d)) < 1e-6:
        break
    wz, bz = wz - 0.5 * np.mean(d * z), bz - 0.5 * np.mean(d)
print(f"scaled, after {step - 1} steps:    w = {wz / sigma:.2f}  b = {bz - wz * mu / sigma:.2f}")
```

<details><summary>Check after you try</summary>

**No.** The condition number is about **8 million**. After 100,000 steps the raw line is about w = 21.7,
b = −123, very far from **49.69** and **−5780.83**. The scaled version arrives at the exact line in **32** steps.
(These rows are only used to compare two ways of fitting the same line. We choose no model here.)
</details>

---

## Lesson 3 — Batch size (cars)
Predict `mpg` from scaled `weight`. All three runs use 5 epochs and α = 0.05.
**Predict:** which batch size gets closest to the lowest cost: 1, 16 or all 278 rows?

```python
import numpy as np
import pandas as pd

cars = pd.read_csv("datasets/mpg.csv")
order = np.random.default_rng(42).permutation(len(cars))
train = cars.iloc[order[:278]]
x, y = train["weight"].to_numpy(), train["mpg"].to_numpy()
z = (x - x.mean()) / x.std()
w_best, b_best = np.polyfit(z, y, 1)
lowest = np.mean((w_best * z + b_best - y) ** 2) / 2

for batch in [1, 16, 278]:
    rng = np.random.default_rng(0)
    w = b = 0.0
    updates = 0
    for epoch in range(5):
        mixed = rng.permutation(len(z))
        for start in range(0, len(z), batch):
            rows = mixed[start:start + batch]
            d = w * z[rows] + b - y[rows]
            w, b = w - 0.05 * np.mean(d * z[rows]), b - 0.05 * np.mean(d)
            updates += 1
    print(f"batch {batch:>3}: {updates:>4} updates, gap after 5 epochs {np.mean((w * z + b - y) ** 2) / 2 - lowest:.3f}")
```

<details><summary>Check after you try</summary>

Batch **16** wins here: gap about **0.022** after 90 updates. Batch **1** made far more updates (1,390), but its
noise leaves a gap of about **0.272**. The full batch made only **5** updates, so it is still far away
(about **182**). With another α, seed or number of epochs, the order can change.
</details>

---

## Lesson 4 — Two stop rules (tips)
Start at (0, 0), α = 0.001. Rule A stops when the cost falls by less than 0.00001 in one step.
Rule B stops when the gradient length is below 0.00001.
**Predict:** which rule gets close to the best line?

```python
import numpy as np
import pandas as pd

t = pd.read_csv("datasets/tips.csv")
order = np.random.default_rng(42).permutation(len(t))
train = t.iloc[order[:170]]
x, y = train["total_bill"].to_numpy(), train["tip"].to_numpy()

def cost(w, b):
    return np.mean((w * x + b - y) ** 2) / 2

for rule in ["A: small cost change", "B: small gradient"]:
    w = b = 0.0
    previous = cost(w, b)
    for step in range(1, 200_000):
        d = w * x + b - y
        w, b = w - 0.001 * np.mean(d * x), b - 0.001 * np.mean(d)
        if rule.startswith("A"):
            if previous - cost(w, b) < 1e-5:
                break
            previous = cost(w, b)
        else:
            d = w * x + b - y
            if np.hypot(np.mean(d * x), np.mean(d)) < 1e-5:
                break
    print(f"{rule:<21} step {step:>6}: w = {w:.4f}  b = {b:.4f}  J = {cost(w, b):.4f}")
w, b = np.polyfit(x, y, 1)
print(f"{'best line':<33} w = {w:.4f}  b = {b:.4f}  J = {cost(w, b):.4f}")
```

<details><summary>Check after you try</summary>

Rule A stops at step **2,716** with b about **0.35**. The best b is **0.976**. Rule B continues to step **60,922**
and gets w = **0.1021**, b = **0.9764**, almost exactly the best line. A rule on cost change alone can stop far
too early when α is small. (The "right" limits for B depend on the units of the data.)
</details>

---

## Lesson 5 — The class notes example, with other x values
The notes start at m = 3, c = 1 for the row x = 2, y = 10, with α = 0.1 and loss `(y − ŷ)²`. The starting error is 3.
Below, every x starts with the same error 3 (we change c to make this true).
**Predict:** what happens for x = 3 and for x = 4?

```python
for x in [2, 3, 4]:
    y, m = 10.0, 3.0
    c = y - 3 - m * x                      # so that the starting error y - y_hat is 3
    errors = []
    for step in range(6):
        error = y - (m * x + c)
        errors.append(round(error, 2))
        m = m - 0.1 * (-2 * x * error)     # the notes' gradients
        c = c - 0.1 * (-2 * error)
    print(f"x = {x}: factor {1 - 0.2 * (x ** 2 + 1):5.1f}   errors: {errors}")
```

<details><summary>Check after you try</summary>

x = 2: the factor is **0**, so the error is 0 after one step. x = 3: the factor is **−1**, so the error flips between
+3 and −3 forever. x = 4: the factor is **−2.4**, so the error **grows**: 3, −7.2, 17.28, ...
The same α behaves in three completely different ways.
</details>

---

## Lesson 6 — Momentum on a very stretched bowl (diabetes)
Raw `bmi`, stop when the gradient length is below 0.000001.
**Predict:** the lesson found that β = 0.9 was worse than 0.8 on the delivery data. Will β = 0.99 be too much here?

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train = data.iloc[order[:309]]
x, y = train["bmi"].to_numpy(), train["target"].to_numpy()
largest = np.linalg.eigvalsh([[np.mean(x ** 2), np.mean(x)], [np.mean(x), 1.0]])[1]

for alpha, beta in [(0.0025, 0.0), (0.0025, 0.9), (0.0025, 0.99), (0.005, 0.9)]:
    w = b = vw = vb = 0.0
    for step in range(1_000_000):
        d = w * x + b - y
        gw, gb = np.mean(d * x), np.mean(d)
        if np.hypot(gw, gb) < 1e-6:
            break
        vw, vb = beta * vw + gw, beta * vb + gb
        w, b = w - alpha * vw, b - alpha * vb
    print(f"alpha {alpha}, beta {beta:<5} steps {step:>7}   w = {w:.4f}  b = {b:.4f}")
print(f"stability limit: plain GD {2 / largest:.5f}, momentum 0.9 {2 * 1.9 / largest:.5f}")
```

<details><summary>Check after you try</summary>

All four runs reach the same line. Plain GD needs **227,966** steps. β = 0.9 needs **22,665**, and β = 0.99 only
**3,164**. This bowl is far more stretched than the delivery bowl, so a larger β pays off here. **The best β depends
on the problem.**
With momentum, the stability limit also changes: it becomes `2(1 + β) / λ_largest`. So α = 0.005, which would
diverge in plain GD, converges with β = 0.9.
</details>

---

## Lesson 7 — Read the cost curves (cars)
Four learning rates on scaled `weight`.
**Predict:** which α is too slow, which is good, and which diverges? (Remember: for scaled x the limit is 2.)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

cars = pd.read_csv("datasets/mpg.csv")
order = np.random.default_rng(42).permutation(len(cars))
train = cars.iloc[order[:278]]
x, y = train["weight"].to_numpy(), train["mpg"].to_numpy()
z = (x - x.mean()) / x.std()

for alpha in [0.01, 0.1, 1.5, 2.1]:
    w = b = 0.0
    costs = []
    for step in range(51):
        d = w * z + b - y
        costs.append(np.mean(d ** 2) / 2)
        w, b = w - alpha * np.mean(d * z), b - alpha * np.mean(d)
    print(f"alpha {alpha:<5} J at step 0, 10, 50: {costs[0]:.1f}, {costs[10]:.1f}, {costs[50]:,.1f}")
    plt.plot(costs, label=f"alpha {alpha}")
plt.yscale("log")
plt.xlabel("step")
plt.ylabel("J (log scale)")
plt.legend()
plt.show()
```

<details><summary>Check after you try</summary>

The lowest cost is about 9.0. α = **0.01** is too slow: J is still about **120** after 50 steps. α = **0.1** gets close
by step 50. α = **1.5** is there by step 10, although it jumps past the minimum each time (its factor is −0.5).
α = **2.1** is above the limit, so J **rises** to millions.
</details>

---

## Final task — help a colleague
A colleague runs gradient descent on raw `bmi` with α = 0.01. The cost at each step is:
**14,648 → 484,816 → 18,676,265 → 722,528,101 → ...**

Write 4 sentences:
1. What is happening?
2. How can they **predict** a safe α for this data?
3. What change to the data would make training much easier?
4. How will they know when training has really converged?

Put your answer in [results_log.md](results_log.md).
