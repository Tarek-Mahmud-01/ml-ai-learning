# Day 5 — Practice by topic with real datasets

[← Chapter page](../README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| diabetes | one patient | built into scikit-learn |
| `tips.csv` | one restaurant bill | seaborn example data |
| `penguins.csv` | one penguin | Palmer Penguins |
| `mpg.csv` | one car | seaborn example data |

When a lesson compares models, it uses training and validation rows only. The test rows are never used.

---

## Lesson 1 — The cost of a real model (diabetes)
**Predict:** validation RMSE of the Day 4 line was 59.28. What is its validation cost J?

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]
w, b = np.polyfit(train["bmi"], train["target"], 1)

for name, slope, start in [("mean baseline", 0.0, train["target"].mean()), ("line on bmi", w, b)]:
    d = slope * val["bmi"] + start - val["target"]
    J = np.sum(d ** 2) / (2 * len(d))
    print(f"{name:<14} val J = {J:8.2f}   sqrt(2J) = {np.sqrt(2 * J):.2f}")
```

<details><summary>Check after you try</summary>

J = MSE ÷ 2, so J ≈ 59.28² ÷ 2, about **1757**. The code gives **1757.29** for the line and **2834.95** for the
baseline. √(2J) gives back the RMSE: **59.28** and **75.30**.
J is good for training. For people, report RMSE, because it uses the unit of the target.
</details>

---

## Lesson 2 — Walking along one weight (tips)
Model: `tip = w × total_bill` (no intercept, so there is only one weight).
**Predict:** at w = 0.05, is the slope of J positive or negative?

```python
import numpy as np
import pandas as pd

t = pd.read_csv("datasets/tips.csv")
order = np.random.default_rng(42).permutation(len(t))
train = t.iloc[order[:170]]
x, y = train["total_bill"].to_numpy(), train["tip"].to_numpy()

for w in [0.05, 0.10, 0.14, 0.15, 0.20]:
    d = w * x - y
    print(f"w = {w:.2f}   J = {np.mean(d ** 2) / 2:7.4f}   dJ/dw = {np.mean(d * x):8.3f}")

best = np.sum(x * y) / np.sum(x ** 2)
print("w where the slope is zero:", round(best, 4), "  slope there:", f"{abs(np.mean((best * x - y) * x)):.1e}")
```

<details><summary>Check after you try</summary>

At w = 0.05 the slope is **negative**, so raising w lowers J. The slope changes sign between **0.14** and **0.15**.
The slope is zero at w = Σxy ÷ Σx² = **0.1439** (a tip of about 14% of the bill). This formula comes from setting
`Σ(w·x − y)·x = 0` and solving for w. It is the one-weight version of the closed form.
</details>

---

## Lesson 3 — A real bowl can be very stretched (diabetes)
**Predict:** start at the best line. You add 1 to w, or you add 1 to b. Which raises the cost more?

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train = data.iloc[order[:309]]
y = train["target"].to_numpy()

for name, x in [("raw bmi", train["bmi"].to_numpy()),
                ("bmi minus its mean", (train["bmi"] - train["bmi"].mean()).to_numpy())]:
    w, b = np.polyfit(x, y, 1)

    def cost(w_, b_):
        return np.mean((w_ * x + b_ - y) ** 2) / 2

    base = cost(w, b)
    print(f"{name:<19} +1 on w: J rises {cost(w + 1, b) - base:7.2f}"
          f"    +1 on b: J rises {cost(w, b + 1) - base:5.2f}")
```

<details><summary>Check after you try</summary>

With raw BMI, `+1` on **w** raises J by **360.52**, and `+1` on b raises it by only **0.50**. The bowl is very
**steep** in one direction and very **flat** in another. A rise of ½ × (mean of x²) comes from w, and ½ from b.
After subtracting the mean from BMI, `+1` on w raises J by only **9.40**: the bowl is much rounder.
Day 6 shows why a stretched bowl makes gradient descent slow.
</details>

---

## Lesson 4 — Units change the size of the gradient (penguins)
**Predict:** you change flipper length from millimetres to metres. Does `∂J/∂w` at (0, 0) stay the same?

```python
import numpy as np
import pandas as pd

p = pd.read_csv("datasets/penguins.csv").dropna(subset=["flipper_length_mm", "body_mass_g"])
y = p["body_mass_g"].to_numpy()

for name, x in [("flipper in mm", p["flipper_length_mm"].to_numpy()),
                ("flipper in metres", p["flipper_length_mm"].to_numpy() / 1000)]:
    d = 0 * x + 0 - y                       # the line w = 0, b = 0
    print(f"{name:<18} dJ/dw = {np.mean(d * x):12.1f}   dJ/db = {np.mean(d):8.1f}")
```

<details><summary>Check after you try</summary>

No. `∂J/∂w` is **−853,992** with millimetres and **−854** with metres: **1000 times** smaller, because the
slope of w contains x. `∂J/∂b` stays **−4201.8**, because it does not contain x. The same model and data can have
very different gradient sizes. So a good step size depends on the units (Day 6 and Day 11).
</details>

---

## Lesson 5 — Autograd, float32 and float64 (cars)
**Predict:** on the real `bmi` data, `float32` failed a 1e-6 check (lesson section 8). Will it also fail here?

```python
import numpy as np
import pandas as pd
import torch

cars = pd.read_csv("datasets/mpg.csv")
order = np.random.default_rng(42).permutation(len(cars))
train = cars.iloc[order[:278]]
x, y = train["weight"].to_numpy() / 1000, train["mpg"].to_numpy()    # weight in thousands

d = (-5.0) * x + 40.0 - y
formula = np.array([np.mean(d * x), np.mean(d)])
print("formula:", formula.round(6))

for dtype in [torch.float64, torch.float32]:
    xt, yt = torch.tensor(x, dtype=dtype), torch.tensor(y, dtype=dtype)
    p = torch.tensor([-5.0, 40.0], dtype=dtype, requires_grad=True)
    J = ((p[0] * xt + p[1] - yt) ** 2).mean() / 2
    J.backward()
    gap = np.abs(p.grad.numpy().astype(float) - formula).max()
    print(f"{str(dtype):<14} autograd: {p.grad.numpy().round(6)}   largest gap: {gap:.1e}")
```

<details><summary>Check after you try</summary>

**No, here it passes:** the `float32` gap is **5.5e-08**, while the `float64` gap prints as 0. Why the difference?
`float32` keeps about **7 digits**. So its error grows with the **size** of the numbers. Here the gradient is
about 6.6. On the diabetes data it was about −371, and the gap was 1.1e-05, which failed.
So a fixed limit such as 1e-6 can pass or fail only because of the size of your numbers.
For a **gradient check**, use `float64`. For training neural networks, `float32` is normal.
</details>

---

## Lesson 6 — A cost that is not a quadratic: RMSE (diabetes)
**Predict:** the lesson said that a large h is no problem for the central difference of J. Is a large h also
fine for RMSE?

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train = data.iloc[order[:309]]
x, y = train["bmi"].to_numpy(), train["target"].to_numpy()

def rmse(w):
    return np.sqrt(np.mean((w * x + 10 - y) ** 2))

d = 5.0 * x + 10 - y
true = np.mean(d * x) / np.sqrt(np.mean(d ** 2))       # chain rule on a square root
for h in [1.0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
    central = (rmse(5 + h) - rmse(5 - h)) / (2 * h)
    print(f"h = {h:.0e}   central error = {abs(central - true):.1e}")
```

<details><summary>Check after you try</summary>

**No.** RMSE has a square root, so it is **not** a quadratic. At h = 1 the error is large (about **0.37**).
It falls to its smallest value near **h = 1e-6**, and then it **rises** again from round-off. This is the full
"down, then up" shape. The true slope used the chain rule: the derivative of `√u` is `1 ÷ (2√u)`.
</details>

---

## Lesson 7 — Which way does one row pull the slope? (diabetes)
Start at the flat baseline: `w = 0`, `b` = mean score. One training patient has a **low** BMI (18.0) and a **low**
score (94). This patient agrees with a **rising** line.

**Predict:** does this patient push `w` **up** or **down**? (`w` goes **down** when its slope is positive.)

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train = data.iloc[order[:309]]
bmi, y = train["bmi"], train["target"]
d = y.mean() - y                                  # prediction error of the flat baseline
row = bmi.idxmin()
print("patient", row, " bmi:", bmi[row], " score:", y[row])

for name, x in [("raw bmi", bmi), ("bmi minus mean", bmi - bmi.mean())]:
    pull = d * x / len(x)
    print(f"{name:<15} this row's pull: {pull[row]:6.2f}   total dJ/dw: {pull.sum():8.2f}")
    print(f"{'':<15} all positive pulls: {pull[pull > 0].sum():7.1f}   all negative pulls: {pull[pull < 0].sum():7.1f}")
```

<details><summary>Check after you try</summary>

With **raw** BMI, this patient's pull is **+3.44**, so it pushes `w` **down**, although it agrees with a rising line!
With **centred** BMI (mean subtracted), its pull is **−1.63**: it pushes `w` **up**.

The **total** slope is the same, **−184.29**, because at the baseline the errors `d` add to zero. But with raw
BMI there is a big tug of war: **+802** against **−987**. With centred BMI it is only **+34** against **−218**.
With raw x, the slope of w also carries a "move the whole line up or down" part, which belongs to b.
This mixing is why the bowl of lesson 3 is tilted and stretched. Day 6 shows what it does to gradient descent.
</details>

---

## Final task — answer a colleague
A colleague says: **"My gradient is wrong. I checked it at the best line, and the relative error is 1.0."**

Write 4 sentences:
1. What is the true gradient at the best line?
2. Why can the relative error be about 1 even when the code is right?
3. What number would you look at instead?
4. At which other points would you run the check?

Put your answer in [results_log.md](results_log.md).
