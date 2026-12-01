# Day 4 — Practice by topic with real datasets

[← Chapter page](../README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| `penguins.csv` | one penguin | Palmer Penguins |
| `tips.csv` | one restaurant bill | seaborn example data |
| `mpg.csv` | one car | seaborn example data |
| `anscombe.csv` | one point of four small sets | Anscombe, 1973 |
| diabetes | one patient | built into scikit-learn |

When a lesson **compares** models, it splits the rows first (seed 42) and never uses the test part.
When a lesson only **describes** the data and chooses nothing, it may use all rows.

---

## Lesson 1 — What slope and intercept mean (penguins)
**Predict:** we fit `body_mass_g` from `flipper_length_mm`. What is the unit of the slope? Can the intercept be a real penguin weight?

```python
import pandas as pd
from sklearn.linear_model import LinearRegression

p = pd.read_csv("datasets/penguins.csv").dropna(subset=["flipper_length_mm", "body_mass_g"])
model = LinearRegression().fit(p[["flipper_length_mm"]], p["body_mass_g"])

print("rows:", len(p))
print("slope:", round(model.coef_[0], 2), " intercept:", round(model.intercept_, 1))
print("flipper length goes from", p["flipper_length_mm"].min(), "to", p["flipper_length_mm"].max())
new = pd.DataFrame({"flipper_length_mm": [200, 0]})
print("predictions at 200 mm and 0 mm:", model.predict(new).round(0))
```

<details><summary>Check after you try</summary>

The slope is **49.69 grams per mm**: a penguin with a flipper 1 mm longer has a predicted body mass about 50 g higher.
The intercept is **−5780.8 g**. A negative weight is impossible. Our flippers go from **172 to 231 mm**, so
0 mm is very far outside the data. At 200 mm (inside the range) the line predicts **4156 g**, which is a sensible value.
This is **extrapolation**: the model gives a number for any x, with no warning.
</details>

---

## Lesson 2 — Residuals row by row (tips)
**Predict:** if the line predicts a tip of 3.00 and the real tip is 4.50, what is the residual?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

t = pd.read_csv("datasets/tips.csv")
order = np.random.default_rng(42).permutation(len(t))
train, val = t.iloc[order[:170]], t.iloc[order[170:206]]

model = LinearRegression().fit(train[["total_bill"]], train["tip"])
view = val[["total_bill", "tip"]].head(6).copy()
view["predicted"] = model.predict(val[["total_bill"]].head(6))
view["residual"] = view["tip"] - view["predicted"]
print(view.round(2).to_string())
```

<details><summary>Check after you try</summary>

The residual in the question is 4.50 − 3.00 = **+1.50**: the line predicted too low.
In your table, check each row yourself: **residual = tip − predicted**. A negative residual means the line
predicted **too high** for that bill.
</details>

---

## Lesson 3 — Beat the baseline with the best single feature (tips)
**Predict:** which column gives the better line for `tip`: `total_bill` or `size` (number of people)?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

t = pd.read_csv("datasets/tips.csv")
order = np.random.default_rng(42).permutation(len(t))
train, val = t.iloc[order[:170]], t.iloc[order[170:206]]

miss = val["tip"] - train["tip"].mean()
print("mean baseline: val RMSE", round(np.sqrt(np.mean(miss ** 2)), 3))
for name in ["total_bill", "size"]:
    model = LinearRegression().fit(train[[name]], train["tip"])
    miss = val["tip"] - model.predict(val[[name]])
    print(f"{name:<11} train r {train[name].corr(train['tip']):.3f}"
          f"  val RMSE {np.sqrt(np.mean(miss ** 2)):.3f}")
```

<details><summary>Check after you try</summary>

`total_bill` has the larger training r (**0.658** against **0.435**), so our rule chooses it.
On validation, the RMSE is **1.099** for `total_bill`, **1.444** for `size` and **1.663** for the mean baseline.
Here the rule and the validation score agree. With only 36 validation rows, a different seed could give
different numbers.
</details>

---

## Lesson 4 — A funnel in the residuals (tips)
**Predict:** are the misses the same size for small bills and large bills?

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

t = pd.read_csv("datasets/tips.csv")
order = np.random.default_rng(42).permutation(len(t))
train = t.iloc[order[:170]]

model = LinearRegression().fit(train[["total_bill"]], train["tip"])
residual = train["tip"] - model.predict(train[["total_bill"]])

groups = pd.qcut(train["total_bill"], 3, labels=["small bill", "middle bill", "large bill"])
print(residual.groupby(groups, observed=True).agg(["count", "mean", "std"]).round(2))

plt.scatter(train["total_bill"], residual, alpha=0.6)
plt.axhline(0, color="black")
plt.xlabel("Total bill")
plt.ylabel("Residual")
plt.show()
```

<details><summary>Check after you try</summary>

The mean residual is close to 0 in all three groups. But the **spread** (std) is much larger for large bills:
**1.36**, against **0.74** and **0.78**. The picture opens like a **funnel**. So the line is much less exact
for large bills. One RMSE number hides this. Day 8 teaches what you can do about it.
</details>

---

## Lesson 5 — A curve in the residuals (cars)
**Predict:** a heavier car uses more fuel, so it goes fewer miles per gallon (`mpg`). Will a straight line be the right shape?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

cars = pd.read_csv("datasets/mpg.csv")
order = np.random.default_rng(42).permutation(len(cars))
train, val = cars.iloc[order[:278]], cars.iloc[order[278:337]]

model = LinearRegression().fit(train[["weight"]], train["mpg"])
print("slope:", round(model.coef_[0], 5), " intercept:", round(model.intercept_, 2))
for name, guess in [("baseline", train["mpg"].mean()), ("line", model.predict(val[["weight"]]))]:
    print(name, "val RMSE:", round(np.sqrt(np.mean((val["mpg"] - guess) ** 2)), 2))

residual = train["mpg"] - model.predict(train[["weight"]])
groups = pd.qcut(train["weight"], 5, labels=["very light", "light", "middle", "heavy", "very heavy"])
print(residual.groupby(groups, observed=True).mean().round(2))
```

<details><summary>Check after you try</summary>

The line is much better than the baseline: validation RMSE **4.68** against **8.25**. But look at the mean
residual by weight group: **+1.63**, −0.73, −0.59, −1.16, **+0.82**. It is **positive at both ends** and
**negative in the middle**. That is a **U shape**: the true relationship bends, so a straight line is the wrong shape.

The slope is very small (**−0.00795**) because the unit of weight is small. It does not mean that weight is
unimportant. Day 14 adds curve terms.
</details>

---

## Lesson 6 — The same line, four different stories (Anscombe)
**Predict:** if four datasets give the same line, will their residual plots also look the same?

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

a = pd.read_csv("datasets/anscombe.csv")
fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharex=True, sharey=True)
for ax, (name, g) in zip(axes.ravel(), a.groupby("set")):
    w, b = np.polyfit(g["x"], g["y"], 1)
    e = g["y"] - (w * g["x"] + b)
    print(name, "w:", round(w, 3), " b:", round(b, 3), " RMSE:", round(np.sqrt(np.mean(e ** 2)), 3))
    ax.scatter(g["x"], e)
    ax.axhline(0, color="black")
    ax.set_title(f"Set {name}")
plt.show()

four = a[a["set"] == "IV"]
w, b = np.polyfit(four["x"], four["y"], 1)
far = four.loc[four["x"].idxmax()]
print("set IV, residual of the far point:", round(abs(far["y"] - (w * far["x"] + b)), 3))
```

<details><summary>Check after you try</summary>

All four give almost the same line, about **ŷ = 0.5x + 3.0**, with RMSE about **1.12**. The residual plots are very
different: set I is a cloud, set II is a smooth **curve**, set III has **one outlier**, and in set IV all points
but one share the same x.

In set IV, the far point has a residual of **0**. The line goes right through it, because that one point
**decides** the slope. So a small residual does **not** prove that a point has little power over the line.
</details>

---

## Lesson 7 — Groups change the slope (penguins)
**Predict:** is the slope of bill depth on bill length positive or negative?

```python
import numpy as np
import pandas as pd

p = pd.read_csv("datasets/penguins.csv").dropna(subset=["bill_length_mm", "bill_depth_mm"])
print("all penguins:", round(np.polyfit(p["bill_length_mm"], p["bill_depth_mm"], 1)[0], 3))
for name, g in p.groupby("species"):
    print(name, round(np.polyfit(g["bill_length_mm"], g["bill_depth_mm"], 1)[0], 3))
```

<details><summary>Check after you try</summary>

For all penguins together the slope is **−0.085**. Inside each species it is positive: Adelie **0.179**,
Chinstrap **0.222**, Gentoo **0.205**. This is the Simpson's paradox that you met on Day 3, now seen with slopes.
A single line over mixed groups can point the wrong way.
</details>

---

## Lesson 8 — Swapping x and y (diabetes)
**Predict:** the slope of "score from BMI" is about 9.80. Is the slope of "BMI from score" equal to 1 ÷ 9.80?

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train = data.iloc[order[:309]]

first = np.polyfit(train["bmi"], train["target"], 1)[0]
second = np.polyfit(train["target"], train["bmi"], 1)[0]
r = train["bmi"].corr(train["target"])

print("score from bmi:", round(first, 4))
print("bmi from score:", round(second, 4))
print("1 / first slope:", round(1 / first, 4))
print("first x second:", round(first * second, 4), "  r squared:", round(r ** 2, 4))
```

<details><summary>Check after you try</summary>

**No.** "BMI from score" has slope **0.0315**, and 1 ÷ 9.80 is **0.102**. The first line makes the **vertical**
misses (in score) small. The second makes the misses in **BMI** small. These are different jobs.
The product of the two slopes is **r² = 0.3085**. The two lines are the same only when r is exactly +1 or −1.
So fit the line in the direction in which you will **predict**.
</details>

---

## Final task — answer a manager
A manager reads your result and says: **"The BMI slope is 9.8. So if we help a patient to lose 3 BMI points,
their score next year will be about 29 points lower. Correct?"**

Write 4 sentences:
1. What does the slope really describe?
2. Why can you not promise the drop of 29 points?
3. What other thing could be involved?
4. What would you need to test the manager's claim?

Put your answer in [results_log.md](results_log.md).
