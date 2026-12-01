# Day 13 — Practice by topic with datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| wave | one made-up point (**made for practice**) | built in the code |
| `mpg.csv` | one car model, 1970–82 | Auto MPG, seaborn example data |
| diabetes | one patient | built into scikit-learn |

---

## Lesson 1 — Another random sample (wave)
**Predict:** with new random data, will degree 1, degree 3 or degree 12 change its validation RMSE the most?

```python
import numpy as np

for seed in (1, 2, 3, 4):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, 30)
    y = np.sin(2.5 * x + 1) + rng.normal(0, 0.3, 30)
    x_val = rng.uniform(-1, 1, 100)
    y_val = np.sin(2.5 * x_val + 1) + rng.normal(0, 0.3, 100)
    line = []
    for d in (1, 3, 12):
        w = np.linalg.lstsq(np.vander(x, d + 1, increasing=True), y, rcond=None)[0]
        line.append(np.sqrt(np.mean((y_val - np.vander(x_val, d + 1, increasing=True) @ w) ** 2)))
    print("seed", seed, " degree 1: %.3f   degree 3: %.3f   degree 12: %.3f" % tuple(line))
```

<details><summary>Check after you try</summary>

**Degree 12** changes by far the most: its validation RMSE is 0.596, 1.797, 0.398 and 5.015. Degree 1 stays between 0.531 and 0.730, and degree 3 between 0.284 and 0.348.

Degree 12 is the **high variance** model: a new training set can change it completely. Degree 1 is stable, but stably wrong. That is **high bias**.
</details>

---

## Lesson 2 — A validation curve with another feature (cars)
**Predict:** use `weight` instead of `horsepower`. Will degree 2 help as much as it did for horsepower?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

cars = pd.read_csv("datasets/mpg.csv").dropna(subset=["horsepower"]).reset_index(drop=True)
order = np.random.default_rng(42).permutation(len(cars))
train, val = order[:274], order[274:333]
x, y = cars[["weight"]].to_numpy(), cars["mpg"].to_numpy()
for d in (1, 2, 3, 5, 8):
    model = make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(d, include_bias=False),
                          LinearRegression()).fit(x[train], y[train])
    tr = np.sqrt(np.mean((y[train] - model.predict(x[train])) ** 2))
    va = np.sqrt(np.mean((y[val] - model.predict(x[val])) ** 2))
    print(f"degree {d}: train {tr:.3f}  val {va:.3f}")
```

<details><summary>Check after you try</summary>

Degree 2 helps **less** than it did for horsepower. With weight, validation RMSE goes 3.964 → 3.774. With horsepower it went 4.357 → 3.800. After degree 2 the changes are small.

Degree 8 has the lowest validation RMSE here (3.725), only 0.049 below degree 2. On one split of 59 cars that is too small to trust. Choose the simple one.
</details>

---

## Lesson 3 — How often is the gap negative? (cars)
**Predict:** with degree 2 on horsepower, in how many of 100 random splits is the validation error **below** the training error?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

cars = pd.read_csv("datasets/mpg.csv").dropna(subset=["horsepower"]).reset_index(drop=True)
dev = np.random.default_rng(42).permutation(len(cars))[:333]     # no test rows
x, y = cars[["horsepower"]].to_numpy(), cars["mpg"].to_numpy()
gaps = []
for seed in range(100):
    mixed = np.random.default_rng(seed).permutation(dev)
    train, val = mixed[:274], mixed[274:]
    model = make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(2, include_bias=False),
                          LinearRegression()).fit(x[train], y[train])
    tr = np.sqrt(np.mean((y[train] - model.predict(x[train])) ** 2))
    va = np.sqrt(np.mean((y[val] - model.predict(x[val])) ** 2))
    gaps.append(va - tr)
print("splits with a negative gap:", sum(g < 0 for g in gaps), "of 100")
print("smallest gap:", round(min(gaps), 2), "  largest gap:", round(max(gaps), 2))
print("average gap:", round(float(np.mean(gaps)), 2))
```

<details><summary>Check after you try</summary>

In this run, **43 of 100** splits have a negative gap. The gap goes from −1.57 to +1.31, and its average is 0.08.

With only 59 validation cars, the **sign** of one gap here is close to a coin flip. The lesson's split (seed 42) had a gap of −0.70: it was an easier-than-usual validation set. Do not read much into one small gap on a small set.
</details>

---

## Lesson 4 — Read three learning curves (diabetes)
Same split as Day 1: 309 training and 66 validation rows. Day 1's mean baseline had validation RMSE **75.30**. Three recipes: `age` only (1 column), all 10 columns, and all 10 **with squares and pairs** (65 columns; Day 14 explains them). For each size we take 200 random groups of training rows and report the median.

**Predict:** which recipe has high bias? Which has high variance? For which one will more rows help most?

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data, data.target.to_numpy()
order = np.random.default_rng(42).permutation(442)
train, val = order[:309], order[309:375]             # rows from 375 on are the test set

def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))

for name, cols, degree in [("age only", ["age"], 1), ("all 10", list(X.columns), 1),
                           ("65 columns", list(X.columns), 2)]:
    A = X[cols].to_numpy()
    rng = np.random.default_rng(0)
    print(f"{name:<12} rows   train     val")
    for n in (20, 40, 80, 100, 150, 200, 309):
        tr, va = [], []
        for repeat in range(200 if n < 309 else 1):   # at 309 there is only one group
            rows = rng.choice(train, n, replace=False)
            model = make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False),
                                  LinearRegression()).fit(A[rows], y[rows])
            tr.append(rmse(y[rows], model.predict(A[rows])))
            va.append(rmse(y[val], model.predict(A[val])))
        print(f"{n:>17}  {np.median(tr):>6.2f}  {np.median(va):>6.2f}")
```

<details><summary>Check after you try</summary>

![Learning curves of three recipes on the diabetes data](plots/diabetes_learning_curves.png)

The picture **starts at 100 rows**. Below that, some 65-column errors are so high that they would flatten the rest. The printed table shows all sizes.

| Recipe | What the curve says | Diagnosis | Next step |
|---|---|---|---|
| age only | flat; at 309 rows train 75.56, val 72.10, near the baseline 75.30 | **high bias** | add useful columns |
| all 10 | the lines are close from 80 rows; val 48.53 at 309 | the best of the three | better features may help more than rows |
| 65 columns | at 309 rows train 48.44, val 69.04; val still falling | **high variance** | more rows, fewer columns, or regularization (Day 14) |

**Three surprises**
1. **Training RMSE 0.00** at 20 and 40 rows with 65 columns. With more weights than rows, the model fits every training row exactly. That does not make it good.
2. **The 65-column validation error is worse at 80 rows than at 40.** When the number of rows is close to the number of columns, fitting the rows closely needs extreme weights. With **more** columns than rows, the solver picks the smallest weights among many perfect fits, which is calmer. Such a peak is part of what is called **double descent**.
3. **Validation is below training** at 309 rows for "age only" and "all 10": this validation set is a little easier. Day 1 showed it too (baseline 75.30 on validation, 76.52 on training).
</details>

---

## Lesson 5 — The library check (diabetes)
`learning_curve` with `shuffle=False` uses the **first n** training rows.

**Predict:** will it give the same numbers as a loop that also uses the first n rows? And at 20 rows, will it match the "median of 200 groups" from lesson 4?

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import PredefinedSplit, learning_curve

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data.to_numpy(), data.target.to_numpy()
order = np.random.default_rng(42).permutation(442)
train, val = order[:309], order[309:375]
rows = np.concatenate([train, val])
sizes = [20, 80, 200, 309]

_, _, val_scores = learning_curve(
    LinearRegression(), X[rows], y[rows], train_sizes=sizes,
    cv=PredefinedSplit([-1] * 309 + [0] * 66),
    scoring="neg_root_mean_squared_error", shuffle=False)

mine = []
for n in sizes:
    model = LinearRegression().fit(X[train[:n]], y[train[:n]])
    mine.append(np.sqrt(np.mean((y[val] - model.predict(X[val])) ** 2)))

print("library:", (-val_scores[:, 0]).round(2))
print("my loop:", np.round(mine, 2))
```

<details><summary>Check after you try</summary>

The two lists are the **same**: 91.8, 53.12, 50.22, 48.53. The library does what the loop does.

At 20 rows it does **not** match lesson 4 (79.41). Here we use **one** group, the first 20 rows. Lesson 4 reports the **median of 200** groups. One small group can be very unlucky.
</details>

---

## Lesson 6 — More rows and the two parts of the error (wave)
**Predict:** for degree 9, what happens to bias² and variance when you use 120 training positions instead of 30?

```python
import numpy as np

def true_f(x):
    return np.sin(2.5 * x + 1)

x_test = np.linspace(-1, 1, 201)
for n in (30, 120):
    x_train = np.linspace(-1, 1, n)
    rng = np.random.default_rng(42)
    many_y = true_f(x_train) + rng.normal(0, 0.3, (2000, n))
    for d in (1, 9):
        w = np.linalg.lstsq(np.vander(x_train, d + 1, increasing=True), many_y.T, rcond=None)[0]
        preds = (np.vander(x_test, d + 1, increasing=True) @ w).T
        bias2 = np.mean((preds.mean(axis=0) - true_f(x_test)) ** 2)
        print(f"{n:>3} rows, degree {d}: bias² {bias2:.4f}  variance {preds.var(axis=0).mean():.4f}")
```

<details><summary>Check after you try</summary>

| Model | bias²: 30 → 120 rows | variance: 30 → 120 rows |
|---|---|---|
| degree 1 | 0.2719 → 0.2709 (almost the same) | 0.0057 → 0.0015 |
| degree 9 | 0.0000 → 0.0000 | 0.0273 → 0.0072 |

With 4 times more rows, variance falls to about one quarter. **Bias hardly moves.** This is why more data helps high variance and does not cure high bias.
</details>

---

## Lesson 7 — Error analysis by origin (cars)
**Predict:** the lesson's chosen car model with three features (V5) uses horsepower, weight and year. For which `origin` is it worst?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

cars = pd.read_csv("datasets/mpg.csv").dropna(subset=["horsepower"]).reset_index(drop=True)
order = np.random.default_rng(42).permutation(len(cars))
train, val = order[:274], order[274:333]
X, y = cars[["horsepower", "weight", "model_year"]].to_numpy(float), cars["mpg"].to_numpy()
model = make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(2, include_bias=False),
                      LinearRegression()).fit(X[train], y[train])

report = cars.iloc[val][["origin"]].copy()
report["residual"] = y[val] - model.predict(X[val])
report["squared"] = report["residual"] ** 2
table = report.groupby("origin").agg(cars=("residual", "size"), mean_residual=("residual", "mean"),
                                     mse=("squared", "mean"))
table["rmse"] = np.sqrt(table.pop("mse"))
print(table.round(2))
```

<details><summary>Check after you try</summary>

Europe has the largest RMSE (3.13), then Japan (2.80), then the USA (2.52). For Japanese cars the mean residual is −1.54: the model guesses **too high** on average.

Be careful. There are only **11** European and **10** Japanese cars in the validation set. These differences could be chance. You could try `origin` as a new feature (Day 10 teaches encoding), and keep it only if validation error improves in repeated checks.
</details>

---

## Final task — read a learning curve and say what to do next
These numbers are **made for practice**. In every case the target is a validation RMSE of **2.0** or less. A gap above **0.5** counts as large.

| Model | Rows | Training RMSE | Validation RMSE |
|---|---|---|---|
| A | 300 | 3.9 | 4.3 |
| A | 1,000 | 4.0 | 4.2 |
| B | 300 | 0.4 | 6.0 |
| B | 1,000 | 0.9 | 3.1 |
| C | 300 | 1.6 | 2.1 |
| C | 1,000 | 1.7 | 1.9 |

For **each** model write:
1. The diagnosis (high bias, high variance, both, or good fit).
2. Will more rows help? Why?
3. The first thing you would do next.

Then answer: **what two things should you check before you believe any of these curves?** (Think about Day 1.)

Put your answers in [results_log.md](results_log.md). Then check [answers.md](answers.md).
