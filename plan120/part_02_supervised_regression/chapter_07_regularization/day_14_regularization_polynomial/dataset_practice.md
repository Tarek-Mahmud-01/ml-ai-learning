# Day 14 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| diabetes | one patient | built into scikit-learn |
| `taxis.csv` | one New York taxi trip | seaborn example data |
| `mpg.csv` | one car model, 1970–82 | Auto MPG, seaborn example data |
| tiny data | made-up numbers, **made for practice** | typed in the code |

---

## Lesson 1 — Count the new columns (cars)
**Predict:** from `horsepower`, `weight` and `model_year`, how many columns do you get with degree 2? With degree 3?

```python
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

cars = pd.read_csv("datasets/mpg.csv")
three = cars[["horsepower", "weight", "model_year"]].dropna()
for degree in (2, 3):
    names = PolynomialFeatures(degree, include_bias=False).fit(three).get_feature_names_out()
    print(degree, len(names), list(names))
```

<details><summary>Check after you try</summary>

Degree 2 gives **9** columns and degree 3 gives **19**. The names show every power and product, such as `horsepower weight` and `weight^2 model_year`.

Check degree 2 with the formula: 3 originals + 3 squares + 3 pairs = 9.
</details>

---

## Lesson 2 — A leaky column (taxis)
**Predict:** what happens to the duration model if you add the column `fare`? Is it a real improvement?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

t = pd.read_csv("datasets/taxis.csv", parse_dates=["pickup", "dropoff"])
t["minutes"] = (t.dropoff - t.pickup).dt.total_seconds() / 60
order = np.random.default_rng(42).permutation(len(t))
train, val = order[:4503], order[4503:5468]
y = t.minutes.to_numpy()
for cols in (["distance"], ["distance", "fare"]):
    m = LinearRegression().fit(t[cols].iloc[train], y[train])
    error = np.sqrt(np.mean((y[val] - m.predict(t[cols].iloc[val])) ** 2))
    print(cols, "val RMSE", round(float(error), 3))
```

<details><summary>Check after you try</summary>

Validation RMSE "improves" from 6.882 to **6.393**. It is **leakage**, not a real improvement.

The fare is known only **after** the trip, and in a taxi the fare partly depends on the trip itself, including slow traffic. When a new trip starts, you do not have it. In real use the model could not run.
</details>

---

## Lesson 3 — Which day is slowest? (taxis, training rows only)
**Predict:** which weekday has the slowest median minutes per mile?

```python
import numpy as np
import pandas as pd

t = pd.read_csv("datasets/taxis.csv", parse_dates=["pickup", "dropoff"])
t["minutes"] = (t.dropoff - t.pickup).dt.total_seconds() / 60
train = t.iloc[np.random.default_rng(42).permutation(len(t))[:4503]]
train = train[train.distance > 0]
pace = train.minutes / train.distance
table = pace.groupby(train.pickup.dt.day_name()).agg(["count", "median"]).round(2)
print(table.sort_values("median", ascending=False))
```

<details><summary>Check after you try</summary>

**Thursday** has the slowest median pace in this table (6.59 minutes per mile) and **Sunday** the fastest (5.17).

These are training rows from **one month** only. Do not claim that Thursday is slow in every month. A longer period would be needed.
</details>

---

## Lesson 4 — Check the hand table (tiny data)
**Predict:** at λ = 1, the lesson's table says all three penalties give w = 1. Which `alpha` does `Ridge` need for that?

```python
import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, Ridge

x = np.array([[-1.0], [-1.0], [1.0], [1.0]])
y = np.array([-3.0, -1.0, 1.0, 3.0])
print("Ridge(alpha=1):          ", Ridge(alpha=1).fit(x, y).coef_.round(3))
print("Ridge(alpha=4):          ", Ridge(alpha=4).fit(x, y).coef_.round(3))
print("Lasso(alpha=1):          ", Lasso(alpha=1).fit(x, y).coef_.round(3))
print("ElasticNet(1, ρ = 0.5):  ", ElasticNet(alpha=1, l1_ratio=0.5).fit(x, y).coef_.round(3))
for lam in (2, 4):
    print("λ =", lam, " Lasso", Lasso(alpha=lam).fit(x, y).coef_.round(3),
          " ElasticNet", ElasticNet(alpha=lam, l1_ratio=0.5).fit(x, y).coef_.round(3))
```

<details><summary>Check after you try</summary>

| Model | Weight at λ = 1 |
|---|---|
| `Ridge(alpha=1)` | 1.6 |
| `Ridge(alpha=4)` | **1.0** |
| `Lasso(alpha=1)` | 1.0 |
| `ElasticNet(alpha=1, l1_ratio=0.5)` | 1.0 |

`Ridge` needs `alpha = 4`, because its alpha goes with the **sum** of squared errors, and 4 = n × λ. The λ = 2 and λ = 4 lines match the table too: Lasso is 0 from λ = 2, and ElasticNet is 0 at λ = 4.
</details>

---

## Lesson 5 — Widen the grid (cars)
In the lesson, CV chose the smallest λ of the grid (0.001).

**Predict:** if the grid starts at 0.0001, where does CV go?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

cars = pd.read_csv("datasets/mpg.csv").dropna(subset=["horsepower"]).reset_index(drop=True)
X, y = cars[["horsepower", "weight", "model_year"]].to_numpy(float), cars.mpg.to_numpy()
order = np.random.default_rng(42).permutation(len(cars))
train, val = order[:274], order[274:333]
pipe = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), ElasticNet(max_iter=200000))
for low in (-3, -4):
    grid = {"elasticnet__alpha": np.logspace(low, 0, 4 * -low + 1), "elasticnet__l1_ratio": [0.1, 0.5, 0.9, 0.99]}
    s = GridSearchCV(pipe, grid, cv=KFold(5, shuffle=True, random_state=42),
                     scoring="neg_root_mean_squared_error").fit(X[train], y[train])
    val_rmse = np.sqrt(np.mean((y[val] - s.predict(X[val])) ** 2))
    print(f"smallest in grid {10.0 ** low:g}: chosen alpha {s.best_params_['elasticnet__alpha']:g}, "
          f"CV {-s.best_score_:.3f}, val {val_rmse:.3f}")
```

<details><summary>Check after you try</summary>

CV moves to the **new smallest value**, 0.0001. So CV keeps asking for less penalty.

| Grid starts at | Chosen alpha | CV RMSE | val RMSE |
|---|---|---|---|
| 0.001 | 0.001 | 2.849 | 2.521 |
| 0.0001 | 0.0001 | 2.840 | 2.591 |

The CV score is now 2.840, almost the same as with **no penalty** (2.842, lesson section 11). Conclusion: for these 9 columns, a penalty brings no clear gain. The lower validation value 2.521 may be partly luck. Always report the grid you used.
</details>

---

## Lesson 6 — Shrinking weights shrinks predictions (diabetes)
**Predict:** as the Ridge penalty grows, do the predictions spread out more, or less?

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data.to_numpy(), data.target.to_numpy()
order = np.random.default_rng(42).permutation(442)
train, val = order[:309], order[309:375]
print("spread of true values:", round(float(y[val].std()), 1))
for lam in (0.01, 1, 16, 100, 1000, 10000):
    m = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge(alpha=lam))
    p = m.fit(X[train], y[train]).predict(X[val])
    print(f"lambda {lam:>7g}: spread of predictions {p.std():5.1f}")
```

<details><summary>Check after you try</summary>

The predictions spread out **less**: from 79.7 at λ = 0.01 down to 21.3 at λ = 10,000.

At λ = 0.01 the predictions spread even **more** than the true values (74.8): the model is overconfident. At λ = 10,000 they crowd near the mean. A stronger penalty usually trades some of this spread for stability.
</details>

---

## Lesson 7 — Two copies of one column (diabetes)
Give each model **bmi twice** (two identical columns).

**Predict:** how will Ridge, Lasso and ElasticNet share the weight between the two copies?

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.preprocessing import StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
train = np.random.default_rng(42).permutation(442)[:309]
bmi = StandardScaler().fit_transform(data.data[["bmi"]].iloc[train])
twice = np.hstack([bmi, bmi])
y = data.target.to_numpy()[train]
for name, model in [("Ridge", Ridge(alpha=10)), ("Lasso", Lasso(alpha=1)),
                    ("ElasticNet", ElasticNet(alpha=1, l1_ratio=0.5))]:
    print(f"{name:<11}", model.fit(twice, y).coef_.round(2))
```

<details><summary>Check after you try</summary>

| Model | Weight on copy 1 | Weight on copy 2 |
|---|---|---|
| Ridge | 20.91 | 20.91 |
| Lasso | 41.5 | 0 |
| ElasticNet | 16.8 | 16.8 |

- **Ridge** and **ElasticNet** share the weight **equally**: their squared penalty prefers two medium weights to one large one.
- **Lasso** put everything on one copy. With exact copies, many splits have the **same** Lasso cost, and the solver happened to keep the first one. So do not read meaning into **which** column Lasso keeps.
</details>

---

## Final task — "is the new model better?"
Your manager says: **"We made 65 columns and added a penalty. So the diabetes model is better now, yes?"**

Use the numbers of lesson section 10. Write 4 sentences:
1. What improved, compared with what? (numbers)
2. What did **not** improve? (numbers)
3. Is the difference big or small, compared with the spread between CV folds?
4. Which model would you keep, and why?

Then open your coefficient-path picture (`plots/coef_paths.png`) and write one sentence about Ridge and one about Lasso.

Put your answer in [results_log.md](results_log.md).
