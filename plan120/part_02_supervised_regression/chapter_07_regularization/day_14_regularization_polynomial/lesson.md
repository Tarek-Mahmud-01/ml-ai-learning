# Day 14 — Regularization and polynomial features: can a penalty keep a flexible model calm?

[← Day page](README.md)

Day 13: a flexible model can overfit, and its weights can grow huge. Today you **make new features** and then **punish big weights**.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

---

## 1. The idea: a price on big weights

**A story.** A shop lets you add any decoration to a cake, but **each decoration costs money**. You add one only if it makes the cake clearly better. Regularization puts a **price on weights** in the same way.

**Definition:** **Regularization** means adding a **penalty** for big weights to the cost. The model must now fit the data **and** keep its weights small.

| Name | Penalty | What it does to weights |
|---|---|---|
| **Ridge** (L2) | sum of **squared** weights | makes them smaller; usually not exactly 0 |
| **Lasso** (L1) | sum of **absolute** weights | makes them smaller; sets some **exactly to 0** |
| **ElasticNet** | a mix of the two | shrinks, and can set some to 0 |

A weight that is exactly 0 means the model **does not use** that column. So Lasso also does **feature selection**.

**Quick check:** Which of the three can remove a column from the model?

**Interview answer:**
> "Regularization adds a penalty on large weights to the cost. It lowers variance at the price of a little more bias. Ridge shrinks weights, and Lasso can set some of them to exactly zero."

---

## 2. New features: powers and interactions

**Feature creation** means building new input columns from the ones you have.

| Kind | Example | When it helps |
|---|---|---|
| **polynomial** (here: a square) | `a²` | the effect **bends** |
| **interaction** | `a × b` | the effect of `a` **depends on** `b` |

Interaction story: one extra mile takes more minutes in heavy traffic than on an empty road. The effect of **distance** depends on **traffic**.

**By hand:** one row with a = 2 and b = 3. All **degree-2** columns are:

```text
a    b    a²   a×b   b²
2    3    4    6     9
```

A **quadratic** model with two inputs is `ŷ = b0 + w1·a + w2·b + w3·a² + w4·a·b + w5·b²` (`b0` is the intercept). It is still linear in the weights.

**How many columns?** For `p` columns and degree 2: `p` originals + `p` squares + `p × (p − 1) ÷ 2` pairs. With p = 10: 10 + 10 + 45 = **65**.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import PolynomialFeatures

two = PolynomialFeatures(degree=2, include_bias=False)
print(two.fit_transform([[2.0, 3.0]]))
print(two.get_feature_names_out(["a", "b"]))

X = load_diabetes(as_frame=True, scaled=False).data
for degree in (1, 2, 3):
    print("degree", degree, "->", PolynomialFeatures(degree, include_bias=False).fit(X).n_output_features_, "columns")
print("pairs only, degree 2 ->",
      PolynomialFeatures(2, interaction_only=True, include_bias=False).fit(X).n_output_features_)
print("sex has the values", sorted(X.sex.unique().tolist()), "| is sex² = 3·sex − 2?", np.allclose(X.sex ** 2, 3 * X.sex - 2))
```
```output
[[2. 3. 4. 6. 9.]]
['a' 'b' 'a^2' 'a b' 'b^2']
degree 1 -> 10 columns
degree 2 -> 65 columns
degree 3 -> 285 columns
pairs only, degree 2 -> 55
sex has the values [1.0, 2.0] | is sex² = 3·sex − 2? True
```

- The number of columns **explodes**: 10 → 65 → 285. We have only 309 training rows.
- The square of a **two-value** column adds **no new information**: here `sex²` can be calculated from `sex` exactly.
- `include_bias=False` leaves out the column of 1s, because the regression adds its own intercept.

**Quick check:** For p = 4 columns and degree 2, how many columns do you get?

**Interview answer:**
> "Polynomial features let a linear model fit curves. Interaction features let the effect of one input depend on another. The number of columns grows very fast, so I need regularization or careful selection."

---

## 3. Ratios and date-time parts

### Ratios
A **ratio** is one column divided by another, such as price ÷ area. It helps when the **proportion** matters more than the two sizes. In the diabetes data, `s4` is already described as total cholesterol ÷ HDL. Let us add a second ratio, LDL ÷ HDL (`s2 / s3`), and one interaction, `bmi × bp`.

The table shows two scores on the Day 1 split: **CV RMSE** (an average over 5 splits of the training rows; section 10 explains it) and **validation RMSE**.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data, data.target.to_numpy()
order = np.random.default_rng(42).permutation(442)
train, val = order[:309], order[309:375]
cv = KFold(5, shuffle=True, random_state=42)

for name, table in [("10 columns", X),
                    ("+ ldl / hdl", X.assign(ldl_hdl=X.s2 / X.s3)),
                    ("+ bmi x bp", X.assign(bmi_bp=X.bmi * X.bp))]:
    A = table.to_numpy()
    folds = -cross_val_score(LinearRegression(), A[train], y[train], cv=cv, scoring="neg_root_mean_squared_error")
    p = LinearRegression().fit(A[train], y[train]).predict(A[val])
    print(f"{name:<12} CV {folds.mean():.3f} (spread {folds.std():.1f})  val {np.sqrt(np.mean((y[val] - p) ** 2)):.3f}")
```
```output
10 columns   CV 56.232 (spread 6.3)  val 48.528
+ ldl / hdl  CV 56.473 (spread 6.4)  val 48.517
+ bmi x bp   CV 55.895 (spread 6.2)  val 47.569
```

- The new ratio **did not help**: CV got a little worse and validation stayed the same.
- `bmi × bp` helped a little. The gain is tiny compared with the spread between folds, so it is not strong evidence.

**Careful with ratios:** check for **division by zero**, and use only columns that are known at prediction time.

### Date-time parts
A linear model cannot use a date written as text, such as `2019-03-23 20:21:09`. Pull out the parts: **month**, **weekday** (0 = Monday), **hour**, or a flag such as **weekend**.

**Data:** New York taxi trips (6,433 rows). **Target:** the trip's duration in **minutes**. **Known when the trip starts:** the pickup time and the distance (we assume the planned route distance is known). We must **not** use `fare`, `tip`, `total` or the drop-off time: they are known only **after** the trip, so they would be **leakage**.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

t = pd.read_csv("datasets/taxis.csv", parse_dates=["pickup", "dropoff"])
t["minutes"] = (t.dropoff - t.pickup).dt.total_seconds() / 60
month, weekday, hour = t.pickup.dt.month, t.pickup.dt.dayofweek, t.pickup.dt.hour
order = np.random.default_rng(42).permutation(len(t))
train, val = order[:4503], order[4503:5468]               # the last 965 rows are the test set
y = t.minutes.to_numpy()

print("months in the data:", month.value_counts().to_dict())
pace = (t.minutes / t.distance)[train][t.distance[train] > 0]      # TRAINING rows only
print("median minutes per mile by hour:", pace.groupby(hour).median().loc[[3, 6, 8, 11, 16, 18, 21]].round(1).to_dict())
print("lowest median pace from 8:00 to 18:59:", round(pace.groupby(hour).median().loc[8:18].min(), 2))
print("working day / weekend:", pace.groupby(weekday >= 5).median().round(1).tolist())

def run(name, table):
    m = LinearRegression().fit(table.iloc[train], y[train])
    print(f"{name:<30} columns {table.shape[1]:>2}  val RMSE {np.sqrt(np.mean((y[val] - m.predict(table.iloc[val])) ** 2)):.3f}")

print(f"mean baseline                  columns  0  val RMSE {np.sqrt(np.mean((y[val] - y[train].mean()) ** 2)):.3f}")
D = t[["distance"]]
run("distance", D)
run("+ month", D.assign(month=month))
run("+ hour, weekday as numbers", D.assign(hour=hour, weekday=weekday))
hours = pd.get_dummies(hour, prefix="hour", drop_first=True, dtype=float)
days = pd.get_dummies(weekday, prefix="day", drop_first=True, dtype=float)
onehot = pd.concat([D, hours, days], axis=1)
run("+ hour, weekday one-hot", onehot)
turn = 2 * np.pi * hour / 24
run("+ hour sin and cos, weekend", D.assign(sin=np.sin(turn), cos=np.cos(turn), weekend=(weekday >= 5).astype(float)))
squared = onehot.assign(distance_sq=t.distance ** 2)
run("+ one-hot, distance squared", squared)
busy = ((weekday < 5) & hour.between(8, 18)).astype(float)         # chosen from the training pace
run("+ distance x busy hours", squared.assign(distance_x_busy=t.distance * busy))
```
```output
months in the data: {3: 6432, 2: 1}
median minutes per mile by hour: {3: 4.2, 6: 4.1, 8: 6.5, 11: 7.1, 16: 6.9, 18: 6.5, 21: 5.3}
lowest median pace from 8:00 to 18:59: 6.53
working day / weekend: [6.3, 5.4]
mean baseline                  columns  0  val RMSE 11.603
distance                       columns  1  val RMSE 6.882
+ month                        columns  2  val RMSE 6.882
+ hour, weekday as numbers     columns  3  val RMSE 6.887
+ hour, weekday one-hot        columns 30  val RMSE 6.633
+ hour sin and cos, weekend    columns  4  val RMSE 6.652
+ one-hot, distance squared    columns 31  val RMSE 6.113
+ distance x busy hours        columns 32  val RMSE 6.021
```

![Minutes per mile for each pickup hour, training rows](plots/taxi_pace.png)

| What happened | Why |
|---|---|
| `month` did nothing | almost every trip is from **March**. One month cannot teach month effects |
| hour and weekday **as numbers** did nothing | traffic does not rise steadily from hour 0 to 23 |
| **one-hot** columns helped (one column per hour and day; Day 10) | each hour gets its own value |
| **sin and cos** of the hour gave a similar gain with far fewer columns | they put hour 23 next to hour 0, like a clock |
| **distance squared** helped a lot | minutes do not grow in a straight line with distance |
| **distance × busy hours** helped too | each mile is slower in busy hours: an **interaction** |

The rule "busy = a working day, 8:00 to 18:59" comes from the **training** rows: each of those hours has a median pace of at least 6.5 minutes per mile, and working days are slower than weekends. We did not use validation or test rows to invent it.

**Quick check:** Why would the column `total` (the money paid) be leakage here?

**Interview answer:**
> "I turn a timestamp into parts such as hour, weekday and month. A linear model needs one-hot or sine and cosine columns for repeating patterns. I only keep parts that vary in the data and that are known at prediction time."

---

## 4. New maths: the L1 and L2 norms

A **norm** measures the **size** of a list of numbers. Day 7 used one: the length of a vector.

| Name | Symbol | Formula | For w = [3, −4, 0] |
|---|---|---|---|
| **L1 norm** | ‖w‖₁ | Σ\|w\| | 3 + 4 + 0 = **7** |
| **L2 norm** | ‖w‖₂ | √Σw² | √(9 + 16 + 0) = **5** |
| L2 norm squared | ‖w‖₂² | Σw² | **25** |

`|w|` means "w without its sign". `Σ` means "add them all".

### The costs
`J = (1/2n) Σ(ŷ − y)²` is the cost of Day 5.

```text
Ridge:       J + λ Σw²
Lasso:       J + λ Σ|w|
ElasticNet:  J + λ ( ρ Σ|w|  +  (1 − ρ) Σw² / 2 )
```

| Symbol | Meaning |
|---|---|
| `λ` ("lambda") | the **strength** of the penalty, 0 or more. 0 = no penalty |
| `ρ` ("rho") | the **mix**, from 0 to 1. ρ = 1 is Lasso. ρ = 0 is a Ridge penalty |
| `Σw²`, `Σ\|w\|` | squared L2 norm and L1 norm of the weights |

**The intercept is not penalized.** It only sets the general level. Punishing it would pull every prediction toward 0.

### Careful: the same number λ can mean different strengths
The three lines above show the idea. Libraries scale the two parts of the cost differently. For example, scikit-learn's `Ridge` does **not** use J; it uses the sum of squared errors:

| Where | What it minimizes | scikit-learn names |
|---|---|---|
| the Ridge closed form; `Ridge` | **sum** of squared errors + λ Σw² | `alpha` = λ |
| `Lasso` | **J** + λ Σ\|w\| | `alpha` = λ |
| `ElasticNet` | **J** + the ElasticNet penalty above | `alpha` = λ, `l1_ratio` = ρ |

So `Ridge(alpha=a)` is the same model as the ElasticNet cost with **ρ = 0 and λ = a ÷ n**. Never copy a λ value from one model to another without checking.

**Quick check:** For w = [1, −2, 2], what are the L1 and L2 norms?

**Interview answer:**
> "L1 is the sum of absolute values and L2 is the square root of the sum of squares. Lasso penalizes the L1 norm. Ridge penalizes the squared L2 norm. The intercept is normally not penalized."

---

## 5. By hand: one weight, and why Lasso gives zeros

**Tiny practice numbers**, with one input and no intercept needed:

```text
x = −1, −1,  1,  1        y = −3, −1,  1,  3
```

The mean of x is 0 and the mean of x² is 1. Least squares gives w = (1/n)Σxy = (3 + 1 + 1 + 3) ÷ 4 = **2**.

The cost (expand the four squares and you get this):
```text
J(w) = 0.5 (w − 2)² + 0.5          slope of J:  w − 2
```

To find the best w with a penalty, set **slope of J + slope of penalty = 0**. (Here all three use the ElasticNet form, so the scales match.)

```text
Ridge       (ρ = 0):    (w − 2) + λw = 0                 →  w = 2 ÷ (1 + λ)
Lasso       (ρ = 1):    (w − 2) + λ = 0   (for w > 0)    →  w = 2 − λ,  but never below 0
ElasticNet  (ρ = 0.5):  (w − 2) + 0.5λ + 0.5λw = 0       →  w = (2 − 0.5λ) ÷ (1 + 0.5λ),  never below 0
```

| λ | Ridge | Lasso | ElasticNet |
|---|---|---|---|
| 0 | 2 | 2 | 2 |
| 0.5 | 1.333 | 1.5 | 1.4 |
| 1 | 1 | 1 | 1 |
| 2 | 0.667 | **0** | 0.5 |
| 4 | 0.4 | **0** | **0** |

![One weight against lambda for the three penalties](plots/penalty_one_weight.png)

### Why L1 gives zeros
Stand at w = 0. Two forces act on the weight.

| | Pull **away** from 0 (the data) | Pull **back** to 0 (the penalty) |
|---|---|---|
| Lasso | size of the slope of J = **2** | **λ**, the same force even very close to 0 |
| Ridge | **2** | λ × w, which is **0 at w = 0** |

- **Lasso:** if λ ≥ 2, the data cannot beat the penalty, so w stays **exactly 0**.
- **Ridge:** at w = 0 the penalty does not pull at all, so any data pull moves w away from 0. The weight gets small, but not 0 here.

This "pull the number toward 0 by t, and stop at 0" step has a name. It is the **soft-threshold**:

```text
S(z, t) = sign(z) × max(|z| − t, 0)           S(2, 0.5) = 1.5     S(−2, 0.5) = −1.5     S(0.3, 0.5) = 0
```

**The picture version** (two weights): each penalty keeps the weights inside a shape.

```text
      L1: |w1| + |w2| ≤ t               L2: w1² + w2² ≤ t
             w2                                w2
             /\                               .--.
            /  \                            /      \
      -----<    >----- w1             -----|        |----- w1
            \  /                            \      /
             \/                               '--'
        corners sit on the axes            round: no corners
```

The best point inside the shape is often **at a corner** of the diamond. At a corner, one weight is exactly 0.

**Quick check:** In the tiny example, what is the Lasso weight when λ = 3?

**Interview answer:**
> "The L1 penalty pulls each weight toward zero with a constant force, even when the weight is tiny. If the data's pull is weaker than that force, the weight becomes exactly zero. The L2 pull fades to nothing near zero, so Ridge shrinks but usually does not reach zero."

---

## 6. Ridge from scratch

Ridge has a direct answer, like the normal equation of Day 7:

```text
w = (XᵀX + λI)⁻¹ Xᵀy
```

| Symbol | Meaning |
|---|---|
| `X` | the table of inputs (rows × columns) |
| `Xᵀ` | the transpose of X |
| `I` | the **identity matrix**: 1 on the diagonal, 0 elsewhere |
| `⁻¹` | the inverse (in code, use `np.linalg.solve` instead) |

It comes from setting the slope of `‖y − Xw‖² + λ‖w‖²` to zero. So here λ goes with the **sum** of squared errors. **By hand** for the tiny data: XᵀX = Σx² = 4 and Xᵀy = Σxy = 8, so w = 8 ÷ (4 + λ). With λ = 4 we get **1**. This matches the "Ridge, λ = 1" row above, because 4 = n × 1.

**Steps:** (1) subtract the column means from X and the mean from y; (2) solve `(XᵀX + λI) w = Xᵀy`; (3) intercept = ȳ − (column means)·w. Step 1 keeps the intercept **out of** the penalty.

A bonus: for λ > 0, `XᵀX + λI` can always be inverted, even when two columns are exact copies.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data.to_numpy(), data.target.to_numpy()
train = np.random.default_rng(42).permutation(442)[:309]
A = StandardScaler().fit_transform(PolynomialFeatures(2, include_bias=False).fit_transform(X[train]))
lam = 10.0

centre = A.mean(axis=0)
Ac, yc = A - centre, y[train] - y[train].mean()
w = np.linalg.solve(Ac.T @ Ac + lam * np.eye(A.shape[1]), Ac.T @ yc)
b = y[train].mean() - centre @ w

library = Ridge(alpha=lam).fit(A, y[train])
print("columns:", A.shape[1])
print("largest weight difference:", f"{np.abs(w - library.coef_).max():.1e}")
print("intercepts:", round(b, 4), round(library.intercept_, 4))
print("same weights:", np.allclose(w, library.coef_))
```
```output
columns: 65
largest weight difference: 4.9e-13
intercepts: 153.1003 153.1003
same weights: True
```

**When Ridge is a good choice:** many columns that each carry a little information, or columns that move together (Day 3's multicollinearity). **Not** when you need the model to drop columns.

**Quick check:** What happens to the Ridge weights when λ becomes enormous?

**Interview answer:**
> "Ridge has a closed form: X transpose X plus lambda times the identity, inverted, times X transpose y. Adding lambda to the diagonal makes the system stable, even with collinear features."

---

## 7. Lasso and ElasticNet from scratch

Lasso has **no** direct formula in general. A common method is **coordinate descent**: change **one weight at a time**, while the others stand still. Each change is the one-weight answer of section 5.

For **standardized** columns (mean 0 and mean of x² = 1, as `StandardScaler` makes them):

| Step | Calculation |
|---|---|
| 1 | start with all weights 0; intercept = mean of y |
| 2 | for column j: `r` = errors left when column j is **taken out** of the model |
| 3 | `z = (1/n) Σ x_j · r` (the pull of the data) |
| 4 | `w_j = S(z, λρ) ÷ (1 + λ(1 − ρ))` |
| 5 | repeat over all columns many times, until the weights stop changing |

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.preprocessing import StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
train = np.random.default_rng(42).permutation(442)[:309]
A = StandardScaler().fit_transform(data.data.to_numpy()[train])
y = data.target.to_numpy()[train]

def coordinate_descent(A, y, lam, rho, passes=3000):
    w, left = np.zeros(A.shape[1]), y - y.mean()
    for _ in range(passes):
        for j in range(A.shape[1]):
            left = left + A[:, j] * w[j]                      # take column j out
            z = A[:, j] @ left / len(y)
            w[j] = np.sign(z) * max(abs(z) - lam * rho, 0) / (1 + lam * (1 - rho))
            left = left - A[:, j] * w[j]                      # put it back
    return w

lasso = coordinate_descent(A, y, lam=2.0, rho=1.0)
mix = coordinate_descent(A, y, lam=1.0, rho=0.5)
ridge = coordinate_descent(A, y, lam=0.1, rho=0.0)
print("Lasso weights:     ", dict(zip(data.feature_names, lasso.round(2).tolist())))
print("equals Lasso:      ", np.allclose(lasso, Lasso(alpha=2.0, tol=1e-12, max_iter=100000).fit(A, y).coef_))
print("equals ElasticNet: ", np.allclose(mix, ElasticNet(alpha=1.0, l1_ratio=0.5, tol=1e-12, max_iter=100000).fit(A, y).coef_))
print("rho 0 equals Ridge(alpha = n x lam):", np.allclose(ridge, Ridge(alpha=len(y) * 0.1).fit(A, y).coef_))
```
```output
Lasso weights:      {'age': 0.0, 'sex': -5.75, 'bmi': 23.66, 'bp': 13.27, 's1': -2.45, 's2': -0.0, 's3': -9.47, 's4': 0.0, 's5': 22.49, 's6': 2.22}
equals Lasso:       True
equals ElasticNet:  True
rho 0 equals Ridge(alpha = n x lam): True
```

Some Lasso weights are **exactly** 0. (Python prints `-0.0` for `s2`. That is also exactly 0.) The last line checks the scale rule of section 4.

| Choose | When | Careful |
|---|---|---|
| **Lasso** | you expect that only some columns matter, and you want a short model | with very similar columns it may keep one and drop the others, and which one can change with the data |
| **ElasticNet** | many related columns, and you still want some zeros | two settings to tune |

A weight of 0 does **not** prove that a column has no link with the target. Its information may be carried by other columns.

**Quick check:** In step 4, what happens to `w_j` if |z| is smaller than λρ?

**Interview answer:**
> "Coordinate descent updates one weight at a time using the soft-threshold rule and repeats until convergence. ElasticNet adds an L2 part, which helps when features are strongly correlated."

---

## 8. Scale before you penalize

The penalty looks at the **size of a weight**. But the size of a weight depends on the **unit** of its column. Write a column in a unit 1,000 times bigger: its numbers are 1,000 times smaller, so its weight must be 1,000 times **bigger**, and the penalty hits it much harder.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
y = data.target.to_numpy()
order = np.random.default_rng(42).permutation(442)
train, val = order[:309], order[309:375]

print("               ------ Ridge, no scaling -----   StandardScaler + Ridge")
print("unit of bmi    val RMSE   effect of 1 std of bmi        val RMSE")
for label, factor in [("original", 1.0), ("bmi / 1000", 0.001), ("bmi x 1000", 1000.0)]:
    X = data.data.assign(bmi=data.data.bmi * factor).to_numpy()
    raw = Ridge(alpha=10.0).fit(X[train], y[train])
    scaled = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X[train], y[train])
    a, b = (np.sqrt(np.mean((y[val] - m.predict(X[val])) ** 2)) for m in (raw, scaled))
    effect = raw.coef_[2] * X[train, 2].std()            # bmi is column 2
    print(f"{label:<12}{a:>11.3f}{effect:>25.2f}{b:>16.3f}")
```
```output
               ------ Ridge, no scaling -----   StandardScaler + Ridge
unit of bmi    val RMSE   effect of 1 std of bmi        val RMSE
original         49.290                    25.11          48.771
bmi / 1000       52.961                     0.01          48.771
bmi x 1000       49.294                    25.17          48.771
```

"Effect of 1 std" = how much the prediction moves when bmi goes up by one standard deviation.

Without scaling, **only changing a unit changed the model**. With `bmi / 1000` the penalty almost removed bmi, and the error rose clearly. With scaling, all three are identical.

**Rule:** put a scaler **before** Ridge, Lasso and ElasticNet, and fit it on training rows only. Make the polynomial columns **first**, then scale them: a square has a very different size from its column. (Day 11 teaches scalers.) If all columns already share a meaningful unit, you may choose not to scale, but decide it on purpose.

**Quick check:** Does plain least squares (λ = 0) give different predictions when you change a unit?

**Interview answer:**
> "The penalty depends on the size of the coefficients, and that depends on the units of the features. So I standardize first. Otherwise features are penalized unequally just because of their units."

---

## 9. The λ path and the U-shaped curve

A **coefficient path** shows how each weight changes as λ grows. The code uses the 65 degree-2 diabetes columns.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data.to_numpy(), data.target.to_numpy()
order = np.random.default_rng(42).permutation(442)
train, val = order[:309], order[309:375]

def rmse(model, rows):
    return np.sqrt(np.mean((y[rows] - model.predict(X[rows])) ** 2))

for make, lambdas in [(Ridge, [0.01, 0.1, 1, 10, 100, 1000, 10000]),
                      (Lasso, [0.1, 0.3, 1, 3, 10, 30, 50])]:
    print(f"{make.__name__:<8}lambda   sum |w|  weights = 0   train     val")
    for lam in lambdas:
        penalized = make(alpha=lam) if make is Ridge else make(alpha=lam, max_iter=100000)
        m = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), penalized)
        w = m.fit(X[train], y[train])[-1].coef_
        print(f"{lam:>14g}  {np.abs(w).sum():>8.1f}  {int((w == 0).sum()):>11}  {rmse(m, train):>6.2f}  {rmse(m, val):>6.2f}")
```
```output
Ridge   lambda   sum |w|  weights = 0   train     val
          0.01    3672.0            0   48.56   65.75
           0.1    2472.7            0   48.77   61.61
             1    1170.5            0   50.20   54.23
            10     331.6            0   52.91   49.17
           100     113.3            0   54.54   48.59
          1000      73.7            0   56.73   50.52
         10000      27.5            0   66.62   62.85
Lasso   lambda   sum |w|  weights = 0   train     val
           0.1     999.4           32   50.14   53.73
           0.3     327.1           45   52.34   49.24
             1      73.1           55   54.57   48.45
             3      65.5           55   54.86   48.61
            10      45.6           59   57.04   51.23
            30      20.2           63   65.13   60.68
            50       0.0           65   76.52   75.30
```

![Weights against lambda for Ridge and Lasso](plots/coef_paths.png)

| | Ridge | Lasso |
|---|---|---|
| total size of weights as λ grows | **shrinks** | **shrinks** |
| weights exactly 0 | **none** at any λ shown | more and more; **all 65** at λ = 50 |
| training RMSE | rises | rises |

The two λ axes are **not comparable** (section 4).

### Two surprises in the picture

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
train = np.random.default_rng(42).permutation(442)[:309]
maker = PolynomialFeatures(2, include_bias=False)
A = StandardScaler().fit_transform(maker.fit_transform(data.data.iloc[train]))
y = data.target.to_numpy()[train]
names = list(maker.get_feature_names_out())
bmi = names.index("bmi")

for lam in (1, 100):
    print(f"Ridge, lambda {lam:>3}: weight of bmi = {Ridge(alpha=lam).fit(A, y).coef_[bmi]:7.2f}")
for lam in (1, 10):
    w = Lasso(alpha=lam, max_iter=100000).fit(A, y).coef_
    print(f"Lasso, lambda {lam:>3}: bmi = {w[bmi]:.1f}, bmi x bp = {w[names.index('bmi bp')]:.1f}, "
          f"bmi x s5 = {w[names.index('bmi s5')]:.1f}")
r = np.corrcoef(A.T)[bmi]
print("correlation of bmi with bmi²:", r[names.index("bmi^2")].round(3),
      "| with bmi x s5:", r[names.index("bmi s5")].round(3))
```
```output
Ridge, lambda   1: weight of bmi =  -25.24
Ridge, lambda 100: weight of bmi =    3.73
Lasso, lambda   1: bmi = 0.0, bmi x bp = 26.3, bmi x s5 = 10.7
Lasso, lambda  10: bmi = 0.0, bmi x bp = 5.3, bmi x s5 = 28.0
correlation of bmi with bmi²: 0.994 | with bmi x s5: 0.897
```

- With Ridge, the **total** size of the weights shrinks, but **one** weight can grow or even change **sign**.
- Lasso sets `bmi` to 0, although of the 10 original columns it is the one most related to the target (Day 3: r = 0.555). `bmi` is very close to other columns, and Lasso put the weight on pair columns instead. **A zero does not mean "no link".**

![Training and validation RMSE against lambda](plots/rmse_vs_lambda.png)

The validation error makes a **U shape**:

| λ | What happens |
|---|---|
| too small | almost no penalty: **overfitting** (Ridge at 0.01: train 48.56, val 65.75) |
| in the middle | the lowest validation error |
| too big | weights are crushed: **underfitting**. With every Lasso weight at 0, the model predicts the training mean: val **75.30**, exactly the Day 1 baseline |

**A temptation:** Lasso at λ = 1 has validation 48.45, a little below plain linear regression (48.53, section 10), and the picture dips to about 48.1 for some λ values. Do not hunt for the nicest number on the validation rows and then report that same number. The next section chooses λ with training rows only. Gains this small on 66 patients are also not convincing.

**Quick check:** On which side of the U is a model with training RMSE 66 and validation RMSE 63?

**Interview answer:**
> "As lambda grows, training error rises. Validation error usually first falls and then rises, a U shape. Too little penalty overfits and too much underfits."

---

## 10. Choosing λ, and the improve ladder

λ is a **hyper-parameter**: you choose it; the model does not learn it from the training cost. Never choose it on **test** rows.

| Way | How |
|---|---|
| validation set | try many λ values; keep the lowest validation RMSE |
| **cross-validation (CV)** | cut the **training** rows into 5 parts. Train on 4 parts and score on the 5th. Do this 5 times and take the average. **Day 40** teaches CV fully |

CV uses every training row for scoring once, so it depends less on one lucky split.

- `GridSearchCV` tries every value of a grid with CV, on the **whole pipeline**.
- `RidgeCV`, `LassoCV` and `ElasticNetCV` are models that choose λ by themselves.

**A hidden trap:** in `StandardScaler → LassoCV`, the scaler is fitted on **all** training rows **before** LassoCV makes its folds. So each fold's scoring rows helped to set the scale: a small leak inside CV. `GridSearchCV` around the whole pipeline fits the scaler again inside each fold, which is cleaner (Day 15).

Now the ladder. CV chooses λ using training rows only. Validation compares the versions.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, ElasticNetCV, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data.to_numpy(), data.target.to_numpy()
order = np.random.default_rng(42).permutation(442)
train, val = order[:309], order[309:375]
cv = KFold(5, shuffle=True, random_state=42)
alphas = np.logspace(-1, 2, 31)                      # 0.1 to 100, equal steps on a log scale
mixes = [0.1, 0.5, 0.9, 0.99]

def poly(model):
    return make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), model)

print(f"V0 mean baseline        val {np.sqrt(np.mean((y[val] - y[train].mean()) ** 2)):.3f}")
for name, pipe, grid in [
        ("V1 linear OLS", make_pipeline(StandardScaler(), LinearRegression()), {}),
        ("V2 poly OLS", poly(LinearRegression()), {}),
        ("V3 poly + Ridge", poly(Ridge()), {"ridge__alpha": np.logspace(-1, 4, 51)}),
        ("V4 poly + ElasticNet", poly(ElasticNet(max_iter=100000)),
         {"elasticnet__alpha": alphas, "elasticnet__l1_ratio": mixes})]:
    s = GridSearchCV(pipe, grid, cv=cv, scoring="neg_root_mean_squared_error").fit(X[train], y[train])
    spread = s.cv_results_["std_test_score"][s.best_index_]
    chosen = {k.split("__")[1]: round(float(v), 3) for k, v in s.best_params_.items()}
    weights = s.best_estimator_[-1].coef_
    print(f"{name:<23} val {np.sqrt(np.mean((y[val] - s.predict(X[val])) ** 2)):.3f}  "
          f"CV {-s.best_score_:.3f} (spread {spread:.1f})  used {int((weights != 0).sum())}  {chosen}")

print("\nthe built-in CV models choose:")
r = poly(RidgeCV(alphas=np.logspace(-1, 4, 51), cv=cv, scoring="neg_root_mean_squared_error")).fit(X[train], y[train])
l = poly(LassoCV(alphas=alphas, cv=cv, max_iter=100000)).fit(X[train], y[train])
e = poly(ElasticNetCV(alphas=alphas, l1_ratio=mixes, cv=cv, max_iter=100000)).fit(X[train], y[train])
print("RidgeCV      alpha", round(float(r[-1].alpha_), 3))
print("LassoCV      alpha", round(float(l[-1].alpha_), 3))
print("ElasticNetCV alpha", round(float(e[-1].alpha_), 3), "l1_ratio", e[-1].l1_ratio_)
```
```output
V0 mean baseline        val 75.299
V1 linear OLS           val 48.528  CV 56.232 (spread 6.3)  used 10  {}
V2 poly OLS             val 69.036  CV 70.556 (spread 11.3)  used 65  {}
V3 poly + Ridge         val 48.851  CV 55.933 (spread 6.4)  used 65  {'alpha': 15.849}
V4 poly + ElasticNet    val 49.022  CV 55.848 (spread 6.1)  used 23  {'alpha': 0.251, 'l1_ratio': 0.99}

the built-in CV models choose:
RidgeCV      alpha 15.849
LassoCV      alpha 0.316
ElasticNetCV alpha 0.251 l1_ratio 0.99
```

(`used` is the number of weights that are not 0.)

| Step | Result |
|---|---|
| V1 → V2 | 65 columns without a penalty: **much worse**. Overfitting |
| V2 → V3 | Ridge **repairs** the overfitting |
| V3 → V4 | ElasticNet is about the same as Ridge, and uses only 23 columns |
| V4 against **V1** | CV is better by only 0.38, and validation is **worse** by 0.49. The spread between folds is about 6 |

**A fairer check** compares two models **fold by fold**, because both use the same 5 folds. The spread of about 6 shows how much one model's score changes from fold to fold. It does not show how sure we are about the **difference** between two models. Fold by fold, ElasticNet has a lower error than V1 in 4 folds and a higher error in 1. No fold differs by more than about 1.1 RMSE, and the average gain is only 0.38. That is too small to matter here.

**The honest answer for this data:** poly + ElasticNet clearly beats the **unpenalized polynomial** model. It does **not** beat the plain straight-line model. The differences between V1, V3 and V4 are too small to matter. **For diabetes we would keep V1**, the simplest. The penalty can **protect** you from extra columns. It cannot **create** information that those columns do not have.

(`RidgeCV` and `ElasticNetCV` chose the same settings as the grid search here. The small scaling leak did not change the choice this time. That does not make the leak correct in general.)

**Quick check:** Why is it wrong to pick the λ that gives the best **test** score?

**Interview answer:**
> "I choose lambda by cross-validation on the training data, over a grid on a log scale. I put all preprocessing inside the pipeline so that it is refitted in each fold. The test set is only for the final check."

---

## 11. A case where the new features pay off: cars

The **Auto MPG** data: predict `mpg` (miles per gallon) from `horsepower`, `weight` and `model_year`. 392 rows after dropping 6 with no horsepower. Split with seed 42: 274 training, 59 validation; the other 59 rows are the test set and stay unused.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

cars = pd.read_csv("datasets/mpg.csv").dropna(subset=["horsepower"]).reset_index(drop=True)
X, y = cars[["horsepower", "weight", "model_year"]].to_numpy(float), cars.mpg.to_numpy()
order = np.random.default_rng(42).permutation(len(cars))
train, val, dev = order[:274], order[274:333], order[:333]

def rmse(model, rows):
    return np.sqrt(np.mean((y[rows] - model.predict(X[rows])) ** 2))

def poly(model):
    return make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(), model)

linear = make_pipeline(StandardScaler(), LinearRegression())
enet_grid = {"elasticnet__alpha": np.logspace(-3, 0, 13), "elasticnet__l1_ratio": [0.1, 0.5, 0.9, 0.99]}
for name, pipe, grid in [("linear OLS", linear, {}), ("poly OLS", poly(LinearRegression()), {}),
                         ("poly + Ridge", poly(Ridge()), {"ridge__alpha": np.logspace(-3, 2, 21)}),
                         ("poly + ElasticNet", poly(ElasticNet(max_iter=200000)), enet_grid)]:
    s = GridSearchCV(pipe, grid, cv=KFold(5, shuffle=True, random_state=42),
                     scoring="neg_root_mean_squared_error").fit(X[train], y[train])
    chosen = {k.split("__")[1]: round(float(v), 4) for k, v in s.best_params_.items()}
    print(f"{name:<18} CV {-s.best_score_:.3f}  val {rmse(s, val):.3f}  {chosen}")

models = [linear, poly(LinearRegression()), poly(ElasticNet(alpha=0.001, l1_ratio=0.99, max_iter=200000))]
repeats = []
for seed in range(100):
    mixed = np.random.default_rng(seed).permutation(dev)             # no test rows
    repeats.append([rmse(m.fit(X[mixed[:274]], y[mixed[:274]]), mixed[274:]) for m in models])
repeats = np.array(repeats)
print("\n100 splits, median val RMSE (linear, poly OLS, poly + ElasticNet):", np.median(repeats, axis=0).round(3))
print("ElasticNet beats linear in", int((repeats[:, 2] < repeats[:, 0]).sum()), "of 100 splits")
print("ElasticNet beats poly OLS in", int((repeats[:, 2] < repeats[:, 1]).sum()), "of 100 splits")
```
```output
linear OLS         CV 3.411  val 3.075  {}
poly OLS           CV 2.842  val 2.692  {}
poly + Ridge       CV 2.839  val 2.644  {'alpha': 0.0056}
poly + ElasticNet  CV 2.849  val 2.521  {'alpha': 0.001, 'l1_ratio': 0.99}

100 splits, median val RMSE (linear, poly OLS, poly + ElasticNet): [3.449 2.878 2.878]
ElasticNet beats linear in 99 of 100 splits
ElasticNet beats poly OLS in 51 of 100 splits
```

- Poly + ElasticNet **beats the plain straight-line model**: 2.521 against 3.075 on validation, and in 99 of 100 splits.
- Against **unpenalized** polynomial features it is a coin flip: 51 of 100, with the same median. The gain comes from the **new features**. With only 9 columns and 274 rows there was little overfitting to repair.
- CV chose the **smallest** λ in the ElasticNet grid. When the best value is at the **edge** of a grid, widen the grid and look again. [Dataset practice](dataset_practice.md), lesson 5, does that.
- The 100-split check used settings chosen on one training set, so it is slightly kind to ElasticNet.

| Situation | What the penalty did |
|---|---|
| diabetes, 65 columns, 309 rows | **rescued** an overfitting model, but did not beat the straight line |
| cars, 9 columns, 274 rows | made almost no difference; the **features** did the work |

**Quick check:** What should you do when CV picks the smallest λ in your grid?

**Interview answer:**
> "Regularization matters most when there are many features compared with the rows, or when features are strongly related. With few useful features and enough data, the best penalty can be close to zero."

---

## 12. Error analysis: whom does the diabetes model miss?

Group the validation patients by their **true** value. A residual is actual − predicted.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data.to_numpy(), data.target.to_numpy()
order = np.random.default_rng(42).permutation(442)
train, val = order[:309], order[309:375]

linear = make_pipeline(StandardScaler(), LinearRegression()).fit(X[train], y[train])
enet = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                     ElasticNet(alpha=10 ** -0.6, l1_ratio=0.99, max_iter=100000)).fit(X[train], y[train])   # V4
report = pd.DataFrame({"true": y[val], "linear": y[val] - linear.predict(X[val]), "V4": y[val] - enet.predict(X[val])})
group = pd.cut(report.true, [0, 90, 180, 350], labels=["low: up to 90", "middle: 91-180", "high: above 180"])
table = report.groupby(group, observed=True)[["linear", "V4"]].mean().round(1)
table.insert(0, "patients", report.groupby(group, observed=True).size())
print(table)
print("\nspread (std) of true values:", round(float(y[val].std()), 1))
print("spread of V4 predictions:   ", round(float(enet.predict(X[val]).std()), 1))
```
```output
                 patients  linear    V4
true
low: up to 90          24   -39.6 -38.9
middle: 91-180         22    -1.9  -3.4
high: above 180        20    34.1  31.9

spread (std) of true values: 74.8
spread of V4 predictions:    64.9
```

- Both models guess **too high** for low patients and **too low** for high patients.
- The predictions are **less spread out** than the true values. This **pull toward the middle** is normal when the inputs explain only part of the target.
- A bigger penalty pulls predictions even more toward the mean ([dataset practice](dataset_practice.md), lesson 6). So regularization is **not** the cure for this error. The model needs **more informative inputs**.

Looking at errors by the **true** value is useful for diagnosis. At prediction time you do not know the true value, so you cannot use this group as a feature.

**Quick check:** A manager asks why the model never predicts very high values. What do you say?

**Interview answer:**
> "I check errors by group. Some pull toward the mean at both ends is normal. If it stays large even with a well-chosen penalty, the features probably do not carry enough information, and tuning the penalty will not fix that."

---

## 13. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `PolynomialFeatures` | powers and products | curves and interactions | column count explodes; scale **after** it |
| `Ridge` | L2 penalty, direct solution | a good first penalized model | `alpha` goes with the **sum** of squared errors |
| `Lasso` | L1 penalty, coordinate descent | you want zeros | increase `max_iter` if it warns about convergence |
| `ElasticNet` | the mix | related features and zeros | `l1_ratio` is ρ; for ρ = 0 use `Ridge` |
| `RidgeCV`, `LassoCV`, `ElasticNetCV` | choose λ by CV | quick tuning | steps before them are not refitted per fold; `RidgeCV` uses leave-one-out when `cv` is not given |
| `GridSearchCV` | CV over a grid, whole pipeline | clean tuning | name settings as `step__setting` |
| `StandardScaler` | mean 0, std 1 | before penalties | fit on training rows only (Day 11) |
| `pd.to_datetime`, `.dt.hour`, `.dt.dayofweek` | date-time parts | timestamps | check the time zone and the range of dates |
| `pd.get_dummies` | one-hot columns | quick tables | in a pipeline use `OneHotEncoder` (Day 10, Day 15) |

---

## 14. The workflow and day summary

```text
1. Start with the simple model and measure it
2. Create features that have a reason (curve, interaction, ratio, date part)
3. Check each one: known at prediction time? does it vary?
4. Pipeline: features -> scaler -> penalized model
5. Choose lambda by CV on training rows (a log-scale grid; check the edges)
6. Compare on validation with the simple model; look at the spread
7. Keep the simpler model when the difference is within the noise
```

| Idea | One line |
|---|---|
| Polynomial and interaction | curves, and effects that depend on another input |
| Date-time parts | hour, weekday, month: only useful if they vary |
| Ridge | `J + λΣw²`; shrinks |
| Lasso | `J + λΣ\|w\|`; shrinks and makes exact zeros |
| ElasticNet | mix of both, with ρ |
| Why zeros | the L1 pull stays strong near 0 |
| Scaling | first, because the penalty depends on units |
| λ | choose by CV or validation, never by test |
| Honesty | a bigger model must **beat** the simple one to be kept |

**Done when:** on your coefficient path, Ridge **shrinks** and Lasso makes **zeros**. Poly + ElasticNet beats **unpenalized** polynomial regression on validation, and you can say when it beats the straight-line model (cars: yes; diabetes: no) and why.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
