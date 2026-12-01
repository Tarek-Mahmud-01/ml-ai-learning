# Day 12 — Regression metrics: how wrong is the model, and does it matter?

[← Day page](README.md)

You can build models. Today you learn to **judge** them. On Day 1 you met MAE, MSE and RMSE. Today you add R², adjusted R², RSE and MAPE, and you learn **which one to use**.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

---

## 1. The idea

**A story.** Two delivery apps each predict arrival times. App A is usually 5 minutes wrong. App B is usually 3 minutes wrong, but once a week it is 60 minutes wrong. Which is better? It depends on **what a mistake costs**.

**Definition:** a **metric** turns many errors into **one number**, so that you can compare models.

```text
error (residual) of row i:   eᵢ = yᵢ − ŷᵢ        (true − predicted)
```
`yᵢ` is the true value and `ŷᵢ` ("y hat") is the prediction. `e > 0` means the model predicted **too low**.

| Step | What | When | Who | How |
|---|---|---|---|---|
| choose | decide which metric matters | **before** you compare models | you, with the business | from the cost of mistakes |
| compare | calculate it for the baseline and for each model | during development | your code | on **validation** rows |
| report | show the metric, the baseline and where the model fails | at the end | you | the final check uses test rows once |

**Quick check:** What does a negative error mean?

**Interview answer:**
> "I choose the metric from the cost of mistakes before I compare models, and I always compare with a baseline."

---

## 2. One tiny example for every metric

These are **practice numbers**. We pretend a model with **one** feature made these predictions.

| Row | y | ŷ | e = y − ŷ | \|e\| | e² | (y − ȳ)² | \|e / y\| |
|---|---|---|---|---|---|---|---|
| 1 | 10 | 12 | −2 | 2 | 4 | 400 | 0.200 |
| 2 | 20 | 18 | 2 | 2 | 4 | 100 | 0.100 |
| 3 | 30 | 33 | −3 | 3 | 9 | 0 | 0.100 |
| 4 | 40 | 37 | 3 | 3 | 9 | 100 | 0.075 |
| 5 | 50 | 52 | −2 | 2 | 4 | 400 | 0.040 |
| **sum** | 150 | | | **12** | **30** | **1000** | **0.515** |

The mean of y is `ȳ = 150 / 5 = 30`. `|x|` is the size of x without its sign, and `Σ` means "add them all".

---

## 3. MAE, MSE and RMSE

You met these on Day 1. Here is a short reminder with the tiny table.

```text
MAE  = (1/n) Σ |e|      = 12 / 5  = 2.4
MSE  = (1/n) Σ e²       = 30 / 5  = 6
RMSE = √MSE             = √6      = 2.449
```
`n` is the number of rows.

| Metric | Unit | What big errors do | The best **single** guess for it (Day 1 proofs) |
|---|---|---|---|
| MAE | same as y | count in proportion to their size | the **median** |
| MSE | y squared | count much more | the **mean** |
| RMSE | same as y | count much more | the **mean** |

### Why RMSE reacts more
| Errors | MAE | RMSE |
|---|---|---|
| 2, 2, 2, 2 | 2 | 2 |
| 0, 0, 0, 8 | 2 | 4 |

The total error is the same, but RMSE doubles when all of it is in one row. **RMSE is never smaller than MAE.** They are equal only when all errors have the same size. A large gap between them means some rows have much bigger errors than the others.

**Also useful:** the **median absolute error** is the middle value of `|e|`. A few huge errors hardly move it.

**Quick check:** For errors 3, −3, 3, −3, what are MAE and RMSE?

**Interview answer:**
> "MAE is the average absolute error. MSE is the average squared error, so it punishes large errors more. RMSE is its square root, which brings it back to the unit of the target."

---

## 4. RSS, SST and R²

**A story.** Your friend says "my model has an error of 49". Is that good? You cannot know without a **comparison**. R² has a comparison built in.

**Definitions:**
- **RSS** (residual sum of squares, also called SSres): the squared errors of the **model**, added.
- **SST** (total sum of squares, also called SStot): the squared errors you get if you predict the **mean ȳ** for every row.

```text
RSS = Σ (y − ŷ)²  = 30
SST = Σ (y − ȳ)²  = 1000
R²  = 1 − RSS / SST = 1 − 30 / 1000 = 0.97
```

**Definition:** **R²** (the coefficient of determination) is the share of the squared variation around the mean that the model **removes**. We often say "the share of **variance explained**".

| R² | Meaning on the rows you measured |
|---|---|
| 1 | perfect predictions (RSS = 0) |
| 0.97 | the model removed 97 % of the squared error of "always predict the mean" |
| 0 | no better than predicting that mean |
| below 0 | **worse** than predicting that mean |

### R² is **not** accuracy
`0.58` does **not** mean "58 % of the predictions are correct". For numbers, "correct" usually has no meaning. We check this on the diabetes data (Day 1 split, validation rows) with a model that uses all 10 features.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = frame.iloc[order[:309]], frame.iloc[order[309:375]]
X = [c for c in frame.columns if c != "target"]

pred = LinearRegression().fit(train[X], train.target).predict(val[X])
percent_off = np.abs(val.target - pred) / val.target
print("validation R2:", round(r2_score(val.target, pred), 3))
print(f"within 10% of the truth: {(percent_off <= 0.10).sum()} of {len(val)} patients")
print(f"within 20% of the truth: {(percent_off <= 0.20).sum()} of {len(val)} patients")

# for ONE feature, on the TRAINING rows: R2 equals r squared (Day 3)
one = LinearRegression().fit(train[["bmi"]], train.target)
r = np.corrcoef(train.bmi, train.target)[0, 1]
print("one feature, training: R2 =", round(one.score(train[["bmi"]], train.target), 4), " r squared =", round(r ** 2, 4))
```
```output
validation R2: 0.579
within 10% of the truth: 15 of 66 patients
within 20% of the truth: 30 of 66 patients
one feature, training: R2 = 0.3085  r squared = 0.3085
```

![Predicted against true values for the 10-feature model](plots/pred_vs_actual.png)

R² is 0.58, but fewer than half of the patients are within 20 % of the truth. The dots are spread far from the diagonal line.

**Which mean is in SST?** sklearn's `r2_score` uses the mean of the **rows you evaluate** (here, validation). Some people use the training mean instead. That gives a different number, so say which one you use.

**Quick check:** RSS = 200 and SST = 800. What is R²?

**Interview answer:**
> "R² is one minus RSS divided by SST. It is the share of variance explained compared with predicting the mean. It is not accuracy, and it does not tell me the size of the errors."

---

## 5. When can R² be negative?

R² is negative when RSS is **bigger** than SST. By hand: take the same y, but predict them **backwards**, `50, 40, 30, 20, 10`.

```text
errors: −40, −20, 0, 20, 40     RSS = 1600 + 400 + 0 + 400 + 1600 = 4000
R² = 1 − 4000 / 1000 = −3
```

Two real cases:

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = frame.iloc[order[:309]], frame.iloc[order[309:375]]
X = [c for c in frame.columns if c != "target"]

print("by hand, backwards predictions:", r2_score([10, 20, 30, 40, 50], [50, 40, 30, 20, 10]))
baseline = np.full(len(val), train.target.mean())
print(f"training mean {train.target.mean():.2f}, validation mean {val.target.mean():.2f}")
print("Day 1 baseline on validation:  R2 =", round(r2_score(val.target, baseline), 4))

few = train.iloc[:20]
model = LinearRegression().fit(few[X], few.target)
print("10 features, only 20 training rows: training R2 =", round(model.score(few[X], few.target), 3),
      "| validation R2 =", round(model.score(val[X], val.target), 3))
```
```output
by hand, backwards predictions: -3.0
training mean 153.10, validation mean 144.29
Day 1 baseline on validation:  R2 = -0.0139
10 features, only 20 training rows: training R2 = 0.781 | validation R2 = -0.507
```

1. The **Day 1 baseline** predicts the **training** mean (153.10). The validation mean is 144.29. So on validation rows it is slightly worse than "their own mean": R² is slightly negative.
2. A model with **too little training data** fits its 20 rows well and fails on new rows (overfitting, Day 13).

**When can it not be negative?** For ordinary least squares **with an intercept**, measured on **its own training rows**, R² is between 0 and 1. The model could always choose "predict the mean".

**Quick check:** A model has validation R² = −0.2. What would be better than this model?

**Interview answer:**
> "Yes, R² can be negative. It means the model's squared error is larger than that of predicting the mean of the evaluated rows. It often happens on new data, with an overfitted or badly shifted model."

---

## 6. RSE and adjusted R²

### RSE: the residual standard error
**A story.** If you fit a line to only **two** points, it passes through both exactly. The errors are zero, but you learned nothing about the noise. Each fitted number "uses up" one row of freedom.

**Definition:** **RSE** estimates the typical size of the noise around the line. It divides by the **degrees of freedom**, not by n.

```text
RSE = √( RSS / (n − p − 1) )
```
`p` is the number of features, and the extra `1` is the intercept. By hand, with p = 1: `√(30 / (5 − 1 − 1)) = √10 = 3.162`.

(Your class notes write `RSS / (n − p)`, where their `p` counts **all** fitted numbers, **including** the intercept. It is the same value.)

RSE is mainly a **training** quantity from statistics. For new data, report validation RMSE.

### Adjusted R²
**The problem:** in training, R² **never goes down** when you add a feature to least squares, even a useless one.

**Definition:** **adjusted R²** puts a price on every added feature.

```text
adj R² = 1 − (1 − R²) × (n − 1) / (n − p − 1)
by hand: 1 − (1 − 0.97) × 4 / 3 = 1 − 0.04 = 0.96
```

Now a test. We add columns of **random noise** (made up, so they are useless) to the 10 real features.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
tr, va = order[:309], order[309:375]
y = frame.target.to_numpy()
real = frame.drop(columns="target").to_numpy()
noise = np.random.default_rng(0).normal(size=(442, 100))

adjusted = []
print(f"{'noise cols':>10}{'train R2':>10}{'adj R2':>9}{'validation R2':>15}")
for k in range(101):
    X = np.column_stack([real, noise[:, :k]])
    model = LinearRegression().fit(X[tr], y[tr])
    r2, p = model.score(X[tr], y[tr]), X.shape[1]
    adjusted.append(1 - (1 - r2) * (len(tr) - 1) / (len(tr) - p - 1))
    if k in [0, 5, 10, 20, 40, 80, 100]:
        print(f"{k:>10}{r2:>10.3f}{adjusted[-1]:>9.3f}{model.score(X[va], y[va]):>15.3f}")
print("adding ONE noise column raised adj R2 in", int((np.diff(adjusted) > 0).sum()), "of 100 steps")
```
```output
noise cols  train R2   adj R2  validation R2
         0     0.486    0.469          0.579
         5     0.492    0.466          0.568
        10     0.498    0.463          0.601
        20     0.508    0.455          0.576
        40     0.559    0.474          0.544
        80     0.620    0.463          0.453
       100     0.656    0.465          0.427
adding ONE noise column raised adj R2 in 32 of 100 steps
```

| What happened | Meaning |
|---|---|
| training R² rose from 0.486 to 0.656 | it rises with **pure noise** |
| adjusted R² stayed between about 0.44 and 0.48 on all steps, and it fell on 68 of the 100 steps | the price per feature works against noise |
| but adjusted R² **rose** in 32 of 100 steps, and at 40 columns (0.474) it was higher than at the start (0.469) | it is **not** a perfect guard |
| validation R² fell from 0.579 to 0.427 | new rows show the damage (with ups and downs: at 10 columns it even rose by chance) |

So use adjusted R² to **compare training fits** with different numbers of features. To **choose** a model, use validation (or cross-validation, taught later).

**Quick check:** Can adjusted R² be larger than R² (when p is at least 1 and R² is below 1)?

**Interview answer:**
> "Plain R² never decreases when I add features to OLS, so adjusted R² penalises the number of features. It is a helpful check, but I still choose models on validation data."

---

## 7. MAPE: the percent error

**Definition:** **MAPE** (mean absolute percentage error) is the average size of the error **as a percent of the true value**.

```text
MAPE = (100 / n) Σ |e / y|
tiny table: 100 × 0.515 / 5 = 10.3 %
```

It is easy to explain: "we are off by about 10 %". But it has **three traps**.

| Trap | Example | Why |
|---|---|---|
| **y = 0** | true 0, predicted 1 | you divide by zero. sklearn uses a tiny number instead and returns a **huge** value |
| **small y** | true 2, predicted 6 is a 200 % error | a miss of 4 units counts like a miss of 4,000 on a true 2,000 |
| **it is not symmetric** | true 100, predicted 50 → 50 %. True 50, predicted 100 → 100 % | if forecasts cannot go below 0, a forecast that is too **low** costs at most 100 %. A forecast that is too high has no limit |

So MAPE **rewards low forecasts**. By hand, with y = 1, 2, 100:

| One guess for all | MAE | MAPE |
|---|---|---|
| 2 (the median) | (1 + 0 + 98) / 3 = **33.0** | (100 % + 0 % + 98 %) / 3 = 66.0 % |
| 1 | (0 + 1 + 99) / 3 = 33.3 | (0 % + 50 % + 99 %) / 3 = **49.7 %** |

MAE prefers 2. MAPE prefers the **lower** guess, 1.

On real data the effect is large. **Data:** hourly bike rentals in Washington, D.C. For each metric we search for the best **single** number on the year 2011.

```python
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error

bikes = pd.read_csv("datasets/bike_hourly.csv")
y = bikes[bikes.year == 2011].rentals.to_numpy()
guesses = np.arange(1, 401)

scores = {"MSE": lambda c: np.mean((y - c) ** 2),
          "MAE": lambda c: np.mean(np.abs(y - c)),
          "MAPE": lambda c: np.mean(np.abs(y - c) / y)}
for name, metric in scores.items():
    best = guesses[np.argmin([metric(c) for c in guesses])]
    print(f"best single guess for {name:<5}{best:>4} rentals")
print(f"mean {y.mean():.1f}   median {np.median(y):.1f}")
print("sklearn returns a FRACTION:", mean_absolute_percentage_error([100, 200], [110, 180]))
print(f"one true value of zero:     {mean_absolute_percentage_error([0, 100], [1, 100]):.1e}")
```
```output
best single guess for MSE   144 rentals
best single guess for MAE   109 rentals
best single guess for MAPE    4 rentals
mean 143.8   median 109.0
sklearn returns a FRACTION: 0.1
one true value of zero:     2.3e+15
```

To make MAPE small, the best single guess is **4 rentals**, although a typical hour has about 109. Remember too that sklearn returns `0.1`, **not** `10`.

### Other percent-style choices
```text
WAPE  = 100 × Σ|e| / Σ|y|          tiny table: 100 × 12 / 150 = 8 %
RMSLE = √( mean of (ln(1+ŷ) − ln(1+y))² )     RMSE on the log scale (Day 11)
```
**WAPE** divides the **total** error by the **total** truth, so small rows cannot explode it. It needs the total to be well above zero. It gives big rows more weight.

**Quick check:** True value 10, prediction 30. What is the percent error? Now swap them.

**Interview answer:**
> "MAPE is easy to explain, but it breaks when true values are zero or near zero, and it favours forecasts that are too low. I use it only when the target stays well above zero. Otherwise I consider WAPE or MAE."

---

## 8. Build: every metric from scratch, then check

```python
import numpy as np
import statsmodels.api as sm
from sklearn import metrics
from sklearn.datasets import load_diabetes

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train = frame.iloc[order[:309]]
y = train.target.to_numpy()
X = sm.add_constant(train.drop(columns="target"))          # adds the intercept column
fit = sm.OLS(y, X).fit()
pred = fit.predict(X).to_numpy()
n, p = len(y), X.shape[1] - 1

e = y - pred
rss, sst = np.sum(e ** 2), np.sum((y - y.mean()) ** 2)
r2 = 1 - rss / sst
mine = {"MAE": np.mean(np.abs(e)), "MSE": rss / n, "RMSE": np.sqrt(rss / n), "R2": r2,
        "adj R2": 1 - (1 - r2) * (n - 1) / (n - p - 1), "RSE": np.sqrt(rss / (n - p - 1)),
        "MAPE %": 100 * np.mean(np.abs(e / y)), "median AE": np.median(np.abs(e))}
library = {"MAE": metrics.mean_absolute_error(y, pred), "MSE": metrics.mean_squared_error(y, pred),
           "RMSE": metrics.root_mean_squared_error(y, pred), "R2": metrics.r2_score(y, pred),
           "adj R2": fit.rsquared_adj, "RSE": np.sqrt(fit.mse_resid),
           "MAPE %": 100 * metrics.mean_absolute_percentage_error(y, pred),
           "median AE": metrics.median_absolute_error(y, pred)}

print(f"training rows n = {n}, features p = {p}")
for name in mine:
    print(f"{name:<10}scratch {mine[name]:>10.4f}   library {library[name]:>10.4f}   same: {np.isclose(mine[name], library[name])}")
```
```output
training rows n = 309, features p = 10
MAE       scratch    44.3180   library    44.3180   same: True
MSE       scratch  3008.7346   library  3008.7346   same: True
RMSE      scratch    54.8519   library    54.8519   same: True
R2        scratch     0.4862   library     0.4862   same: True
adj R2    scratch     0.4689   library     0.4689   same: True
RSE       scratch    55.8551   library    55.8551   same: True
MAPE %    scratch    40.6263   library    40.6263   same: True
median AE scratch    39.2304   library    39.2304   same: True
```

sklearn has no adjusted R² or RSE, so we check those two with **statsmodels** (Day 8).

**Quick check:** Why does the code use `n − p − 1` for RSE and `n` for MSE?

---

## 9. Measure: a ladder of models, seen by every metric

**Data:** diabetes, with the Day 1 split. **Target:** a score for how far the disease moved after one year. **Rows:** 309 training, 66 validation. The test rows stay untouched.

```python
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = frame.iloc[order[:309]], frame.iloc[order[309:375]]
ladder = {"V0 training mean": [], "V1 bmi": ["bmi"], "V2 bmi, s5": ["bmi", "s5"],
          "V3 bmi, s5, bp": ["bmi", "s5", "bp"],
          "V4 all 10": [c for c in frame.columns if c != "target"]}

rows = {}
for name, cols in ladder.items():
    if cols:
        model = LinearRegression().fit(train[cols], train.target)
        on_train, pred = model.predict(train[cols]), model.predict(val[cols])
    else:
        on_train = np.full(len(train), train.target.mean())
        pred = np.full(len(val), train.target.mean())
    rows[name] = {"train RMSE": metrics.root_mean_squared_error(train.target, on_train),
                  "val RMSE": metrics.root_mean_squared_error(val.target, pred),
                  "val MAE": metrics.mean_absolute_error(val.target, pred),
                  "val medAE": metrics.median_absolute_error(val.target, pred),
                  "val R2": metrics.r2_score(val.target, pred),
                  "val MAPE %": 100 * metrics.mean_absolute_percentage_error(val.target, pred)}
print(pd.DataFrame(rows).T.round({"train RMSE": 2, "val RMSE": 2, "val MAE": 2, "val medAE": 2,
                                  "val R2": 3, "val MAPE %": 1}).to_string())
```
```output
                  train RMSE  val RMSE  val MAE  val medAE  val R2  val MAPE %
V0 training mean       76.52     75.30    65.07      66.60  -0.014        63.7
V1 bmi                 63.63     59.28    48.43      37.24   0.372        43.8
V2 bmi, s5             57.81     52.99    43.21      35.45   0.498        37.9
V3 bmi, s5, bp         56.62     51.80    42.64      32.21   0.520        38.5
V4 all 10              54.85     48.53    39.24      33.67   0.579        34.9
```

### Read the table
- By **RMSE, MAE and R²**, every step is better than the one before. V4 is best.
- By **MAPE**, V3 (38.5 %) is **worse** than V2 (37.9 %).
- By **median AE**, V4 (33.67) is **worse** than V3 (32.21).

If you report only one metric, you can tell a different story. **Choose your main metric first**, then show one or two others.

**Be careful with small differences.** 66 patients are not many. [Dataset practice](dataset_practice.md), lesson 5, shows that the RMSE of V4 could easily lie between about 41 and 56.

**Training and validation.** Here validation RMSE is lower than training RMSE for V1 to V4. That can happen by chance with a small validation set (Day 1). What a **large** gap in the other direction means is the subject of Day 13. Never judge a model by its training score alone.

**Quick check:** Which version has the best median absolute error?

**Interview answer:**
> "I report a main metric chosen in advance, plus one or two others and the baseline. Different metrics can rank models differently, and on a small validation set small gaps may be noise."

---

## 10. Add three outliers: which metric jumps?

**A story.** Three values were typed wrong in the database, so their true values look much larger. This is a **made-up** error for practice. The model and its predictions do not change. We add the same amount to the true value of 3 of the 66 validation patients.

```python
import numpy as np
from sklearn import metrics
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = frame.iloc[order[:309]], frame.iloc[order[309:375]]
X = [c for c in frame.columns if c != "target"]
pred = LinearRegression().fit(train[X], train.target).predict(val[X])
three = np.random.default_rng(0).choice(len(val), 3, replace=False)

print(f"{'added':>6}{'MAE':>8}{'RMSE':>8}{'medAE':>8}{'R2':>8}{'MAPE %':>8}")
for added in [0, 100, 200, 400, 1000]:
    y = val.target.to_numpy().copy()
    y[three] += added
    print(f"{added:>6}{metrics.mean_absolute_error(y, pred):>8.2f}{metrics.root_mean_squared_error(y, pred):>8.2f}"
          f"{metrics.median_absolute_error(y, pred):>8.2f}{metrics.r2_score(y, pred):>8.3f}"
          f"{100 * metrics.mean_absolute_percentage_error(y, pred):>8.1f}")

squared = np.sort((val.target.to_numpy() - pred) ** 2)[::-1]
absolute = np.sort(np.abs(val.target.to_numpy() - pred))[::-1]
print(f"real data, the 7 worst of 66 rows: {squared[:7].sum() / squared.sum():.0%} of the squared error,"
      f" {absolute[:7].sum() / absolute.sum():.0%} of the absolute error")
```
```output
 added     MAE    RMSE   medAE      R2  MAPE %
     0   39.24   48.53   33.67   0.579    34.9
   100   41.91   53.02   35.90   0.517    34.7
   200   46.46   64.62   35.90   0.395    35.5
   400   55.55   98.15   35.90   0.176    36.2
  1000   82.82  218.69   35.90  -0.021    36.7
real data, the 7 worst of 66 rows: 43% of the squared error, 26% of the absolute error
```

![MAE, RMSE and median absolute error while three errors grow](plots/outliers.png)

| Added to 3 rows | MAE grew | RMSE grew |
|---|---|---|
| 100 | 1.07 times | 1.09 times |
| 400 | 1.42 times | 2.02 times |
| 1000 | 2.11 times | 4.51 times |

**An honest reading.** People often say "RMSE jumps and MAE barely moves". Here that is only **partly** true:
- with a **small** error (100), both move a little;
- with **huge** errors, RMSE jumps, **but MAE also doubles**. MAE is **less** sensitive, not immune;
- only the **median** AE stays almost still;
- at 1000, R² even turns **negative**;
- MAPE barely moves here. When the **true** value is made huge, its percent error can only get close to 100 %.

The last line of the output shows why: 7 rows of 66 carry 43 % of the squared error but only 26 % of the absolute error.

**Quick check:** Which metric would you watch if you did not want three typing errors to move your report?

**Interview answer:**
> "RMSE is more sensitive to large errors than MAE, because it squares them. MAE still moves with big outliers; the median absolute error is much more resistant. First I check whether the outliers are real."

---

## 11. Improve: let the business cost choose

**A story.** A bike company plans how many bikes to have ready each hour. If there are **too few**, a customer leaves. If there are too many, bikes only wait. Suppose (a **made-up** cost for practice):

```text
cost of 1 bike too few  = 3
cost of 1 bike too many = 1
```

MAE and RMSE treat both sides the **same**. This business does not. So we measure the **average cost per hour**.

**Fact:** for a cost of `u` per unit too low and `o` per unit too high, the best forecast is the **quantile** `u / (u + o)` of the possible values. Here it is `3 / 4 = 0.75`: a value that demand stays below about 75 % of the time. The matching library loss is the **pinball loss** (`sklearn.metrics.mean_pinball_loss`).

**Data split by time** (Day 1: with time data, do not split at random): **train** = 2011, **validation** = January to June 2012, **test** = July to December 2012 (not used). **Model:** a lookup table: one number for each pair (hour of day, working day or not), learned from 2011.

```python
import numpy as np
import pandas as pd
from sklearn.metrics import mean_pinball_loss, r2_score

bikes = pd.read_csv("datasets/bike_hourly.csv")
train = bikes[bikes.year == 2011]
val = bikes[(bikes.year == 2012) & (bikes.month <= 6)]
keys = ["hour", "workingday"]


def cost(y, pred):
    error = y - pred
    return np.mean(np.where(error > 0, 3 * error, -error))


groups = train.groupby(keys).rentals
tables = {"V1 lookup: mean": groups.mean(), "V2 lookup: median": groups.median(),
          "V3 lookup: 0.75 quantile": groups.quantile(0.75)}
forecasts = {"V0 training mean": (np.full(len(train), train.rentals.mean()), np.full(len(val), train.rentals.mean()))}
for name, table in tables.items():
    forecasts[name] = tuple(part.join(table.rename("f"), on=keys).f.to_numpy() for part in (train, val))

y_train, y = train.rentals.to_numpy(), val.rentals.to_numpy()
print(f"{'':<26}{'train cost':>10}{'val cost':>9}{'MAE':>8}{'RMSE':>8}{'R2':>7}{'mean(f - y)':>13}")
for name, (on_train, f) in forecasts.items():
    print(f"{name:<26}{cost(y_train, on_train):>10.1f}{cost(y, f):>9.1f}{np.mean(np.abs(y - f)):>8.1f}"
          f"{np.sqrt(np.mean((y - f) ** 2)):>8.1f}{r2_score(y, f):>7.3f}{np.mean(f - y):>13.1f}")
f = forecasts["V3 lookup: 0.75 quantile"][1]
print("cost is 4 x pinball loss at 0.75:", np.isclose(cost(y, f), 4 * mean_pinball_loss(y, f, alpha=0.75)))
```
```output
                          train cost val cost     MAE    RMSE     R2  mean(f - y)
V0 training mean               213.2    379.8   154.2   208.2 -0.133        -71.4
V1 lookup: mean                110.9    255.4    91.6   137.4  0.506        -72.3
V2 lookup: median              100.8    236.1    86.1   128.8  0.566        -63.9
V3 lookup: 0.75 quantile        77.8    166.8    73.1   105.7  0.708        -20.6
cost is 4 x pinball loss at 0.75: True
```

- **V3** has the lowest cost on both training and validation.
- On **validation**, V3 also has the best MAE and RMSE. Why? The last column shows that V1 and V2 forecast far **too low** in 2012 (demand grew a lot). A higher forecast happens to repair part of that.
- On validation, even higher quantiles (0.9 and 0.95) give a **lower** cost than 0.75 ([dataset practice](dataset_practice.md), lesson 6). On the 2011 training rows, 0.75 is best, as the theory says. The extra gain in 2012 comes from **growth**, not from a better rule. The honest fix is to **forecast the growth** (time series, Part 5), not to push the quantile up by luck.

### Choose a metric: three business cases

| Business case | Main metric | Why | Also report |
|---|---|---|---|
| **1. Planning daily work** from forecast call volumes: every unit of error costs about the same | **MAE** | "we miss by about this many calls", in the same unit; each unit counts once | baseline MAE, worst cases |
| **2. Electricity load:** a very large miss can be far more costly than many small ones | **RMSE** | squaring gives large errors more weight | maximum error, MAE |
| **3. Bike or stock supply:** too little costs more than too much | **the cost itself** (pinball loss at `u/(u+o)`) | it matches the money | share of hours with too few, MAE |

For comparing items of very different sizes (cheap and expensive products), consider **WAPE**, or MAPE **only** if no true value is near zero.

**Quick check:** Too few costs 1 and too many costs 1. Which quantile is best, and what is its common name?

**Interview answer:**
> "I take the metric from the cost. MAE when errors cost in proportion, RMSE when large errors are disproportionately costly, and an asymmetric or quantile loss when under- and over-prediction cost differently."

---

## 12. Error analysis: where are the errors?

### Diabetes (V4), by the size of the true value
```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = frame.iloc[order[:309]], frame.iloc[order[309:375]]
X = [c for c in frame.columns if c != "target"]
error = val.target - LinearRegression().fit(train[X], train.target).predict(val[X])

band = pd.cut(val.target, [0, 100, 200, 300, 400])
table = error.groupby(band, observed=False)
print(pd.DataFrame({"rows": table.size(), "mean error": table.mean(),
                    "MAE": table.apply(lambda e: e.abs().mean())}).round(1).to_string())
```
```output
            rows  mean error   MAE
target
(0, 100]      27       -36.5  40.8
(100, 200]    23         6.4  32.4
(200, 300]    14        30.5  45.8
(300, 400]     2        50.3  50.3
```

Low scores are predicted **too high** (negative error) and high scores **too low**. The predictions are pulled toward the middle. This is common when the features explain only part of the target. The last band has only 2 patients, so say little about it.

**Careful:** we grouped the rows by their **true** value. With this grouping, most models that are not perfect show this pattern. So it is not, by itself, proof of a bug that you can fix. This is why a residual plot (Day 8) puts the **predicted** value on the x-axis.

### Bikes (V1, the mean lookup): MAE and MAPE tell opposite stories
```python
import numpy as np
import pandas as pd

bikes = pd.read_csv("datasets/bike_hourly.csv")
train = bikes[bikes.year == 2011]
val = bikes[(bikes.year == 2012) & (bikes.month <= 6)]
table = train.groupby(["hour", "workingday"]).rentals.mean().rename("forecast")
val = val.join(table, on=["hour", "workingday"])
val["abs_error"] = (val.rentals - val.forecast).abs()
val["percent"] = 100 * val.abs_error / val.rentals

band = pd.cut(val.rentals, [0, 10, 50, 200, 400, 1000], labels=["1-10", "11-50", "51-200", "201-400", "401+"])
groups = val.groupby(band, observed=False)
summary = pd.DataFrame({"share of hours %": 100 * groups.size() / len(val), "MAE": groups.abs_error.mean(),
                        "MAPE %": groups.percent.mean(),
                        "share of all percent error %": 100 * groups.percent.sum() / val.percent.sum()})
print(summary.round(1).to_string())
print(f"all hours: MAE {val.abs_error.mean():.1f}   MAPE {val.percent.mean():.1f} %"
      f"   WAPE {100 * val.abs_error.sum() / val.rentals.sum():.1f} %")
```
```output
         share of hours %    MAE  MAPE %  share of all percent error %
rentals
1-10                 10.8    4.2   121.3                          24.9
11-50                14.5   18.3    64.9                          17.8
51-200               30.3   45.3    40.0                          23.0
201-400              27.0  106.8    37.2                          19.1
401+                 17.3  264.3    46.3                          15.2
all hours: MAE 91.6   MAPE 52.8 %   WAPE 42.6 %
```

![MAE and MAPE for hours with few and many rentals](plots/bike_mape.png)

| Clue | Meaning |
|---|---|
| hours with 1 to 10 rentals have a tiny MAE but a MAPE above 100 % | small true values make percentages explode |
| they are 10.8 % of hours but 24.9 % of the total percent error | night hours count far more in MAPE than their bikes do |
| hours with 401+ rentals have the biggest MAE | for the company, these are where most bikes are missing |

A MAPE-driven team would work on **night hours**. A bike-count-driven team would work on **rush hours**. Choose the metric before you choose the work.

**Quick check:** Why is MAPE so high for hours with 1 to 10 rentals, although the MAE is small?

**Interview answer:**
> "I slice the error by groups, such as the size of the target or the time of day. It shows whether one group drives the metric, and whether that group matters for the business."

---

## 13. Libraries: what, why and when

| Tool | What it gives | Careful |
|---|---|---|
| `sklearn.metrics.mean_absolute_error` | MAE | |
| `mean_squared_error`, `root_mean_squared_error` | MSE and RMSE | older code used `squared=False`; new versions have the RMSE function |
| `r2_score(y_true, y_pred)` | R² | the **order** of the arguments matters; it can be negative |
| `mean_absolute_percentage_error` | MAPE | returns a **fraction**; huge values near y = 0 |
| `median_absolute_error` | median AE | hides the size of the worst errors |
| `mean_pinball_loss(..., alpha=)` | quantile loss | pick alpha from the costs |
| `statsmodels` OLS | `rsquared_adj`, `mse_resid` (RSE squared) | these are **training** statistics |
| `cross_val_score(..., scoring="neg_root_mean_squared_error")` | metrics in cross-validation | sklearn uses **negative** errors, so that higher is better |

**Quick check:** Does `r2_score(pred, y)` always give the same result as `r2_score(y, pred)`?

---

## 14. Day summary

```text
1. Ask: what does a mistake cost, in which direction, and for which rows?
2. Choose ONE main metric before comparing.
3. Show the baseline next to it.
4. Add one or two helper metrics.
5. Look at the errors by group.
6. Remember how many rows your number rests on.
```

| Metric | Formula | One line |
|---|---|---|
| MAE | `mean(│e│)` | typical miss, unit of y |
| MSE | `mean(e²)` | unit squared; a common training loss |
| RMSE | `√MSE` | unit of y; large errors count more |
| RSS, SST | `Σe²`, `Σ(y − ȳ)²` | model error, error of the mean |
| R² | `1 − RSS/SST` | share of variance explained, **not** accuracy; can be negative |
| adj R² | `1 − (1 − R²)(n − 1)/(n − p − 1)` | price per feature |
| RSE | `√(RSS/(n − p − 1))` | noise estimate, training |
| MAPE | `100 · mean(│e/y│)` | breaks near zero; favours low forecasts |

**Done when:** you can choose and defend a metric for **3 business cases**. Practise with three **new** cases in [dataset practice](dataset_practice.md).

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
