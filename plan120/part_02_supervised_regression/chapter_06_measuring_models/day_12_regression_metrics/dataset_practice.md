# Day 12 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| diabetes | one patient | built into scikit-learn, split as on Day 1 |
| `bike_hourly.csv` | one hour of bike rentals in Washington, D.C. | UCI Bike Sharing data (OpenML 42712) |

Test rows are never used here.

---

## Lesson 1 — MAE and RMSE on the Day 1 baseline
**Predict:** is RMSE bigger or smaller than MAE for the "guess the training mean" model?

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = frame.iloc[order[:309]], frame.iloc[order[309:375]]
guess = np.full(len(val), train.target.mean())

print(f"MAE {mean_absolute_error(val.target, guess):.2f}   RMSE {root_mean_squared_error(val.target, guess):.2f}"
      f"   median AE {median_absolute_error(val.target, guess):.2f}   R2 {r2_score(val.target, guess):.4f}")
```

<details><summary>Check after you try</summary>

RMSE (**75.30**) is bigger than MAE (**65.07**), as it must be. These are the Day 1 numbers. R² is **−0.0139**: slightly below 0, because the guess is the **training** mean, not the validation mean.
</details>

---

## Lesson 2 — Which mean is inside R²?
**Predict:** will R² change if SST uses the **training** mean and not the validation mean?

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = frame.iloc[order[:309]], frame.iloc[order[309:375]]
X = [c for c in frame.columns if c != "target"]
y = val.target.to_numpy()
pred = LinearRegression().fit(train[X], train.target).predict(val[X])
rss = np.sum((y - pred) ** 2)

for name, centre in [("validation mean (sklearn's way)", y.mean()), ("training mean", train.target.mean())]:
    print(f"SST with the {name:<32} R2 = {1 - rss / np.sum((y - centre) ** 2):.4f}")
```

<details><summary>Check after you try</summary>

It changes a little: **0.5789** with the validation mean and **0.5847** with the training mean. The training mean predicts the validation rows worse than their own mean does, so that SST is bigger. Always say which one you use.
</details>

---

## Lesson 3 — The same RMSE, a different R²
**Predict:** can the same errors give a different R² on two groups of rows?

This uses **made-up** numbers. Both groups have exactly the same errors.

```python
import numpy as np
from sklearn.metrics import r2_score, root_mean_squared_error

errors = np.array([-5.0, 5, -5, 5, -5, 5])
for name, truth in [("narrow group", np.array([48.0, 50, 49, 51, 52, 50])),
                    ("wide group", np.array([10.0, 30, 50, 70, 90, 110]))]:
    pred = truth - errors
    print(f"{name:<13} RMSE {root_mean_squared_error(truth, pred):.1f}   R2 {r2_score(truth, pred):.3f}")
```

<details><summary>Check after you try</summary>

Both have RMSE **5**. R² is very different, even negative for the narrow group. R² compares the error with the **spread** of the group. So do not compare R² values across different datasets without care, and report an error in real units too.
</details>

---

## Lesson 4 — MAPE and the zero problem (bikes)
**Predict:** what happens to MAPE if one true value is 0?

The bike file has no hour with 0 rentals. We change **one** value to 0 for this experiment (a **made-up** change).

```python
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error

bikes = pd.read_csv("datasets/bike_hourly.csv")
train = bikes[bikes.year == 2011]
val = bikes[(bikes.year == 2012) & (bikes.month <= 6)]
table = train.groupby(["hour", "workingday"]).rentals.mean().rename("forecast")
val = val.join(table, on=["hour", "workingday"])
truth = val.rentals.to_numpy().astype(float)

print("smallest true value:", int(truth.min()))
print(f"MAPE on the real data:   {mean_absolute_percentage_error(truth, val.forecast):.3f}  (a fraction)")
changed = truth.copy()
changed[0] = 0
print(f"with ONE zero:           {mean_absolute_percentage_error(changed, val.forecast):.2e}")
```

<details><summary>Check after you try</summary>

On the real data, MAPE is about **0.528** (52.8 %). With **one** zero out of thousands of rows, it becomes an enormous number. sklearn does not raise an error. **Check for zeros and tiny values before you use MAPE.**
</details>

---

## Lesson 5 — How sure are we? A bootstrap
**Predict:** how much could the RMSE of the 10-feature model change with another sample of 66 patients?

A **bootstrap** draws 66 rows **with replacement** from the validation rows (some rows twice, some not at all), calculates the metric, and repeats this many times. The middle 95 % of the results shows the uncertainty. It is a **rough** guide. It does not include the uncertainty of the training data.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = frame.iloc[order[:309]], frame.iloc[order[309:375]]
y = val.target.to_numpy()


def predict(columns):
    return LinearRegression().fit(train[columns], train.target).predict(val[columns])


v3 = predict(["bmi", "s5", "bp"])
v4 = predict([c for c in frame.columns if c != "target"])
rng = np.random.default_rng(42)
rmse_v4, gain = [], []
for _ in range(5000):
    i = rng.integers(0, len(y), len(y))
    a = np.sqrt(np.mean((y[i] - v3[i]) ** 2))
    b = np.sqrt(np.mean((y[i] - v4[i]) ** 2))
    rmse_v4.append(b)
    gain.append(a - b)

print("V4 RMSE, middle 95%:          ", np.percentile(rmse_v4, [2.5, 97.5]).round(1).tolist())
print("V3 minus V4, middle 95%:      ", np.percentile(gain, [2.5, 97.5]).round(1).tolist())
print(f"share of samples where V4 wins: {np.mean(np.array(gain) > 0):.0%}")
```

<details><summary>Check after you try</summary>

The RMSE of V4 (48.5) could easily lie between about **41 and 56**. The gain of V4 over V3 goes from about **−0.6 to 7.2**, so the range includes 0. V4 wins in about **95 %** of the samples. This supports V4, but with only 66 rows it is not very strong evidence.
</details>

---

## Lesson 6 — The best quantile on 2011 and on 2012 (bikes)
**Predict:** with a cost of 3 (too few) and 1 (too many), which quantile is best on the **training** year? Is it the same on 2012?

```python
import numpy as np
import pandas as pd

bikes = pd.read_csv("datasets/bike_hourly.csv")
train = bikes[bikes.year == 2011]
val = bikes[(bikes.year == 2012) & (bikes.month <= 6)]
keys = ["hour", "workingday"]


def cost(part, table):
    forecast = part.join(table.rename("f"), on=keys).f.to_numpy()
    error = part.rentals.to_numpy() - forecast
    return np.mean(np.where(error > 0, 3 * error, -error))


print(f"{'quantile':>8}{'cost 2011':>11}{'cost 2012':>11}")
for q in [0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95]:
    table = train.groupby(keys).rentals.quantile(q)
    print(f"{q:>8}{cost(train, table):>11.1f}{cost(val, table):>11.1f}")
first_half = bikes[bikes.month <= 6]                      # compare the same months
print("average rentals per hour, January to June:", first_half.groupby("year").rentals.mean().round(1).to_dict())
```

<details><summary>Check after you try</summary>

On **2011** the lowest cost is at **0.75**, as the theory says. On **2012** the cost keeps falling up to 0.95, because demand grew. From January to June, the average rose from about 123 rentals per hour in 2011 to 215 in 2012. A higher quantile covers the growth **by accident**. If demand fell next year, the same choice would cost money. Fix the forecast of growth instead.
</details>

---

## Final task — three NEW business cases
For each case: name your **main metric**, one helper metric, and the baseline. Give one reason in two sentences.

1. **Water use:** a city forecasts daily water use for planning. All days have large use. The director wants a percent.
2. **Shop products:** a chain forecasts weekly sales of 5,000 products. Many products sell 0 or 1 unit in a week.
3. **Parcel delivery:** a company tells customers an arrival time. Arriving later than promised upsets customers much more than arriving early. (Say clearly which direction is "too low".)

Then write 3 sentences for a manager who says: **"Our model has R² = 0.58, so it is 58 % accurate."**

Put your answers in [results_log.md](results_log.md). Compare with [answers.md](answers.md).
