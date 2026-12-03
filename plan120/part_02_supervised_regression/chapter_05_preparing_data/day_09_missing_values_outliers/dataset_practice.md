# Day 9 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| `datasets/automobile.csv` | one car model sold in the USA in 1985 | UCI "Automobile" (licence CC BY 4.0) |
| `datasets/titanic.csv` | one passenger | seaborn example data (the same file as Day 2) |

In the car lessons we use the lesson split: 121 training and 40 validation rows (after removing the 4 cars with no price). We do not use the test rows.
Read the car file with `na_values=["?"]` (lesson section 2).

---

## Lesson 1 — Where and for whom is it missing? (Titanic)
**Predict:** is `age` missing equally often in all three classes? Is `deck` missing more often for cheaper tickets?

```python
import pandas as pd

t = pd.read_csv("datasets/titanic.csv")
print((t[["age", "deck", "embarked"]].isna().mean() * 100).round(1).to_string())
by_class = t.groupby("pclass")[["age", "deck"]].apply(lambda g: g.isna().mean() * 100)
print(by_class.round(1).to_string())
print(t.groupby(t["deck"].isna())["fare"].median().round(2).to_string())
print("survival rate by 'age is missing':")
print(t.groupby(t["age"].isna())["survived"].mean().round(3).to_string())
```

<details><summary>Check after you try</summary>

`age` is missing for about 20% and `deck` for about 77%. Both differ a lot by class: `deck` is missing for most class 2 and class 3 passengers.
Rows with a missing `deck` have a much lower median fare. So this is **not** MCAR.
Passengers with missing age survived **less often**. A missing indicator could help a survival model. That does **not** mean that a missing age caused anything.
We use all rows here only to **describe** the data. For a model, you would make these choices on training rows.
</details>

---

## Lesson 2 — Which way does the bias go? (cars, a simulation)
**Predict:** you hide `price` values more often for **expensive** cars. Will the mean of the visible prices be too high or too low? What if a coin decides?

```python
import numpy as np
import pandas as pd

cars = pd.read_csv("datasets/automobile.csv", na_values=["?"]).dropna(subset=["price"])
train = cars.iloc[np.random.default_rng(42).permutation(len(cars))[:121]]
price = train["price"]
rank = price.rank(pct=True).to_numpy()
print("true mean:", round(price.mean()))

for label, chance in [("coin (MCAR)", np.full(len(price), 0.4)),
                      ("expensive hidden more (MNAR)", 0.8 * rank),
                      ("cheap hidden more (MNAR)", 0.8 * (1 - rank))]:
    rng = np.random.default_rng(0)
    visible_means = [price[rng.random(len(price)) >= chance].mean() for _ in range(200)]
    print(f"{label:<30}mean of visible values: {np.mean(visible_means):.0f}")
```

<details><summary>Check after you try</summary>

With a coin, the mean of the visible values is **very close** to the truth on average (13,157 against 13,142).
When expensive values are hidden more often, it is **too low** (10,631). When cheap ones are hidden more often, it is **too high** (15,660).
Mean imputation would copy this wrong mean into every hole. Here you know the truth only because **you** made the holes.
</details>

---

## Lesson 3 — Fill and flag (Titanic)
**Predict:** after median filling of `age`, what happens to the standard deviation? What does the indicator column look like?

```python
import pandas as pd
from sklearn.impute import SimpleImputer

t = pd.read_csv("datasets/titanic.csv")
imputer = SimpleImputer(strategy="median", add_indicator=True)
result = imputer.fit_transform(t[["age", "fare"]])
print("fill values:", imputer.statistics_)
print("new shape:", result.shape, "| columns: age, fare, age_was_missing")
print("rows flagged:", int(result[:, 2].sum()))
print("std of age:", round(t["age"].std(), 2), "-> after filling", round(result[:, 0].std(ddof=1), 2))
print("values equal to the median:", (t["age"] == 28).sum(), "->", (result[:, 0] == 28).sum())
```

<details><summary>Check after you try</summary>

The median age is 28. The indicator is added only for `age`, because `fare` has no missing values: 177 rows are flagged.
The standard deviation **falls** (14.53 to 13.02), because 177 new values sit exactly at 28. The count at 28 jumps from 25 to 202.
</details>

---

## Lesson 4 — Does scaling help KNN and iterative imputation? (cars)
**Predict:** you hide 40% of `engine_size` and guess it back from six other columns. Will **scaled** columns give a smaller error than **raw** columns? What if you add a useless column with huge numbers?
(The noise column is **made up for practice**: random numbers around 10,000.)

```python
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cars = pd.read_csv("datasets/automobile.csv", na_values=["?"]).dropna(subset=["price"])
train = cars.iloc[np.random.default_rng(42).permutation(len(cars))[:121]]
real = ["engine_size", "curb_weight", "wheel_base", "width", "highway_mpg", "symboling", "height"]
table = train[real].astype(float).copy()
table["noise"] = np.random.default_rng(7).normal(10_000, 3_000, len(table))

print(f"{'columns':<28}{'KNN raw':>9}{'KNN scaled':>12}{'iter raw':>10}{'iter scaled':>13}")
for label, columns in [("7 real columns", real), ("7 real + 1 noise column", real + ["noise"])]:
    errors = {}
    for seed in range(20):
        hide = np.random.default_rng(seed).random(len(table)) < 0.4
        X = table[columns].copy()
        truth = X.loc[hide, "engine_size"].to_numpy()
        X.loc[hide, "engine_size"] = np.nan
        for name, imputer in [("KNN raw", KNNImputer(n_neighbors=5)),
                              ("KNN scaled", make_pipeline(StandardScaler(), KNNImputer(n_neighbors=5))),
                              ("iter raw", IterativeImputer(random_state=0)),
                              ("iter scaled", make_pipeline(StandardScaler(), IterativeImputer(random_state=0)))]:
            filled = imputer.fit_transform(X)
            if "scaled" in name:                                   # back to the original units
                filled = filled * imputer[0].scale_ + imputer[0].mean_
            errors.setdefault(name, []).append(np.sqrt(np.mean((filled[hide, 0] - truth) ** 2)))
    print(f"{label:<28}" + "".join(f"{np.mean(errors[k]):>{w}.1f}" for k, w in
                                    [("KNN raw", 9), ("KNN scaled", 12), ("iter raw", 10), ("iter scaled", 13)]))
```

<details><summary>Check after you try</summary>

On the real columns, scaling did **not** help KNN (28.3 raw against 30.1 scaled) and helped iterative imputation a little (26.4 against 25.3). The biggest raw column, `curb_weight`, is also the best clue for engine size, so the raw distance was not misleading.
With the useless noise column, raw KNN is worse (34.3, against 31.8 scaled), and the iterative imputer hardly changes (27.0 raw, 25.7 scaled).
Scaling is not a magic fix. It is a cheap habit that protects you when a column with big numbers is a poor clue. Check it, as you checked it here.
</details>

---

## Lesson 5 — Fill with car knowledge (cars)
**Predict:** will rules that use knowledge about cars beat "median + indicator" on validation?

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

cars = pd.read_csv("datasets/automobile.csv", na_values=["?"]).dropna(subset=["price"])
order = np.random.default_rng(42).permutation(len(cars))
train, val = cars.iloc[order[:121]], cars.iloc[order[121:161]]
features = ["curb_weight", "engine_size", "width", "highway_mpg", "compression_ratio",
            "normalized_losses", "bore", "stroke", "horsepower", "peak_rpm"]

make_median = train.groupby("make")["normalized_losses"].median()       # learned on train

def car_rules(part):
    X = part[features].copy()
    X["losses_missing"] = X["normalized_losses"].isna().astype(int)
    X["rotary"] = (part["engine_type"] == "rotor").astype(int)          # no bore or stroke exists
    X["normalized_losses"] = (X["normalized_losses"].fillna(part["make"].map(make_median))
                              .fillna(train["normalized_losses"].median()))
    for column in ["bore", "stroke", "horsepower", "peak_rpm"]:
        X[column] = X[column].fillna(train[column].median())
    return X

simple = SimpleImputer(strategy="median", add_indicator=True).fit(train[features])
for name, A, B in [("median + indicator", simple.transform(train[features]), simple.transform(val[features])),
                   ("car rules", car_rules(train), car_rules(val))]:
    model = LinearRegression().fit(A, train["price"])
    error = val["price"] - model.predict(B)
    print(f"{name:<20}val RMSE {np.sqrt(np.mean(error ** 2)):.0f}  MAE {error.abs().mean():.0f}")
```

<details><summary>Check after you try</summary>

They are **almost the same**: 3,707 for median + indicator and 3,726 for car rules (RMSE).
The rules make more **sense** (a rotary engine has no bore, so it gets its own flag; a rating can come from cars of the same make), but only a few validation cells are filled differently, so the score hardly moves.
Good reasons and a better score are two different things. Report both honestly.
</details>

---

## Lesson 6 — Is the winner real? (cars)
**Predict:** "iterative + indicator" had the best RMSE in the lesson. Will it still win if the 40 validation rows are re-sampled?

```python
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cars = pd.read_csv("datasets/automobile.csv", na_values=["?"]).dropna(subset=["price"])
order = np.random.default_rng(42).permutation(len(cars))
train, val = cars.iloc[order[:121]], cars.iloc[order[121:161]]
features = ["curb_weight", "engine_size", "width", "highway_mpg", "compression_ratio",
            "normalized_losses", "bore", "stroke", "horsepower", "peak_rpm"]

def errors(imputer):
    imputer.fit(train[features])
    model = LinearRegression().fit(imputer.transform(train[features]), train["price"])
    return (val["price"] - model.predict(imputer.transform(val[features]))).to_numpy()

best = errors(make_pipeline(StandardScaler(), IterativeImputer(random_state=0, add_indicator=True)))
others = {"median": errors(SimpleImputer(strategy="median")),
          "median + indicator": errors(SimpleImputer(strategy="median", add_indicator=True))}
for name, other in others.items():
    rng = np.random.default_rng(0)
    differences = []
    for _ in range(2_000):
        rows = rng.integers(0, len(val), len(val))             # the same rows for both models
        differences.append(np.sqrt(np.mean(best[rows] ** 2)) - np.sqrt(np.mean(other[rows] ** 2)))
    low, high = np.percentile(differences, [5, 95])
    print(f"(iterative + indicator) minus ({name})")
    print(f"  middle 90%: {low:.0f} to {high:.0f} | iterative wins in {np.mean(np.array(differences) < 0):.2f} of re-samples")
```

<details><summary>Check after you try</summary>

Against **median**, the range is about **−331 to −23**. It does not include 0, and iterative + indicator wins in about 97% of re-samples.
Against **median + indicator**, the range is about **−64 to +20** (it wins in about 80%). It includes 0, so the gain is **not certain**, and it is at most a few dozen dollars on an RMSE of about 3,700.
Most of the lead over plain median comes from the **indicator**, not from the smarter fill.
We also chose this winner after seeing the scores, and 40 rows is a small exam, so treat such small differences with care.
</details>

---

## Lesson 7 — Three outlier rules on one column (Titanic fares)
**Predict:** fares are very skewed. Which rule will flag the most passengers: IQR, `|z| > 3` or the modified z-score? What does winsorizing do to the largest fare?

```python
import numpy as np
import pandas as pd
from scipy.stats.mstats import winsorize

fare = pd.read_csv("datasets/titanic.csv")["fare"]
q1, q3 = fare.quantile([0.25, 0.75])
iqr_flag = (fare < q1 - 1.5 * (q3 - q1)) | (fare > q3 + 1.5 * (q3 - q1))
z = (fare - fare.mean()) / fare.std()
mad = (fare - fare.median()).abs().median()
modified = 0.6745 * (fare - fare.median()) / mad
print("flags:  IQR", iqr_flag.sum(), "| |z| > 3:", (z.abs() > 3).sum(),
      "| |modified z| > 3.5:", (modified.abs() > 3.5).sum())

capped = fare.clip(fare.quantile(0.01), fare.quantile(0.99))
by_count = np.asarray(winsorize(fare.to_numpy(), limits=[0.01, 0.01]))
print("max fare:", round(fare.max(), 2), "| percentile cap:", round(capped.max(), 2),
      "| winsorize by count:", round(by_count.max(), 2))
print("mean:", round(fare.mean(), 2), "-> capped", round(capped.mean(), 2))
```

<details><summary>Check after you try</summary>

The modified z-score flags the most (**160**), then IQR (**116**), then `|z| > 3` (**20**).
In skewed data, many large fares are **normal first-class fares**, not errors. A rule flags; **you** decide.
The largest fare, 512.33, is capped to about 249 by percentile and about 262 by count. With many rows, the two ways are closer than in the tiny lesson example, but they are still not equal.
</details>

---

## Final task — answer a teammate
A teammate says: **"I deleted every row with a missing value and every IQR outlier, from all the data, before the split. The validation RMSE became much better!"**

Write 4 sentences:
1. What is wrong with deleting outliers from the validation data?
2. What happens at prediction time with a row that has a missing value?
3. What could deleting rows do under MAR or MNAR?
4. What would you do instead?

Put your answer in [results_log.md](results_log.md).
