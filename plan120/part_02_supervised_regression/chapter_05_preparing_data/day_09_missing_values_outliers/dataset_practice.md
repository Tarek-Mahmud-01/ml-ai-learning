# Day 9 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| `datasets/ames_houses.csv` | one house sale in Ames, Iowa | OpenML `house_prices` |
| `datasets/titanic.csv` | one passenger | seaborn example data (the same file as Day 2) |

In the house lessons we use the lesson split: 1,022 training and 219 validation rows. We do not use the test rows.
Read the house file with `keep_default_na=False, na_values=[""]` (lesson section 2).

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

## Lesson 2 — Which way does the bias go? (houses, a simulation)
**Predict:** you hide `SalePrice` values more often for **expensive** houses. Will the mean of the visible prices be too high or too low? What if a coin decides?

```python
import numpy as np
import pandas as pd

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
train = houses.iloc[np.random.default_rng(42).permutation(len(houses))[:1022]]
price = train["SalePrice"]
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

With a coin, the mean of the visible values is **very close** to the truth on average.
When expensive values are hidden more often, it is **too low**. When cheap ones are hidden more often, it is **too high**.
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

## Lesson 4 — The scaling trap of iterative imputation (houses)
**Predict:** will a `BayesianRidge` model guess living area equally well with raw and with scaled columns?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
order = np.random.default_rng(42).permutation(len(houses))
train, val = houses.iloc[order[:1022]], houses.iloc[order[1022:1241]]
others = ["OverallQual", "YearBuilt", "TotalBsmtSF", "GarageCars", "LotArea", "FullBath"]

for name, model in [("LinearRegression", LinearRegression()),
                    ("BayesianRidge, raw columns", BayesianRidge()),
                    ("BayesianRidge, scaled columns", make_pipeline(StandardScaler(), BayesianRidge()))]:
    model.fit(train[others], train["GrLivArea"])
    error = val["GrLivArea"] - model.predict(val[others])
    print(f"{name:<31}error of the guess (RMSE): {np.sqrt(np.mean(error ** 2)):.0f} sq ft")
```

<details><summary>Check after you try</summary>

No. On raw columns the error is about **522** sq ft. On scaled columns it is about **374**, the same as plain linear regression.
`BayesianRidge` is the default model inside `IterativeImputer`. It shrinks weights, and shrinking treats a column in thousands very differently from a column from 1 to 10.
Day 14 explains shrinking.
</details>

---

## Lesson 5 — Fill with house knowledge (houses)
**Predict:** will rules that use knowledge about houses beat "median + indicator" on validation?

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
order = np.random.default_rng(42).permutation(len(houses))
train, val = houses.iloc[order[:1022]], houses.iloc[order[1022:1241]]
features = ["GrLivArea", "OverallQual", "YearBuilt", "TotalBsmtSF", "GarageCars",
            "LotArea", "FullBath", "LotFrontage", "MasVnrArea", "GarageYrBlt"]

area_median = train.groupby("Neighborhood")["LotFrontage"].median()       # learned on train

def house_rules(part):
    X = part[features].copy()
    X["frontage_missing"] = X["LotFrontage"].isna().astype(int)
    X["no_garage"] = X["GarageYrBlt"].isna().astype(int)
    X["LotFrontage"] = (X["LotFrontage"].fillna(part["Neighborhood"].map(area_median))
                        .fillna(train["LotFrontage"].median()))
    X["MasVnrArea"] = X["MasVnrArea"].fillna(0)
    X["GarageYrBlt"] = X["GarageYrBlt"].fillna(X["YearBuilt"])
    return X

simple = SimpleImputer(strategy="median", add_indicator=True).fit(train[features])
for name, A, B in [("median + indicator", simple.transform(train[features]), simple.transform(val[features])),
                   ("house rules", house_rules(train), house_rules(val))]:
    model = LinearRegression().fit(A, train["SalePrice"])
    error = val["SalePrice"] - model.predict(B)
    print(f"{name:<20}val RMSE {np.sqrt(np.mean(error ** 2)):.0f}  MAE {error.abs().mean():.0f}")
```

<details><summary>Check after you try</summary>

They are **almost the same**: 34,493 for median + indicator and 34,501 for house rules (RMSE).
The rules make more **sense** (a missing garage is not an average garage), but these columns have little effect on this linear model's score.
Good reasons and a better score are two different things. Report both honestly.
</details>

---

## Lesson 6 — Is the winner real? (houses)
**Predict:** "iterative + indicator" had the best RMSE in the lesson. Will it still win if the 219 validation rows are re-sampled?

```python
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
order = np.random.default_rng(42).permutation(len(houses))
train, val = houses.iloc[order[:1022]], houses.iloc[order[1022:1241]]
features = ["GrLivArea", "OverallQual", "YearBuilt", "TotalBsmtSF", "GarageCars",
            "LotArea", "FullBath", "LotFrontage", "MasVnrArea", "GarageYrBlt"]

def errors(imputer):
    imputer.fit(train[features])
    model = LinearRegression().fit(imputer.transform(train[features]), train["SalePrice"])
    return (val["SalePrice"] - model.predict(imputer.transform(val[features]))).to_numpy()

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

Against **median**, the range is about **−721 to +32**. It includes 0. Iterative + indicator wins in about 94% of re-samples, **not** in all.
Against **median + indicator**, the range is about **−281 to −13** (it wins in about 97%). It does not include 0, but the gain is only a few hundred dollars **or less**.
"Probably a little better" and "better enough to matter" are two different questions.
We also chose this winner after seeing the scores, so treat such small differences with care.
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
