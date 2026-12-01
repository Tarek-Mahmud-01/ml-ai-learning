# Day 11 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| `california_housing.csv` | one small area of California (a block group), 1990 census | scikit-learn `fetch_california_housing` |
| wine | one wine sample | built into scikit-learn (`load_wine`) |
| diabetes | one patient | built into scikit-learn (`load_diabetes`) |

Test rows are never used here.

---

## Lesson 1 — Look at the ranges first
**Predict:** which California feature has the widest range?

```python
import numpy as np
import pandas as pd

data = pd.read_csv("datasets/california_housing.csv")
train = data.iloc[np.random.default_rng(42).permutation(len(data))[:14448]]
print(train.describe().T[["min", "50%", "max", "std"]].round(2).to_string())
```

<details><summary>Check after you try</summary>

`Population` runs from 3 to 35,682, with a std of about 1,145. Every other column has a std below 13. In a raw distance, `Population` decides almost everything. Also look at `AveOccup`: its median is under 3, but its maximum is above 1,000.
</details>

---

## Lesson 2 — One extreme value and four scalers
**Predict:** after min-max scaling, where are the middle 98 % of the `AveOccup` values?

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

data = pd.read_csv("datasets/california_housing.csv")
train = data.iloc[np.random.default_rng(42).permutation(len(data))[:14448]]
column = train[["AveOccup"]]

versions = {"min-max": MinMaxScaler().fit_transform(column)[:, 0],
            "standard": StandardScaler().fit_transform(column)[:, 0],
            "robust": RobustScaler().fit_transform(column)[:, 0],
            "log1p, then standard": StandardScaler().fit_transform(np.log1p(column))[:, 0]}
for name, values in versions.items():
    low, high = np.percentile(values, [1, 99])
    print(f"{name:<22} middle 98%: {low:7.3f} to {high:7.3f}    largest value: {values.max():8.1f}")
```

<details><summary>Check after you try</summary>

With **min-max**, 98 % of the areas are squeezed between **0.001 and 0.004**, because one value takes the top of the range. **Standard** puts them between −0.13 and 0.19, which is very narrow for a column whose standard deviation is now 1. **Robust** spreads the middle well, but the extreme value becomes about **1,453**. Of these four, only the **log** brings the extreme value much closer to the others (about 27).
</details>

---

## Lesson 3 — A regression with SVR, with and without scaling
**Predict:** can an unscaled model be worse than the baseline (RMSE 1.1496)?

SVR is the regression version of SVM. This block needs more time than the others.

```python
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR

data = pd.read_csv("datasets/california_housing.csv")
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:14448]], data.iloc[rows[14448:17544]]
X_train, X_val = train.drop(columns="MedHouseVal"), val.drop(columns="MedHouseVal")

print(f"baseline {np.sqrt(np.mean((val.MedHouseVal - train.MedHouseVal.mean()) ** 2)):.4f}")
for name, step in [("none", "passthrough"), ("standard", StandardScaler()), ("robust", RobustScaler())]:
    pred = make_pipeline(step, SVR()).fit(X_train, train.MedHouseVal).predict(X_val)
    print(f"SVR, {name:<9} {np.sqrt(np.mean((val.MedHouseVal - pred) ** 2)):.4f}")
```

<details><summary>Check after you try</summary>

Yes. Raw SVR scores **1.1629**, which is **worse** than guessing the mean (1.1496). Standard scaling gives **0.5802**. Robust gives **0.6511**, clearly weaker than standard here. For KNN, robust was a little better than standard. So the best scaler also depends on the **model**.
</details>

---

## Lesson 4 — The surprising tree
**Predict:** does min-max scaling give a tree exactly the same predictions on its training rows?

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor

data = pd.read_csv("datasets/california_housing.csv")
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:14448]], data.iloc[rows[14448:17544]]
features = [c for c in data.columns if c != "MedHouseVal"]


def predictions(columns, scaler):
    a, b = train[columns].to_numpy(), val[columns].to_numpy()
    if scaler is not None:
        scaler.fit(a)
        a, b = scaler.transform(a), scaler.transform(b)
    tree = DecisionTreeRegressor(max_depth=8, random_state=42).fit(a, train.MedHouseVal)
    return tree.predict(a), tree.predict(b)


for label, columns in [("all 8 features", features), ("without AveOccup", [c for c in features if c != "AveOccup"])]:
    raw_train, raw_val = predictions(columns, None)
    for name, scaler in [("standard", StandardScaler()), ("min-max", MinMaxScaler())]:
        new_train, new_val = predictions(columns, scaler)
        print(f"{label:<17}{name:<9} changed predictions: training {int((~np.isclose(raw_train, new_train)).sum()):>4}"
              f"   validation {int((~np.isclose(raw_val, new_val)).sum()):>4}"
              f"   validation RMSE {np.sqrt(np.mean((val.MedHouseVal - new_val) ** 2)):.4f}")

occupancy = np.unique(train.AveOccup)
squeezed = ((occupancy - occupancy.min()) / (occupancy.max() - occupancy.min())).astype(np.float32)
print("neighbouring AveOccup values closer than 0.0000001 after min-max:", int((np.diff(squeezed) <= 1e-7).sum()))
```

<details><summary>Check after you try</summary>

With all features, min-max changes **800** training predictions. Without `AveOccup`, it changes **no** training prediction. The reason is inside the library: scikit-learn's tree treats two feature values that differ by **0.0000001 or less** as the same value (the constant `FEATURE_THRESHOLD` in its source code). Min-max squeezes `AveOccup` so much that thousands of neighbouring values become that close. The RMSE hardly changes. So "trees ignore scaling" is true **in the idea**, and almost true in the computer.
</details>

---

## Lesson 5 — Min-max, max-abs and a log without scaling
**Predict:** is a log alone enough for KNN?

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MaxAbsScaler, MinMaxScaler

data = pd.read_csv("datasets/california_housing.csv")
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:14448]], data.iloc[rows[14448:17544]]
X_train, X_val = train.drop(columns="MedHouseVal"), val.drop(columns="MedHouseVal")
skewed = ["MedInc", "AveRooms", "AveBedrms", "Population", "AveOccup"]
log_only = ColumnTransformer([("log", FunctionTransformer(np.log1p), skewed)], remainder="passthrough")

for name, step in [("min-max", MinMaxScaler()), ("max-abs", MaxAbsScaler()), ("log1p, no scaling", log_only)]:
    pred = make_pipeline(step, KNeighborsRegressor(10)).fit(X_train, train.MedHouseVal).predict(X_val)
    print(f"{name:<20} validation RMSE {np.sqrt(np.mean((val.MedHouseVal - pred) ** 2)):.4f}")
```

<details><summary>Check after you try</summary>

Min-max gives **0.6133**, max-abs **0.7325**, and a log without scaling **0.6955**. The log shortens the tails, but the columns still have different widths. **Max-abs** is weak here. All longitudes lie between about −124 and −114, so after dividing by the largest size they all fall between −1 and about −0.92. This part of the location almost disappears from the distance. Columns with one huge value are squeezed too.
</details>

---

## Lesson 6 — Check what a transform did
**Predict:** you power-transform all 8 columns, latitude and longitude too. After the change, how far is the smallest longitude value from the largest one?

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, StandardScaler

data = pd.read_csv("datasets/california_housing.csv")
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:14448]], data.iloc[rows[14448:17544]]
X_train, X_val = train.drop(columns="MedHouseVal"), val.drop(columns="MedHouseVal")

changed = PowerTransformer().fit_transform(X_train)
lon = X_train.columns.get_loc("Longitude")
print(f"raw longitude:    smallest {X_train.Longitude.min()}   largest {X_train.Longitude.max()}")
print(f"after the change: largest minus smallest = {np.ptp(changed[:, lon]):.0e}")

skewed = ["MedInc", "AveRooms", "AveBedrms", "Population", "AveOccup"]
only_skewed = make_pipeline(ColumnTransformer([("p", PowerTransformer(), skewed)], remainder="passthrough"),
                            StandardScaler())
without_lon = make_pipeline(ColumnTransformer([("drop", "drop", ["Longitude"])], remainder="passthrough"),
                            PowerTransformer())

for name, step in [("power on all 8 columns", PowerTransformer()),
                   ("power on 7, Longitude removed", without_lon),
                   ("power on 5 skewed, then standard", only_skewed),
                   ("quantile (normal) on all", QuantileTransformer(output_distribution="normal", random_state=42))]:
    pred = make_pipeline(step, KNeighborsRegressor(10)).fit(X_train, train.MedHouseVal).predict(X_val)
    print(f"{name:<34} validation RMSE {np.sqrt(np.mean((val.MedHouseVal - pred) ** 2)):.4f}")
```

<details><summary>Check after you try</summary>

The range of `Longitude` is practically **zero**. The code prints a number like `3e-14`, which means 0.00000000000003. The raw values go from −124.35 to −114.47. The library chose λ ≈ 8 for this column, and with that λ all results are almost the same number. sklearn then treats the column as constant. **No warning appears.**

That is why "power on all 8 columns" (**0.6235**) has exactly the same score as "Longitude removed" (**0.6235**). Power on only the 5 skewed columns gives **0.5801**. The quantile version gives **0.5750**, although it changes all columns, because it does not flatten `Longitude`. So the lesson is: **look at the output of every transform**, and then **measure**.
</details>

---

## Lesson 7 — The diabetes data (Day 1 split)
**Predict:** does scaling help KNN on the diabetes data? Its raw features have different units.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

frame = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = frame.iloc[order[:309]], frame.iloc[order[309:375]]
X_train, X_val = train.drop(columns="target"), val.drop(columns="target")

print(X_train.std().round(2).to_string())
print(f"baseline (training mean {train.target.mean():.2f}): RMSE {np.sqrt(np.mean((val.target - train.target.mean()) ** 2)):.2f}")
for name, model in [("raw", KNeighborsRegressor(10)),
                    ("standardised", make_pipeline(StandardScaler(), KNeighborsRegressor(10)))]:
    pred = model.fit(X_train, train.target).predict(X_val)
    print(f"KNN {name:<13} RMSE {np.sqrt(np.mean((val.target - pred) ** 2)):.2f}")
```

<details><summary>Check after you try</summary>

Raw KNN scores **59.42** and standardised KNN **52.77**. Both beat the baseline of **75.30**. The gain is smaller than on California, because here the widths are less extreme (the largest std is about 34). The validation set has only **66** patients, so part of a few points of difference can come from chance.
</details>

---

## Final task — choose a plan
For each model, say **what you would do** to the features and why:

1. A KNN model on house data with price in dollars, rooms and year built.
2. A decision tree on the same data.
3. A Lasso model with income and age.
4. A linear regression where one feature is "number of website visits" with a very long right tail.

Then write 3 sentences for a manager: why did the KNN error fall from 1.07 to 0.58 on the California data, and does this prove that scaling always helps?

Put your answers in [results_log.md](results_log.md).
