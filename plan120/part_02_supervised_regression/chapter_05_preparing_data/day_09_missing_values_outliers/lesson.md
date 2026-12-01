# Day 9 — Missing values and outliers

[← Day page](README.md)

On Day 2 you **found** missing values and outliers. Today you **handle** them, and you **measure** what each choice does to a model.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

---

## 1. The idea

**Story.** You collect house data to predict the sale price. For some houses, nobody wrote down the street frontage.
One house is huge but sold very cheaply. Is that a typing error? Or a real, strange sale?

- **Definition:** a **missing value** is a cell with **no recorded value**. Python usually shows it as `NaN` ("not a number").
- **Definition:** an **outlier** is a value (or a row) **far from most of the others**. It is **not automatically wrong** (Day 2).

Many models cannot even start with a missing value. scikit-learn's `LinearRegression` stops with the error `Input X contains NaN.`
Some tree models accept missing values. You still need to understand **why** they are missing.

**Quick check:** is a house with 12 rooms surely an error?

**Interview answer:**
> "Many models cannot use missing values directly, so I must handle them. Outliers are unusual values that may be errors or real signals, so I investigate before changing them."

---

## 2. Look first: where are values missing?

**Data:** the Ames house prices data (Ames, Iowa, USA). One row is one house sale. The target is `SalePrice` in US dollars.
We split once: **1,022 training, 219 validation and 219 test rows**. We never look at the test rows.
All choices today use the **training rows**; validation only gives scores.

```python
import numpy as np
import pandas as pd

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
order = np.random.default_rng(42).permutation(len(houses))
train = houses.iloc[order[:1022]]

missing = train.isna().sum()
table = pd.DataFrame({"missing": missing, "percent": (missing / len(train) * 100).round(1)})
print(table[table["missing"] > 0].sort_values("missing", ascending=False).to_string())

no_year = train["GarageYrBlt"].isna()
print("\nrows with no garage year:", no_year.sum(),
      "| of these, houses with 0 garage cars:", (train.loc[no_year, "GarageCars"] == 0).sum())

default = pd.read_csv("datasets/ames_houses.csv").iloc[order[:1022]]    # the same training rows
print("MasVnrType missing, training rows: our read", train["MasVnrType"].isna().sum(),
      "| default read", default["MasVnrType"].isna().sum())
```
```output
             missing  percent
LotFrontage      182     17.8
GarageYrBlt       60      5.9
GarageType        60      5.9
MasVnrArea         6      0.6
MasVnrType         6      0.6
Electrical         1      0.1

rows with no garage year: 60 | of these, houses with 0 garage cars: 60
MasVnrType missing, training rows: our read 6 | default read 610
```

### Two important lessons from this output
**1. Some "missing" means "does not exist".** All 60 houses with no garage year have **no garage**. The data description also says that `NA` in columns such as `GarageType` means "No Garage".
A "typical year" for a garage that does not exist makes little sense.

**2. A library can create missing values.** In `MasVnrType` (type of stone or brick covering on the walls), the word `None` is a **real answer**: no covering.
With default settings, `pandas.read_csv` reads the text `None` as missing. In the training rows, that turns 6 missing values into 610. So we read with `keep_default_na=False` and `na_values=[""]`: only empty cells are missing.

**Quick check:** which pandas setting stops the word `None` from becoming `NaN`?

**Interview answer:**
> "First I count missing values per column and read the data description. Missing can mean 'unknown', 'not applicable' or a loading mistake, and each needs a different action."

---

## 3. Why is it missing? MCAR, MAR and MNAR

| Type | Full name | The chance that a value is missing depends on... | Example (a story) |
|---|---|---|---|
| **MCAR** | missing completely at random | **nothing** in the data | a sensor battery fails at random moments |
| **MAR** | missing at random | only things we **can see** | older houses have fewer records, and we know the age |
| **MNAR** | missing not at random | the **missing value itself** (or something unseen), even after using what we see | people with very high income refuse to tell their income |

The name "MAR" is confusing. It does **not** mean "random". It means: **after you know the observed columns**, the missing part is random.

### By hand (made-up numbers)
Sizes of 6 houses: small houses `10, 20, 30` and large houses `40, 50, 60`. The true mean is **35**.

| Case | What is hidden | Mean of what you see | Fill each hidden value with its **group** mean |
|---|---|---|---|
| MCAR | a coin chooses | right **on average** over many coin runs | not needed to remove bias |
| MAR | large houses are hidden more often. Here 40 and 60 | (10+20+30+50)/4 = **27.5** | large group mean 50 → mean of all six = **35** |
| MNAR | the biggest values are hidden: 50 and 60 | (10+20+30+40)/4 = **25** | large group mean 40 → **30**: still too low |

(The MAR numbers come out exact only because I chose them so. When the chance of missing depends **only on the group**, group filling is about right **on average**.)

### Can we find the type from data?
- You **can** find evidence **against MCAR**: rows with and without a value look different in other columns.
- You **cannot** prove MAR against MNAR from the data alone, because the difference is in the values you **do not have**. You need knowledge about how the data was collected.

`LotFrontage` is "linear feet of street connected to property". Is it missing completely at random? We use a t-test (Day 8).

```python
import numpy as np
import pandas as pd
from scipy import stats

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
train = houses.iloc[np.random.default_rng(42).permutation(len(houses))[:1022]]
gone = train["LotFrontage"].isna()

a, b = train.loc[gone, "LotArea"], train.loc[~gone, "LotArea"]
print(f"median lot area: frontage missing {a.median():.0f}, frontage present {b.median():.0f}")
print(f"t-test of mean lot area, p = {stats.ttest_ind(a, b, equal_var=False).pvalue:.1e}")
print("share missing by lot position:")
print(gone.groupby(train["LotConfig"]).mean().round(3).to_string())
```
```output
median lot area: frontage missing 10910, frontage present 9226
t-test of mean lot area, p = 6.6e-05
share missing by lot position:
LotConfig
Corner     0.266
CulDSac    0.556
FR2        0.250
FR3        0.000
Inside     0.121
```

(`CulDSac` is a house at the closed end of a street. `FR2` and `FR3` touch a street on 2 or 3 sides.)

Frontage is missing for **56%** of cul-de-sac lots but only **12%** of inside lots. Also, lots with missing frontage are **larger**. So **MCAR is not believable**.
MAR may be reasonable if lot position and size explain it. We cannot rule out MNAR.

**Quick check:** people who weigh more skip the "weight" question more often, even among people of the same age and height. Which type?

**Interview answer:**
> "MCAR means missingness is unrelated to the data, MAR means it depends only on observed variables, and MNAR means it still depends on the missing value. I can find evidence against MCAR, but data alone cannot separate MAR from MNAR."

---

## 4. Drop, or fill with one number

### Drop
| Option | When it may be reasonable | Risk |
|---|---|---|
| **drop rows** (called **listwise deletion**) | very few rows, and missingness unrelated to the target | you lose data; under MAR or MNAR the remaining rows can be **biased** |
| **drop the column** | mostly missing and not useful | you may lose a signal |

A key point: **you cannot drop a row at prediction time.** A new house with no frontage still needs a price.

### Impute
**Definition:** to **impute** means to **fill a missing value with an estimate**.

| Method | Equation or rule | Good when | Careful |
|---|---|---|---|
| **mean** | `x̂ = x̄`, the mean of the **observed training** values | roughly symmetric numbers | pulled by outliers |
| **median** | the middle observed value | skewed numbers, outliers | ignores other columns |
| **mode** | the most frequent value | **categories**, a few distinct values | for continuous numbers it is often meaningless |
| **constant** | a fixed value, or the label "Unknown" | "does not exist" cases | a fake number such as 0 can mislead a linear model |

**By hand:** values `2, 4, ?, 8, 100`. Mean of the observed: `114 / 4 = 28.5`. Median: `(4 + 8) / 2 = 6`. The outlier 100 pulls only the mean.

**Mean filling makes data look less varied.** Values `2, 4, ?, 8, 10`: the observed mean is 6.

```text
observed 2, 4, 8, 10:      variance = (16 + 4 + 4 + 16) / 3 = 13.33
filled   2, 4, 6, 8, 10:   variance = (16 + 4 + 0 + 4 + 16) / 4 = 10.00
```

It can also **weaken the link** with other columns. The picture shows the spike that mean filling makes.

![LotFrontage before and after mean filling](plots/mean_fill.png)

### From scratch, then the library (fit on train only)
**Fit** = learn the fill value from **training** rows. **Transform** = use that same value on any rows.

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
order = np.random.default_rng(42).permutation(len(houses))
train, val = houses.iloc[order[:1022]], houses.iloc[order[1022:1241]]
column = "LotFrontage"

fill = train[column].dropna().median()                # fit: training rows only
ours = val[column].fillna(fill).to_numpy()            # transform: validation rows
imputer = SimpleImputer(strategy="median").fit(train[[column]])
library = imputer.transform(val[[column]]).ravel()
print("fill value:", fill, "| same as sklearn:", np.allclose(ours, library))

filled = train[column].fillna(train[column].mean())
print(f"std: observed {train[column].std():.2f} -> after mean fill {filled.std():.2f}")
print(f"r with LotArea: observed {train[column].corr(train['LotArea']):.3f} -> "
      f"after mean fill {filled.corr(train['LotArea']):.3f}")
mode = train["Electrical"].mode()[0]
print("mode of Electrical (a category):", mode)
```
```output
fill value: 69.0 | same as sklearn: True
std: observed 24.52 -> after mean fill 22.23
r with LotArea: observed 0.610 -> after mean fill 0.486
mode of Electrical (a category): SBrkr
```

**Quick check:** training values are `1, 2, 9`. A validation cell is missing. What does a **mean** imputer put there?

**Interview answer:**
> "Simple imputation fills with the training mean, median or mode. It is fast and clear, but it reduces variance and can weaken relationships between columns."

---

## 5. Smarter filling: KNN and iterative imputation

Both use the **other columns** to make a better guess.

### KNN imputation
**Definition:** **KNN** (k nearest neighbours) imputation finds the **k most similar rows** and takes the **average of their values**.

**By hand** (made-up rows; the third column is missing for D), with k = 2:

| House | x₁ | x₂ | x₃ | distance to D using x₁, x₂ |
|---|---|---|---|---|
| A | 1 | 2 | 10 | √(0.5² + 0.5²) = **0.71** |
| B | 2 | 3 | 12 | √(0.5² + 0.5²) = **0.71** |
| C | 8 | 9 | 30 | √(6.5² + 6.5²) = **9.19** |
| D | 1.5 | 2.5 | **?** | |

The two nearest are A and B: fill = `(10 + 12) / 2 = 11`.
(scikit-learn rescales distances when a value is missing; here that does not change the order.)

**Scale first.** With lot area (thousands) and bathrooms (1 to 3), the distance is almost only lot area. Standardise the columns first (the z-score of Day 2; Day 11 teaches scaling fully).

### Iterative imputation
**Definition:** **iterative imputation** predicts each column that has missing values **from the other columns**, using a model, and **repeats**.

```text
1. first fill every hole with a simple value
2. take one column with holes: train a model on rows where it is known, predict its holes
3. do the same for the next column
4. repeat the rounds until the values stop changing much
```

**By hand** (one column, one step): `x₁ = 1, 2, 3, 4` and `x₂ = 2, 4, ?, 8`. The known rows lie on `x₂ = 2 × x₁`, so the fill is **6**. Mean filling would give 4.67.

```python
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import LinearRegression

rows = np.array([[1, 2, 10], [2, 3, 12], [8, 9, 30], [1.5, 2.5, np.nan]])
print("KNN fill:", KNNImputer(n_neighbors=2).fit_transform(rows)[3, 2])
line = np.array([[1, 2], [2, 4], [3, np.nan], [4, 8]])
imputer = IterativeImputer(estimator=LinearRegression())
print("iterative fill:", imputer.fit_transform(line)[2, 1].round(3))
```
```output
KNN fill: 11.0
iterative fill: 6.0
```

scikit-learn marks `IterativeImputer` as **experimental**, so you must import `enable_iterative_imputer` first.

**A trap.** The default model inside `IterativeImputer` is `BayesianRidge`. It **shrinks weights**, so **column scales matter**.
In a test that guesses living area from six other columns, its validation error was **522** sq ft on raw columns and **374** on scaled columns (dataset practice, lesson 4).
So with the house data, **we put `StandardScaler` before KNN and iterative imputers**, and fit both on training rows.

**Quick check:** why does KNN imputation need scaled columns?

**Interview answer:**
> "KNN imputation averages the most similar rows, and iterative imputation predicts each incomplete column from the others. Both can use relationships between columns, cost more, and are sensitive to scaling."

---

## 6. The missing indicator

**Definition:** a **missing indicator** is a **new 0/1 column**: 1 where the original value was missing.

```text
frontage          65     ?     80            filled (median)    65   72.5   80
                                     →       was_missing         0     1     0
```

**Why:** the model can learn that "missing" houses behave differently. This can help when missingness carries information (including some MNAR cases).
**Careful:** it may learn a habit of data collection that changes later. And it does **not** repair the bias of the filled value.

In scikit-learn: `SimpleImputer(add_indicator=True)`. By default it adds an indicator only for columns that had missing values **during fit**.

**Quick check:** a column is never missing in training but is missing in production. Will the default settings create an indicator for it?

**Interview answer:**
> "A missing indicator keeps the information that a value was absent. I add it next to the imputed value and check on validation data whether it helps."

---

## 7. Finding outliers

### The IQR fence (Day 2)
```text
IQR = Q3 − Q1          outlier if   x < Q1 − 1.5×IQR   or   x > Q3 + 1.5×IQR
```

### The z-score, and how it can hide an outlier
```text
z = (x − x̄) / s          a common flag: |z| > 3
```

**By hand:** values `1, 2, 3, 4, 100`. Mean 22. Squared distances: 441, 400, 361, 324, 6084. Their sum is 7610, so `s = √(7610/4) = 43.62`.

```text
z of 100 = (100 − 22) / 43.62 = 1.79          NOT flagged!
IQR rule: Q1 = 2, Q3 = 4, fences −1 and 7     flagged
```

The outlier **pulls the mean** and **blows up the std**. This is called **masking**.
In fact, with sample std, no value in a sample of n can have `|z|` above `(n − 1)/√n`. For n = 5 that is 1.79. You need **at least 11 values** before `|z| > 3` is even possible.

### The modified z-score
It uses the **median** and the **MAD** (median absolute deviation), which outliers hardly move.

```text
MAD = median( |xᵢ − median| )           M = 0.6745 × (x − median) / MAD           a common flag: |M| > 3.5
```

**By hand:** median 3; distances `2, 1, 0, 1, 97`; MAD = 1. `M of 100 = 0.6745 × 97 / 1 = 65.4` → flagged.
If more than half of the values are equal, MAD is 0 and this score cannot be used.

(`0.6745` makes MAD comparable to a std for normal data. The limits 3 and 3.5 are habits, not laws.)

### On the training data
```python
import numpy as np
import pandas as pd

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
train = houses.iloc[np.random.default_rng(42).permutation(len(houses))[:1022]]
columns = ["GrLivArea", "TotalBsmtSF", "LotArea", "LotFrontage", "MasVnrArea"]
x = train[columns]

q1, q3 = x.quantile(0.25), x.quantile(0.75)
iqr_flag = (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))
z_flag = ((x - x.mean()) / x.std()).abs() > 3
print(pd.DataFrame({"IQR rule": iqr_flag.sum(), "|z| > 3": z_flag.sum()}).to_string())
print("rows with any flag:  IQR", iqr_flag.any(axis=1).sum(), " z", z_flag.any(axis=1).sum())
print("\nhouses with more than 4000 sq ft of living area:")
big = train[train["GrLivArea"] > 4000]
print(big[["Id", "GrLivArea", "OverallQual", "SalePrice", "SaleCondition"]].to_string(index=False))
```
```output
             IQR rule  |z| > 3
GrLivArea          19       10
TotalBsmtSF        41        6
LotArea            68       14
LotFrontage        57        7
MasVnrArea         59       18
rows with any flag:  IQR 188  z 43

houses with more than 4000 sq ft of living area:
  Id  GrLivArea  OverallQual  SalePrice SaleCondition
 692       4316           10     755000        Normal
1299       5642           10     160000       Partial
```

![Living area and sale price, with the two very large houses marked](plots/giant_houses.png)

- The IQR rule flags **188 rows**, 18% of the training data. Most are probably normal large houses or lots. Skewed columns, and columns with many zeros (`MasVnrArea`), get many flags.
- The two giants are interesting. One sold for 755,000: **expensive and large**. The other is the **largest** house in the training rows, with top quality (10), but it sold for only 160,000.
  Its `SaleCondition` is `Partial`: the description says the "home was not completed when last assessed".

The second house is unusual as a **combination** of size and price. A rule that checks one column at a time sees only its size.

**Quick check:** for n = 10, can any value have a z-score above 3 (sample std)?

**Interview answer:**
> "I use the IQR fence, z-scores or the modified z-score with the median and MAD. Z-scores can miss outliers because the outlier changes the mean and std. I also look at plots of several columns together."

---

## 8. What to do with an outlier

| Action | When | Careful |
|---|---|---|
| **correct** it | you can **confirm** an error | do not guess a "nicer" value |
| **mark as missing** | clearly impossible, and the true value is unknown | then impute |
| **keep** it | it is real and the model must handle it | one row can pull a least-squares line strongly |
| **remove** from training | it is not the kind of case you want to model (a clear rule you can state in advance) | never delete only to get a better score |
| **cap** it (**winsorize**) | extreme values distort the model | changes real values; caps come from **train** |
| **transform** (log) or use a robust model | long tails | Day 11 teaches transforms |

**Definition:** **winsorizing** replaces the most extreme values with a **less extreme limit**. The row stays.

**By hand** (made-up values `2, 3, 4, 5, 6, 7, 8, 9, 10, 100`, limits 10% on each side). There are two common ways:

| Way | Low limit, high limit | Result | Mean (was 15.4) |
|---|---|---|---|
| by **count**: replace 1 value on each side with its neighbour | 3 and 10 | 3, 3, 4, 5, 6, 7, 8, 9, 10, 10 | **6.5** |
| by **percentile** (with interpolation) | 2.9 and 19 | 2.9, 3, ..., 10, 19 | **7.39** |

With so few values, the two ways differ. In a model pipeline, the **percentile** way is easy: learn two limits on train, then clip any new data.

**The golden rule:** outlier rules may **remove training rows**. They must **not** remove validation or test rows to make the score better. In real use, you must give a price for every house.

**Quick check:** you remove the 10 worst predictions from validation, and the RMSE falls. Did the model improve?

**Interview answer:**
> "First I find out whether the value is an error. I fix confirmed errors, and otherwise I keep, cap or remove it with a rule decided on training data. I never drop hard validation rows."

---

## 9. Measure: missing-value strategies on real data

**One fixed model:** linear regression on 10 numeric columns. Three have missing values: `LotFrontage`, `MasVnrArea`, `GarageYrBlt`.
The only change is the **imputer**, and every imputer is **fitted on training rows only**. (Day 10 teaches how to use the text columns.)
A strategy that uses house knowledge is in the dataset practice (lesson 5).

```python
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
order = np.random.default_rng(42).permutation(len(houses))
train, val = houses.iloc[order[:1022]], houses.iloc[order[1022:1241]]
features = ["GrLivArea", "OverallQual", "YearBuilt", "TotalBsmtSF", "GarageCars",
            "LotArea", "FullBath", "LotFrontage", "MasVnrArea", "GarageYrBlt"]
y = train["SalePrice"]

def report(name, X_train, y_train, X_val):
    pred = LinearRegression().fit(X_train, y_train).predict(X_val)
    error = val["SalePrice"] - pred
    print(f"{name:<24}{len(y_train):>6}{np.sqrt(np.mean(error ** 2)):>10.0f}{error.abs().mean():>9.0f}")

print(f"{'strategy':<24}{'rows':>6}{'val RMSE':>10}{'val MAE':>9}")
guess = val["SalePrice"] - y.mean()
print(f"{'mean-price baseline':<24}{len(y):>6}{np.sqrt(np.mean(guess ** 2)):>10.0f}{guess.abs().mean():>9.0f}")
report("drop the 3 columns", train[features[:7]], y, val[features[:7]])

complete = train[features].notna().all(axis=1)       # drop rows: training only
backup = train.loc[complete, features].mean()        # validation rows still need a value
report("V1 drop rows", train.loc[complete, features], y[complete], val[features].fillna(backup))

scaled = lambda step: make_pipeline(StandardScaler(), step)
imputers = {
    "V2 mean": SimpleImputer(strategy="mean"),
    "V3 median": SimpleImputer(strategy="median"),
    "mode": SimpleImputer(strategy="most_frequent"),
    "median + indicator": SimpleImputer(strategy="median", add_indicator=True),
    "V4 KNN(5) + indicator": scaled(KNNImputer(n_neighbors=5, add_indicator=True)),
    "iterative + indicator": scaled(IterativeImputer(random_state=0, add_indicator=True)),
}
for name, imputer in imputers.items():
    imputer.fit(train[features])
    report(name, imputer.transform(train[features]), y, imputer.transform(val[features]))
```
```output
strategy                  rows  val RMSE  val MAE
mean-price baseline       1022     85680    61578
drop the 3 columns        1022     35534    24546
V1 drop rows               781     35766    25487
V2 mean                   1022     34709    24059
V3 median                 1022     34708    24053
mode                      1022     34646    23973
median + indicator        1022     34493    24138
V4 KNN(5) + indicator     1022     34491    24168
iterative + indicator     1022     34361    24114
```

| What happened | Honest reading |
|---|---|
| every model is far better than the baseline (85,680) | the features matter much more than the filling method |
| **drop rows** is the worst filling plan (RMSE 35,766) | it threw away 241 of 1,022 training rows, and validation still needed a fallback value |
| with a filling method, keeping the 3 columns beats dropping them (about 34,500 against 35,534) | they add a little |
| mean ≈ median ≈ mode | the 3 columns with holes add little to this model, so the exact fill value matters little |
| the best RMSE is **iterative + indicator** (34,361); the best MAE is **mode** (23,973) | the winner depends on the metric |

**Is the best one really better?** I re-sampled the 219 validation rows 2,000 times (a **bootstrap**: draw rows with repeats, then score again). I looked at the RMSE of **iterative + indicator** minus the RMSE of another strategy. A negative number means iterative + indicator is better.

| Compared with | Middle 90% of the difference |
|---|---|
| **median** | about **−721 to +32**: it includes 0 |
| **median + indicator** | about **−281 to −13**: it stays just below 0 |

Against plain median, the advantage is **not certain**. Against median + indicator, it is steadier but **tiny**: less than about 300 dollars, on an RMSE of about 34,000.
We also picked this winner **after** seeing all the scores, so its lead may look a bit too good.
So a simple choice, **median + indicator** (34,493), is sensible. You will repeat this test in the dataset practice.

**Quick check:** why does the "drop rows" strategy still need a fill value?

**Interview answer:**
> "I keep the model fixed and change only the imputer, fitted on training data. Then I compare validation scores and check if the differences are bigger than the noise."

---

## 10. A controlled experiment: MCAR, MAR and MNAR

In real data we never know the true hidden values. So we **make** a test: we **hide** values of an important column, `GrLivArea`, in training and validation rows. This is a **simulation**: real houses, made-up holes.

| Mechanism | How we hide (about 40% of values) |
|---|---|
| MCAR | every house has the same chance, 0.4 |
| MAR | the chance grows with `OverallQual`, which we **can see** |
| MNAR | the chance grows with `GrLivArea` itself, which becomes **hidden** |

![Observed living areas compared with all living areas for the three mechanisms](plots/mechanisms.png)

We repeat each case **20 times** with different random holes and average the results.
`fill RMSE` compares the filled values with the **true hidden** values (validation rows). Price RMSE is the model score.

```python
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
order = np.random.default_rng(42).permutation(len(houses))
train, val = houses.iloc[order[:1022]], houses.iloc[order[1022:1241]]
columns = ["GrLivArea", "OverallQual", "YearBuilt", "TotalBsmtSF", "GarageCars", "LotArea", "FullBath"]
y, y_val = train["SalePrice"], val["SalePrice"]
chance = {"MCAR": lambda d: np.full(len(d), 0.4),
          "MAR": lambda d: 0.8 * d["OverallQual"].rank(pct=True).to_numpy(),
          "MNAR": lambda d: 0.8 * d["GrLivArea"].rank(pct=True).to_numpy()}

def price_rmse(X_train, y_train, X_val):
    pred = LinearRegression().fit(X_train, y_train).predict(X_val)
    return np.sqrt(np.mean((y_val - pred) ** 2))

print("complete data:", round(price_rmse(train[columns], y, val[columns])),
      "| model without GrLivArea:", round(price_rmse(train[columns[1:]], y, val[columns[1:]])))

results, observed = {}, {}
for kind, probability in chance.items():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        hide_train = rng.random(len(train)) < probability(train)
        hide_val = rng.random(len(val)) < probability(val)
        X, X_val = train[columns].astype(float), val[columns].astype(float)
        X.loc[hide_train, "GrLivArea"] = np.nan
        X_val.loc[hide_val, "GrLivArea"] = np.nan
        observed.setdefault(kind, []).append(X["GrLivArea"].mean())

        keep = ~hide_train
        score = price_rmse(X[keep], y[keep], X_val.fillna(X[keep].mean()))
        results.setdefault(("drop rows", kind), []).append((score, np.nan))
        for name, step in [("mean", SimpleImputer()),
                           ("median", SimpleImputer(strategy="median")),
                           ("mean + indicator", SimpleImputer(add_indicator=True)),
                           ("KNN(5)", KNNImputer(n_neighbors=5)),
                           ("KNN(5) + indicator", KNNImputer(n_neighbors=5, add_indicator=True)),
                           ("iterative", IterativeImputer(random_state=0)),
                           ("iterative + indicator", IterativeImputer(random_state=0, add_indicator=True))]:
            pipe = make_pipeline(StandardScaler(), step).fit(X)
            filled = pipe.transform(X_val)
            scaler = pipe[0]
            guess = filled[:, 0] * scaler.scale_[0] + scaler.mean_[0]      # back to sq ft
            truth = val["GrLivArea"].to_numpy()
            fill_error = np.sqrt(np.mean((guess[hide_val] - truth[hide_val]) ** 2))
            results.setdefault((name, kind), []).append(
                (price_rmse(pipe.transform(X), y, filled), fill_error))

print(f"true training mean of GrLivArea: {train['GrLivArea'].mean():.0f}")
print("mean of the values still visible:", {k: round(np.mean(v)) for k, v in observed.items()})
for which, title in [(0, "\nprice RMSE (average of 20 runs)"), (1, "\nfill RMSE in sq ft")]:
    print(title)
    print(f"{'strategy':<23}" + "".join(f"{k:>8}" for k in chance))
    for name in dict.fromkeys(n for n, _ in results):
        row = [np.mean([r[which] for r in results[(name, k)]]) for k in chance]
        if not np.isnan(row[0]):
            print(f"{name:<23}" + "".join(f"{v:>8.0f}" for v in row))
```
```output
complete data: 35534 | model without GrLivArea: 42340
true training mean of GrLivArea: 1512
mean of the values still visible: {'MCAR': 1514, 'MAR': 1408, 'MNAR': 1331}

price RMSE (average of 20 runs)
strategy                   MCAR     MAR    MNAR
drop rows                 41512   48099   49285
mean                      40020   41997   42181
median                    40037   42006   42258
mean + indicator          40058   41992   41532
KNN(5)                    38024   39482   39683
KNN(5) + indicator        38043   39486   39258
iterative                 38480   39193   39621
iterative + indicator     38509   39182   39210

fill RMSE in sq ft
strategy                   MCAR     MAR    MNAR
mean                        556     642     746
median                      561     677     792
mean + indicator            556     642     746
KNN(5)                      337     375     469
KNN(5) + indicator          337     375     469
iterative                   386     367     455
iterative + indicator       386     367     455
```

**Read it:**
- **Visible mean:** MCAR is close to the truth (1514 against 1512). MAR (1408) and MNAR (1331) are **too low**: big houses are hidden more often.
- **Drop rows** is worst in all three. Under MAR and MNAR it is **even worse than removing the column** (about 48,000 and 49,000 against 42,340). **Why?** Its model learned only from **complete** rows, so it **trusts `GrLivArea` a lot**. In validation, about 40% of houses get one made-up area, and the model believes it.
  Mean filling puts **the same** made-up area into validation. But its model also **saw** filled values in training. So it learned to **trust `GrLivArea` less** (a smaller weight).
- **KNN and iterative** guess the hidden values far better than one fixed number (for MAR, fill error about 370 sq ft against 640) and give better prices.
- **MAR:** iterative is a little better than KNN here. **MCAR:** KNN is a little better. No method wins everywhere.
- **MNAR** has the **largest fill errors** with every method: the visible data cannot fully show what is hidden. Here the **indicator helps** (KNN 39,683 → 39,258), because being missing itself says "probably large". Under MCAR it adds nothing.
- **No method gets back** to the complete-data score (35,534).

Real data can behave differently. The lesson to keep: **the best strategy depends on why values are missing.**

**Quick check:** under which mechanism did the indicator help most clearly, and why?

**Interview answer:**
> "The right method depends on the missingness mechanism. Smarter imputers can use observed relationships under MAR. Under MNAR no standard imputer can fully correct the problem, and an indicator or knowledge of the cause helps."

---

## 11. Leakage: fit the imputer on train only

**Definition:** **data leakage** (Day 1) is using information that the model will not have at prediction time.
Two common imputer mistakes: **fit on train + validation together**, and **let the target column into the imputer** (for example by imputing the whole table before choosing the features).

We use the MAR holes of section 10, with 20 runs, and a KNN imputer.

```python
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

houses = pd.read_csv("datasets/ames_houses.csv", keep_default_na=False, na_values=[""])
order = np.random.default_rng(42).permutation(len(houses))
train, val = houses.iloc[order[:1022]], houses.iloc[order[1022:1241]]
columns = ["GrLivArea", "OverallQual", "YearBuilt", "TotalBsmtSF", "GarageCars", "LotArea", "FullBath"]
scores = {"honest: fit on train": [], "leak: fit on train + val": [], "leak: target inside imputer": []}

for seed in range(20):
    rng = np.random.default_rng(seed)
    X, X_val = train[columns].astype(float), val[columns].astype(float)
    X.loc[rng.random(len(X)) < 0.8 * train["OverallQual"].rank(pct=True), "GrLivArea"] = np.nan
    X_val.loc[rng.random(len(X_val)) < 0.8 * val["OverallQual"].rank(pct=True), "GrLivArea"] = np.nan
    for name in scores:
        if name.endswith("inside imputer"):               # the target is in the table: wrong!
            table = pd.concat([X.assign(price=train["SalePrice"]), X_val.assign(price=val["SalePrice"])])
            filled = make_pipeline(StandardScaler(), KNNImputer()).fit_transform(table)[:, :7]
            A, B = filled[:len(X)], filled[len(X):]
        else:
            rows = X if name.startswith("honest") else pd.concat([X, X_val])
            pipe = make_pipeline(StandardScaler(), KNNImputer()).fit(rows)
            A, B = pipe.transform(X), pipe.transform(X_val)
        pred = LinearRegression().fit(A, train["SalePrice"]).predict(B)
        scores[name].append(np.sqrt(np.mean((val["SalePrice"] - pred) ** 2)))

for name, values in scores.items():
    print(f"{name:<29}val RMSE {np.mean(values):.0f}")
```
```output
honest: fit on train         val RMSE 39482
leak: fit on train + val     val RMSE 39128
leak: target inside imputer  val RMSE 37343
```

- Fitting on train + validation gives a **small fake gain**.
- With the target inside, the score looks **much better**. It is **fake**: for a new house you do **not know** the price, so the imputer cannot use it. (This third row also fits on train + validation, so it has **both** mistakes.)

A leak is not always big. With a **mean** imputer, or on the natural holes of section 9, fitting on more rows changed very little. It is **still wrong**, because you cannot know in advance when it will matter.
In scikit-learn, put the imputer **inside a `Pipeline`** (Day 15), so `fit` sees training rows only.

**Quick check:** why is "fill all missing values, then split" a bad order?

**Interview answer:**
> "I split first and fit the imputer on the training data only, usually inside a pipeline. Otherwise information from validation or test rows, or from the target, leaks into training."

---

## 12. Error analysis

We take the simple choice of section 9 (**median + indicator**) and look at the worst validation houses.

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
imputer = SimpleImputer(strategy="median", add_indicator=True).fit(train[features])
model = LinearRegression().fit(imputer.transform(train[features]), train["SalePrice"])

report = val[["Id", "SalePrice", "GrLivArea", "LotArea", "LotFrontage", "SaleCondition"]].copy()
report["predicted"] = model.predict(imputer.transform(val[features])).round()
report["error"] = report["SalePrice"] - report["predicted"]
print(report.sort_values("error", key=abs, ascending=False).head(5).to_string(index=False))

for title, group in [("frontage missing?", val["LotFrontage"].isna()),
                     ("sale condition", report["SaleCondition"].where(
                         report["SaleCondition"].isin(["Normal", "Partial"]), "other"))]:
    print("\n" + title)
    stats = report.groupby(group)["error"].agg(rows="count", mean_error="mean",
                                               MAE=lambda e: e.abs().mean())
    print(stats.round(0).to_string())
```
```output
  Id  SalePrice  GrLivArea  LotArea  LotFrontage SaleCondition  predicted     error
1047     556581       2868    16056         85.0       Partial   353052.0  203529.0
 179     501837       2234    17423         63.0       Partial   353153.0  148684.0
 250     277000       2144   159000          NaN        Normal   388485.0 -111485.0
 799     485000       3140    13518        104.0       Partial   379978.0  105022.0
 528     446261       2713    14948         67.0       Partial   343398.0  102863.0

frontage missing?
             rows  mean_error      MAE
LotFrontage
False         178      2532.0  24815.0
True           41        87.0  21200.0

sale condition
               rows  mean_error      MAE
SaleCondition
Normal          179       874.0  21175.0
Partial          25     22121.0  44836.0
other            15    -17013.0  24999.0
```

- Four of the five worst houses are **`Partial` sales** priced **far above** the prediction. Over all 25 `Partial` houses, the model predicts about **22,000 too low** on average.
  The features do not describe what is special about these sales well. `SaleCondition` is a text column: Day 10 shows how to encode it. Remember to ask whether you **know it at prediction time**.
- House 250 is the other kind of error: its frontage is **missing** and its lot is huge (159,000 sq ft). The model predicts **111,000 too high**. This is an **outlier** problem, more than a missing-value problem.
- Rows with missing frontage did **not** do worse as a group (look at the MAE).

**Quick check:** a group with missing values has a **lower** MAE than the others. Does that prove the imputation is perfect?

**Interview answer:**
> "I check errors separately for rows with missing values and for special groups. The biggest errors often point to a missing feature or an unusual case, not to the imputer."

---

## 13. Improve: the outlier ladder

The missing-value ladder was V1 to V4 in section 9. Now we fix the imputer (median + indicator) and change **only the outlier plan**. All limits come from **training rows**.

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
long_tails = ["GrLivArea", "TotalBsmtSF", "LotArea", "LotFrontage", "MasVnrArea"]
x = train[long_tails]
q1, q3 = x.quantile(0.25), x.quantile(0.75)
low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)

def run(name, train_rows, caps=None, val_mask=None):
    tr, va = train.loc[train_rows, features].copy(), val[features].copy()
    if caps is not None:                                  # the same limits for train and val
        for part in (tr, va):
            part[long_tails] = part[long_tails].clip(caps[0], caps[1], axis=1)
    imputer = SimpleImputer(strategy="median", add_indicator=True).fit(tr)
    model = LinearRegression().fit(imputer.transform(tr), train.loc[train_rows, "SalePrice"])
    error = (val["SalePrice"] - model.predict(imputer.transform(va))).to_numpy()
    if val_mask is not None:
        error = error[val_mask]
    print(f"{name:<34}{len(tr):>6}{len(error):>6}{np.sqrt(np.mean(error ** 2)):>10.0f}"
          f"{np.abs(error).mean():>9.0f}")

everyone = pd.Series(True, index=train.index)
iqr_ok = ~((x < low) | (x > high)).any(axis=1)
z_ok = ~(((x - x.mean()) / x.std()).abs() > 3).any(axis=1)
print(f"{'outlier plan':<34}{'train':>6}{'val':>6}{'val RMSE':>10}{'val MAE':>9}")
run("O0 keep everything", everyone)
run("O1 remove IQR flags", iqr_ok)
run("O2 remove |z| > 3 flags", z_ok)
run("O3 remove area > 4000 sq ft", train["GrLivArea"] <= 4000)
run("O4 cap at 1st and 99th percentile", everyone, (x.quantile(0.01), x.quantile(0.99)))
run("O5 cap at 5th and 95th percentile", everyone, (x.quantile(0.05), x.quantile(0.95)))

val_ok = ~((val[long_tails] < low) | (val[long_tails] > high)).any(axis=1).to_numpy()
print("\nCHEATING: also remove the flagged rows from validation")
run("O1 scored on easier rows", iqr_ok, val_mask=val_ok)
run("O0 scored on easier rows", everyone, val_mask=val_ok)
```
```output
outlier plan                       train   val  val RMSE  val MAE
O0 keep everything                  1022   219     34493    24138
O1 remove IQR flags                  834   219     37316    23590
O2 remove |z| > 3 flags              979   219     36251    23529
O3 remove area > 4000 sq ft         1020   219     34155    23034
O4 cap at 1st and 99th percentile   1022   219     32843    22966
O5 cap at 5th and 95th percentile   1022   219     35768    24726

CHEATING: also remove the flagged rows from validation
O1 scored on easier rows             834   172     24227    18019
O0 scored on easier rows            1022   172     25707    19772
```

| Step | What really happened |
|---|---|
| O1, O2 (remove many rows) | RMSE got **worse**. We deleted many real houses, so the model learned less about large ones |
| O3 (remove only 2 giants) | a small gain, mostly in MAE. It removes the `Partial` house **and** a normal expensive one, so state the rule and its reason clearly |
| O4 (cap at 1% and 99%) | the **best** RMSE: 34,493 → 32,843. About **half** of this gain comes from one house, 250: without it, 33,738 → 32,897 |
| O5 (cap harder) | **worse**: too much real information was cut |
| cheating rows | RMSE falls to about 24,000 to 26,000. **Fake:** 47 hard houses were removed from the exam. Even the **unchanged** model "improves" |

We picked O4 by looking at validation scores, so its validation score is a little **optimistic**. The 219 test rows stay unused. In a real project you would check them once, at the very end.

**Quick check:** why is O1's score on "easier rows" not comparable with O0's normal score?

**Interview answer:**
> "I test outlier treatments on the same full validation set. Heavy removal often hurts. Mild capping can help, but I check whether one row explains the gain."

---

## 14. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `df.isna()` | finds missing values | first look | check how the file was read (`keep_default_na`, `na_values`) |
| `df.fillna(value)` | fills with a value | exploring, simple rules | you must compute `value` from train yourself |
| `SimpleImputer` | mean, median, mode, constant | most pipelines | `add_indicator=True` only flags columns that had holes in `fit` |
| `KNNImputer` | neighbour average | related columns, small or medium data | scale first; slow on big data |
| `IterativeImputer` | models each column from the others | related columns | experimental; scale first with the default model |
| `MissingIndicator` | only the 0/1 columns | custom pipelines | same "fit" rule as above |
| `df.quantile`, `df.clip` | percentile caps | winsorizing | learn caps on train |
| `scipy.stats.mstats.winsorize` | winsorize by count | one-off analysis | it learns from the data you pass: not for new rows |
| `Pipeline` | joins steps | real projects | prevents many leaks (Day 15) |

For **time series**, forward fill (use the last known value) is common. Backward fill uses the **future**, so be careful: it can leak.

---

## 15. Summary

| Idea | One line |
|---|---|
| Missing types | MCAR: nothing; MAR: observed things; MNAR: the hidden value itself |
| Evidence | data can speak against MCAR; it cannot separate MAR from MNAR |
| Simple fill | mean, median, mode; less variance |
| KNN, iterative | use other columns; scale first |
| Indicator | keeps "it was missing" |
| Outliers | IQR, z (can be masked), modified z |
| Treatment | correct, keep, remove (train only), cap, transform |
| Leakage | split first; fit on train; keep the target out |
| Real data | strategies were close; drop rows was worst; 1% caps gave the best RMSE |

**Done when:** you have a table with numbers for each strategy (section 9) and you can say which one you would use, **and why**. Also say if the differences are big enough to matter.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
