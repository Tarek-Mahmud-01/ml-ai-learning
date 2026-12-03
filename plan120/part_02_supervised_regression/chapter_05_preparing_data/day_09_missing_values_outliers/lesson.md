# Day 9 — Missing values and outliers

[← Day page](README.md)

On Day 2 you **found** missing values and outliers. Today you **handle** them, and you **measure** what each choice does to a model.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

---

## 1. The idea

**Story.** You collect data about imported cars to predict the price. For some cars, nobody wrote down the insurance loss rating.
One car has an engine whose numbers do not fit together. Is that a typing error? Or a real, strange car?

- **Definition:** a **missing value** is a cell with **no recorded value**. Python usually shows it as `NaN` ("not a number").
- **Definition:** an **outlier** is a value (or a row) **far from most of the others**. It is **not automatically wrong** (Day 2).

Many models cannot even start with a missing value: scikit-learn's `LinearRegression` stops with `Input X contains NaN.` Some tree models accept them. You still need to understand **why** values are missing.

**Quick check:** is a car with 262 horsepower surely an error?

**Interview answer:**
> "Many models cannot use missing values directly, so I must handle them. Outliers are unusual values that may be errors or real signals, so I investigate before changing them."

---

## 2. Look first: where are values missing?

**Data:** the 1985 Auto Imports data (UCI Machine Learning Repository, licence CC BY 4.0). One row is one car model sold in the USA. The target is `price` in US dollars.
A row with no price cannot teach or test a price model, so we remove those rows first. Then we split once: **121 training, 40 validation and 40 test rows**.
We never look at the test rows. All choices use the **training rows**; validation only gives scores. The file is small, so scores move a lot.

```python
import numpy as np
import pandas as pd

raw = pd.read_csv("datasets/automobile.csv")                      # default settings
cars = pd.read_csv("datasets/automobile.csv", na_values=["?"])    # now '?' means missing
print("rows:", len(cars), "| rows with no price:", cars["price"].isna().sum())
cars = cars.dropna(subset=["price"])
order = np.random.default_rng(42).permutation(len(cars))
train = cars.iloc[order[:121]]

seen = raw.loc[train.index]                                       # the same training rows, default settings
print("default settings, training rows: missing cells found:", seen.isna().sum().sum(), "| cells that hold '?':",
      (seen == "?").sum().sum(), "| horsepower type:", seen["horsepower"].dtype)

missing = train.isna().sum()
print("missing in the 121 training rows:", missing[missing > 0].sort_values(ascending=False).to_dict())

no_bore = train["bore"].isna()
print("rows with no bore:", no_bore.sum(),
      "| of these, rotary engines:", (train.loc[no_bore, "engine_type"] == "rotor").sum())
```
```output
rows: 205 | rows with no price: 4
default settings, training rows: missing cells found: 0 | cells that hold '?': 35 | horsepower type: object
missing in the 121 training rows: {'normalized_losses': 24, 'bore': 3, 'stroke': 3, 'horsepower': 2, 'peak_rpm': 2, 'num_of_doors': 1}
rows with no bore: 3 | of these, rotary engines: 3
```

**Two important lessons from this output.**
**1. A file can hide its missing values.** This file writes a missing value as `?`. With default settings, pandas does **not** know that `?` means "missing".
It found **no** missing cell, and every column with a `?` became **text** (`horsepower` has type `object`, so its mean fails).
So we read with `na_values=["?"]`. Always check how a file marks missing values: `?`, `-999`, `N/A` and an empty cell are all common.

**2. Some "missing" means "does not exist".** `bore` is the width of a cylinder and `stroke` is how far a piston moves.
All 3 training cars with no bore are **rotary engines**. They have no pistons, so a "typical bore" makes little sense.
The loss rating `normalized_losses` has a different reason: it comes from insurance reports, and it is missing for 24 of 121 cars (20%).

**Quick check:** which `read_csv` setting tells pandas that `?` means missing?

**Interview answer:**
> "First I count missing values per column and read the data description. Missing can mean 'unknown', 'not applicable' or a loading mistake, and a file can hide it behind a marker such as '?'. Each case needs a different action."

---

## 3. Why is it missing? MCAR, MAR and MNAR

| Type | Full name | The chance that a value is missing depends on... | Example (a story) |
|---|---|---|---|
| **MCAR** | missing completely at random | **nothing** in the data | a sensor battery fails at random moments |
| **MAR** | missing at random | only things we **can see** | older records are less complete, and we know the age |
| **MNAR** | missing not at random | the **missing value itself** (or something unseen), even after using what we see | people with very high income refuse to tell their income |

The name "MAR" is confusing. It does **not** mean "random". It means: **after you know the observed columns**, the missing part is random.

### By hand (made-up numbers)
Engine sizes of 6 cars: small engines `10, 20, 30` and big engines `40, 50, 60`. The true mean is **35**.

| Case | What is hidden | Mean of what you see | Fill each hidden value with its **group** mean |
|---|---|---|---|
| MCAR | a coin chooses | right **on average** over many coin runs | not needed to remove bias |
| MAR | big engines are hidden more often. Here 40 and 60 | (10+20+30+50)/4 = **27.5** | big group mean 50 → mean of all six = **35** |
| MNAR | the biggest values are hidden: 50 and 60 | (10+20+30+40)/4 = **25** | big group mean 40 → **30**: still too low |

(The MAR numbers are exact only because I chose them. When the chance of missing depends **only on the group**, group filling is about right **on average**.)

**Can we find the type from data?** You **can** find evidence **against MCAR**: rows with and without a value look different in other columns.
You **cannot** prove MAR against MNAR from the data alone, because the difference is in the values you **do not have**. You need knowledge about how the data was collected.

`normalized_losses` is the average insurance loss per car, compared with other cars of the same size class. Is it missing completely at random? We use a t-test (Day 8).

```python
import numpy as np
import pandas as pd
from scipy import stats

cars = pd.read_csv("datasets/automobile.csv", na_values=["?"]).dropna(subset=["price"])
train = cars.iloc[np.random.default_rng(42).permutation(len(cars))[:121]]
gone = train["normalized_losses"].isna()

a, b = train.loc[gone, "price"], train.loc[~gone, "price"]
print(f"median price: rating missing {a.median():.0f}, rating present {b.median():.0f}")
print(f"t-test of mean price, p = {stats.ttest_ind(a, b, equal_var=False).pvalue:.1e}")
print("share missing by body style:", gone.groupby(train["body_style"]).mean().round(2).to_dict())

by_make = gone.groupby(train["make"]).agg(["mean", "size"])
share = by_make.loc[by_make["size"] >= 5, "mean"]
print(f"makes with 5 or more cars: {len(share)} | with no missing rating: {(share == 0).sum()}"
      f" | with 30% or more missing: {(share >= 0.3).sum()}")
```
```output
median price: rating missing 15500, rating present 9095
t-test of mean price, p = 4.0e-04
share missing by body style: {'convertible': 0.5, 'hardtop': 0.4, 'hatchback': 0.17, 'sedan': 0.13, 'wagon': 0.39}
makes with 5 or more cars: 13 | with no missing rating: 7 | with 30% or more missing: 4
```

The rating is missing for **39%** of the wagons but only **13%** of the sedans. Cars with a missing rating are **more expensive** (`4.0e-04` means 0.0004: a gap this big is rare if only chance is at work).
And the pattern follows the make: some makes have **no** missing rating, and some have 30% or more. So **MCAR is not believable**.
MAR may be reasonable if make and body type explain it (the insurance reports may not cover every make well). We cannot rule out MNAR.

**Quick check:** people who weigh more skip the "weight" question more often, even among people of the same age and height. Which type?

**Interview answer:**
> "MCAR means missingness is unrelated to the data, MAR means it depends only on observed variables, and MNAR means it still depends on the missing value. I can find evidence against MCAR, but data alone cannot separate MAR from MNAR."

---

## 4. Drop, or fill with one number

| Option | When it may be reasonable | Risk |
|---|---|---|
| **drop rows** (called **listwise deletion**) | very few rows, and missingness unrelated to the target | you lose data; under MAR or MNAR the remaining rows can be **biased** |
| **drop the column** | mostly missing and not useful | you may lose a signal |

A key point: **you cannot drop a row at prediction time.** A new car with no loss rating still needs a price.

### Impute
**Definition:** to **impute** means to **fill a missing value with an estimate**.

| Method | Equation or rule | Good when | Careful |
|---|---|---|---|
| **mean** | `x̂ = x̄`, the mean of the **observed training** values | roughly symmetric numbers | pulled by outliers |
| **median** | the middle observed value | skewed numbers, outliers | ignores other columns |
| **mode** | the most frequent value | **categories**, a few distinct values | for continuous numbers it is often meaningless |
| **constant** | a fixed value, or the label "Unknown" | "does not exist" cases | a fake number such as 0 can mislead a linear model |

**By hand:** values `2, 4, ?, 8, 100`. Mean of the observed: `114 / 4 = 28.5`. Median: `(4 + 8) / 2 = 6`. The outlier 100 pulls only the mean.

**Mean filling makes data look less varied.** Values `2, 4, ?, 8, 10`: the observed mean is 6. Variance before: `(16 + 4 + 4 + 16) / 3 = 13.33`. After filling with 6: `(16 + 4 + 0 + 4 + 16) / 4 = 10.00`.
It can also **weaken the link** with other columns. The picture shows the spike that mean filling makes.

![normalized_losses before and after mean filling](plots/mean_fill.png)

### From scratch, then the library (fit on train only)
**Fit** = learn the fill value from **training** rows. **Transform** = use that same value on any rows.

```python
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

cars = pd.read_csv("datasets/automobile.csv", na_values=["?"]).dropna(subset=["price"])
order = np.random.default_rng(42).permutation(len(cars))
train, val = cars.iloc[order[:121]], cars.iloc[order[121:161]]
column = "normalized_losses"

fill = train[column].dropna().median()                # fit: training rows only
ours = val[column].fillna(fill).to_numpy()            # transform: validation rows
imputer = SimpleImputer(strategy="median").fit(train[[column]])
library = imputer.transform(val[[column]]).ravel()
print("fill value:", fill, "| same as sklearn:", np.allclose(ours, library))

filled = train[column].fillna(train[column].mean())
print(f"std: observed {train[column].std():.2f} -> after mean fill {filled.std():.2f}")
print(f"r with symboling (the insurers' risk score, -3 safe to +3 risky): observed {train[column].corr(train['symboling']):.3f} -> "
      f"after mean fill {filled.corr(train['symboling']):.3f}")
mode = train["num_of_doors"].mode()[0]
print("mode of num_of_doors (a category):", mode)
```
```output
fill value: 118.0 | same as sklearn: True
std: observed 33.46 -> after mean fill 29.93
r with symboling (the insurers' risk score, -3 safe to +3 risky): observed 0.532 -> after mean fill 0.462
mode of num_of_doors (a category): four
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

| Car | x₁ | x₂ | x₃ | distance to D using x₁, x₂ |
|---|---|---|---|---|
| A | 1 | 2 | 10 | √(0.5² + 0.5²) = **0.71** |
| B | 2 | 3 | 12 | √(0.5² + 0.5²) = **0.71** |
| C | 8 | 9 | 30 | √(6.5² + 6.5²) = **9.19** |
| D | 1.5 | 2.5 | **?** | |

The two nearest are A and B: fill = `(10 + 12) / 2 = 11`.
(scikit-learn rescales distances when a value is missing; here that does not change the order.)

**Scale first.** With curb weight (about 1,700 to 4,100 in the training rows) and `symboling` (-2 to 3), the distance is almost only weight.
Standardise the columns first (the z-score of Day 2; Day 11 teaches scaling fully).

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

**A check on scaling.** The default model inside `IterativeImputer` is `BayesianRidge`. It **shrinks weights** (Day 14), so column scales *can* matter.
In the dataset practice (lesson 4) we hid 40% of `engine_size` and guessed it back. Raw and scaled columns gave **about the same** error
(KNN 28.3 raw, 30.1 scaled; iterative 26.4 raw, 25.3 scaled), because the biggest raw column, `curb_weight`, is also the best clue.
With a made-up noise column in the ten thousands, raw KNN got worse (34.3 against 31.8 scaled). Scaling is **not** a magic fix, but it is a **cheap safe habit**:
**we put `StandardScaler` before KNN and iterative imputers**, and fit both on training rows.

**Quick check:** why can scaling matter for KNN imputation?

**Interview answer:**
> "KNN imputation averages the most similar rows, and iterative imputation predicts each incomplete column from the others. Both can use relationships between columns, cost more, and can be sensitive to scaling."

---

## 6. The missing indicator

**Definition:** a **missing indicator** is a **new 0/1 column**: 1 where the original value was missing.

```text
loss rating       100     ?    130            filled (median)   100   115   130
                                     →       was_missing         0     1     0
```

**Why:** the model can learn that "missing" cars behave differently. This can help when missingness carries information (including some MNAR cases).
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

### A check across columns
A cylinder is a round tube. Its volume is `π/4 × bore² × stroke`. So `engine_size` should be close to `cylinders × π/4 × bore² × stroke` (the "implied size").
The file gives no units, but the ratio below is about 1 for most cars, so the units are probably inches and cubic inches.
**By hand** (a Peugeot sedan: 4 cylinders, bore 3.46, stroke 2.19, engine size 120): `4 × 0.7854 × 3.46² × 2.19 = 82.4`. The ratio is `120 / 82.4 = 1.46`. The numbers cannot all be right.

### On the training data
```python
import numpy as np
import pandas as pd

cars = pd.read_csv("datasets/automobile.csv", na_values=["?"]).dropna(subset=["price"])
train = cars.iloc[np.random.default_rng(42).permutation(len(cars))[:121]]
columns = ["engine_size", "horsepower", "compression_ratio", "normalized_losses", "stroke"]
x = train[columns]

q1, q3 = x.quantile(0.25), x.quantile(0.75)
iqr_flag = (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))
z_flag = ((x - x.mean()) / x.std()).abs() > 3
print(pd.DataFrame({"IQR rule": iqr_flag.sum(), "|z| > 3": z_flag.sum()}).to_string())
print("rows with any flag:  IQR", iqr_flag.any(axis=1).sum(), " z", z_flag.any(axis=1).sum())

by_fuel = train.groupby("fuel_type")["compression_ratio"].agg(cars="size", median="median")
by_fuel["flagged"] = iqr_flag["compression_ratio"].groupby(train["fuel_type"]).sum()
print(by_fuel.to_string())

cylinders = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "twelve": 12}
implied = np.pi / 4 * train["bore"] ** 2 * train["stroke"] * train["num_of_cylinders"].map(cylinders)
ratio = train["engine_size"] / implied
print(f"engine_size / implied size: median {ratio.median():.3f}, "
      f"{((ratio - 1).abs() <= 0.05).sum()} of {ratio.notna().sum()} cars within 5%")
fails = (ratio - 1).abs() > 0.25
print("flagged by the stroke rule:", iqr_flag["stroke"].sum(), "| of these, pass the check:",
      train.loc[iqr_flag["stroke"] & ~fails, "make"].value_counts().to_dict())
print("cars that fail the check:")
print(train.loc[fails, ["make", "bore", "stroke", "engine_size"]]
      .assign(ratio=ratio[fails].round(2), stroke_flagged=iqr_flag.loc[fails, "stroke"]).to_string())
```
```output
                   IQR rule  |z| > 3
engine_size               4        3
horsepower                3        1
compression_ratio        14        7
normalized_losses         1        1
stroke                    8        2
rows with any flag:  IQR 27  z 13
           cars  median  flagged
fuel_type
diesel        7    21.5        7
gas         114     9.0        7
engine_size / implied size: median 1.001, 104 of 118 cars within 5%
flagged by the stroke rule: 8 | of these, pass the check: {'subaru': 5, 'jaguar': 1}
cars that fail the check:
            make  bore  stroke  engine_size  ratio  stroke_flagged
2    alfa-romero  2.68    3.47          152   1.29           False
0    alfa-romero  3.47    2.68          130   1.28           False
111       peugot  3.46    2.19          120   1.46            True
134         saab  2.54    2.07          121   2.88            True
```

![Engine size against the size the bore, stroke and cylinders imply](plots/engine_check.png)

- The IQR rule flags **27 rows**, 22% of the training data. Most are probably normal cars. **All 7 diesel cars** are flagged on `compression_ratio` (median 21.5 against 9 for petrol cars).
  They are not errors: they are a **different kind of engine**. A rule that removes them removes the whole group, and then the model cannot price a diesel.
- In the picture, most cars sit on the line and four do not. The stroke rule flags 8 cars. Six of them pass the check (five Subaru cars and a Jaguar): their strokes are unusual but **real**.
  Only the Peugeot and the Saab fail. The two Alfa Romeo cars fail too, but the stroke rule **misses** them, because their strokes (2.68 and 3.47) are normal numbers. Only the **combination** is wrong.
  A rule on one column sees only the size of a value. A check across columns sees that numbers disagree, but it does not tell **which** number is wrong.

**Quick check:** for n = 10, can any value have a z-score above 3 (sample std)?

**Interview answer:**
> "I use the IQR fence, z-scores or the modified z-score with the median and MAD. Z-scores can miss outliers because the outlier changes the mean and std. I also check several columns together, because a value can look normal alone and wrong in combination."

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

**The golden rule:** outlier rules may **remove training rows**. They must **not** remove validation or test rows to make the score better. In real use, you must give a price for every car.

**Quick check:** you remove the 10 worst predictions from validation, and the RMSE falls. Did the model improve?

**Interview answer:**
> "First I find out whether the value is an error. I fix confirmed errors, and otherwise I keep, cap or remove it with a rule decided on training data. I never drop hard validation rows."

---

## 9. Measure: missing-value strategies on real data

**One fixed model:** linear regression on 10 numeric columns. Five have missing values: `normalized_losses`, `bore`, `stroke`, `horsepower`, `peak_rpm`.
The only change is the **imputer**, and every imputer is **fitted on training rows only**. (Day 10 teaches the text columns; a strategy that uses car knowledge is in the dataset practice, lesson 5.)

```python
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cars = pd.read_csv("datasets/automobile.csv", na_values=["?"]).dropna(subset=["price"])
order = np.random.default_rng(42).permutation(len(cars))
train, val = cars.iloc[order[:121]], cars.iloc[order[121:161]]
features = ["curb_weight", "engine_size", "width", "highway_mpg", "compression_ratio",
            "normalized_losses", "bore", "stroke", "horsepower", "peak_rpm"]
y = train["price"]

def report(name, X_train, y_train, X_val):
    pred = LinearRegression().fit(X_train, y_train).predict(X_val)
    error = val["price"] - pred
    print(f"{name:<24}{len(y_train):>6}{np.sqrt(np.mean(error ** 2)):>10.0f}{error.abs().mean():>9.0f}")

print(f"{'strategy':<24}{'rows':>6}{'val RMSE':>10}{'val MAE':>9}")
guess = val["price"] - y.mean()
print(f"{'mean-price baseline':<24}{len(y):>6}{np.sqrt(np.mean(guess ** 2)):>10.0f}{guess.abs().mean():>9.0f}")
report("drop the 5 columns", train[features[:5]], y, val[features[:5]])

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
mean-price baseline        121      8930     6254
drop the 5 columns         121      4183     2703
V1 drop rows                94      5597     3338
V2 mean                    121      3864     2738
V3 median                  121      3867     2743
mode                       121      3886     2758
median + indicator         121      3707     2672
V4 KNN(5) + indicator      121      3688     2656
iterative + indicator      121      3686     2655
```

| What happened | Honest reading |
|---|---|
| every model is far better than the baseline (8,930) | the features matter much more than the filling method |
| **drop rows** is the worst plan (RMSE 5,597) | it threw away 27 of 121 training rows, and validation still needed a fallback value |
| mean ≈ median ≈ mode (about 3,860 to 3,890); every filling method beats dropping the 5 columns (4,183) | the exact fill value matters little, and the columns add information |
| **median + indicator** (3,707) is better than plain median (3,867) | the flags carry information: cars with a missing rating cost more (section 3), and a missing bore marks a rotary engine. We did not test which flag helps most |
| the best RMSE is **iterative + indicator** (3,686); the best MAE is also iterative (2,655) | KNN and median + indicator are almost the same |

**Is the best one really better?** I re-sampled the 40 validation rows 2,000 times (a **bootstrap**: draw rows with repeats, then score again). I looked at the RMSE of **iterative + indicator** minus the RMSE of another strategy. A negative number means iterative + indicator is better.

| Compared with | Middle 90% of the difference |
|---|---|
| **median** | about **−331 to −23**: it stays below 0 |
| **median + indicator** | about **−64 to +20**: it includes 0 |

Against plain median, iterative + indicator is better in about 97% of the re-samples. Against median + indicator it is **not certain**: the range crosses 0 and is small, on an RMSE of about 3,700.
We picked this winner **after** seeing all the scores, and the validation set has only **40 cars**, so a simple choice, **median + indicator** (3,707), is sensible. You repeat this test in the dataset practice.

**Quick check:** why does the "drop rows" strategy still need a fill value?

**Interview answer:**
> "I keep the model fixed and change only the imputer, fitted on training data. Then I compare validation scores and check if the differences are bigger than the noise."

---

## 10. A controlled experiment: MCAR, MAR and MNAR

In real data we never know the true hidden values. So we **make** a test: we **hide** values of an important column, `engine_size`, in training and validation rows. This is a **simulation**: real cars, made-up holes. The model without `engine_size` is clearly worse (first line of the output), so the column matters.

| Mechanism | How we hide (about 40% of values) |
|---|---|
| MCAR | every car has the same chance, 0.4 |
| MAR | the chance grows with `curb_weight`, which we **can see** |
| MNAR | the chance grows with `engine_size` itself, which becomes **hidden** |

![Observed engine sizes compared with all engine sizes for the three mechanisms](plots/mechanisms.png)

We repeat each case **20 times** with different random holes and average the results.
`fill RMSE` compares the filled values with the **true hidden** values (validation rows). It is the same with or without an indicator, so those rows are skipped. Price RMSE is the model score.

```python
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cars = pd.read_csv("datasets/automobile.csv", na_values=["?"]).dropna(subset=["price"])
order = np.random.default_rng(42).permutation(len(cars))
train, val = cars.iloc[order[:121]], cars.iloc[order[121:161]]
columns = ["engine_size", "curb_weight", "wheel_base", "width", "highway_mpg", "symboling", "height"]
y, y_val = train["price"], val["price"]
chance = {"MCAR": lambda d: np.full(len(d), 0.4),
          "MAR": lambda d: 0.8 * d["curb_weight"].rank(pct=True).to_numpy(),
          "MNAR": lambda d: 0.8 * d["engine_size"].rank(pct=True).to_numpy()}

def price_rmse(X_train, y_train, X_val):
    pred = LinearRegression().fit(X_train, y_train).predict(X_val)
    return np.sqrt(np.mean((y_val - pred) ** 2))

print("complete data:", round(price_rmse(train[columns], y, val[columns])),
      "| model without engine_size:", round(price_rmse(train[columns[1:]], y, val[columns[1:]])))

results, observed = {}, {}
for kind, probability in chance.items():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        hide_train = rng.random(len(train)) < probability(train)
        hide_val = rng.random(len(val)) < probability(val)
        X, X_val = train[columns].astype(float), val[columns].astype(float)
        X.loc[hide_train, "engine_size"] = np.nan
        X_val.loc[hide_val, "engine_size"] = np.nan
        observed.setdefault(kind, []).append(X["engine_size"].mean())

        keep = ~hide_train
        score = price_rmse(X[keep], y[keep], X_val.fillna(X[keep].mean()))
        results.setdefault(("drop rows", kind), []).append((score, np.nan))
        for name, step in [("mean", SimpleImputer()),
                           ("KNN(5)", KNNImputer(n_neighbors=5)),
                           ("iterative", IterativeImputer(random_state=0)),
                           ("iterative + indicator", IterativeImputer(random_state=0, add_indicator=True))]:
            pipe = make_pipeline(StandardScaler(), step).fit(X)
            filled = pipe.transform(X_val)
            scaler = pipe[0]
            guess = filled[:, 0] * scaler.scale_[0] + scaler.mean_[0]      # back to the original units
            truth = val["engine_size"].to_numpy()
            fill_error = np.sqrt(np.mean((guess[hide_val] - truth[hide_val]) ** 2))
            results.setdefault((name, kind), []).append(
                (price_rmse(pipe.transform(X), y, filled), fill_error))

print(f"mean of engine_size: all {train['engine_size'].mean():.0f} | still visible:",
      {k: round(np.mean(v)) for k, v in observed.items()})
for which, title in [(0, "\nprice RMSE (average of 20 runs)"), (1, "\nfill RMSE in engine-size units")]:
    print(title)
    print(f"{'strategy':<23}" + "".join(f"{k:>8}" for k in chance))
    for name in dict.fromkeys(n for n, _ in results):
        row = [np.mean([r[which] for r in results[(name, k)]]) for k in chance]
        if not np.isnan(row[0]) and not (which == 1 and "indicator" in name):
            print(f"{name:<23}" + "".join(f"{v:>8.0f}" for v in row))
```
```output
complete data: 4091 | model without engine_size: 5171
mean of engine_size: all 128 | still visible: {'MCAR': 127, 'MAR': 116, 'MNAR': 114}

price RMSE (average of 20 runs)
strategy                   MCAR     MAR    MNAR
drop rows                  5453    6362    6174
mean                       5016    5245    5228
KNN(5)                     4594    5114    5133
iterative                  4645    5105    5075
iterative + indicator      4677    5126    5084

fill RMSE in engine-size units
strategy                   MCAR     MAR    MNAR
mean                         46      60      61
KNN(5)                       28      44      48
iterative                    24      32      36
```

**Read it:**
- **Visible mean:** MCAR is close to the truth (127 against 128). MAR (116) and MNAR (114) are **too low**: big engines are hidden more often.
- **Drop rows** is worst in all three. Under MAR and MNAR it is **even worse than removing the column** (about 6,400 and 6,200 against 5,171). **Why?** Its model learned only from **complete** rows, so it **trusts `engine_size` a lot**, and in validation about 40% of cars get one made-up size.
  A mean-filled model also **saw** filled values in training, so it learned to **trust `engine_size` less**. Even so, one fixed number is a poor guess: mean filling (5,245 and 5,228) is slightly **worse** than removing the column.
- **KNN and iterative** guess the hidden values far better (under MAR the fill error is 44 and 32, against 60). Prices improve most under MCAR (4,594 against 5,016). Under MAR and MNAR the price gain is **small** next to the noise of a 40-car validation set. No method wins everywhere: KNN is a little better under MCAR, iterative under MNAR.
- **MNAR** has the **largest fill errors**: the visible data cannot fully show what is hidden. The **indicator did not help clearly** (iterative 5,075 → 5,084). In theory it can help, because "missing" then says "probably big". Here the gain is too small to see.
- **No method gets back** to the complete-data score (4,091). Real data can behave differently. The lesson to keep: **the best strategy depends on why values are missing.**

**Quick check:** in theory, under which mechanism can a missing indicator help most, and why? Did it help here?

**Interview answer:**
> "The right method depends on the missingness mechanism. Smarter imputers can use observed relationships under MAR. Under MNAR no standard imputer can fully correct the problem, and an indicator or knowledge of the cause may help."

---

## 11. Leakage: fit the imputer on train only

**Definition:** **data leakage** (Day 1) is using information that the model will not have at prediction time. Two common imputer mistakes: **fit on train + validation together**, and **let the target column into the imputer** (for example by imputing the whole table before choosing the features).

We use the MAR holes of section 10, with 20 runs, and a KNN imputer.

```python
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

cars = pd.read_csv("datasets/automobile.csv", na_values=["?"]).dropna(subset=["price"])
order = np.random.default_rng(42).permutation(len(cars))
train, val = cars.iloc[order[:121]], cars.iloc[order[121:161]]
columns = ["engine_size", "curb_weight", "wheel_base", "width", "highway_mpg", "symboling", "height"]
scores = {"honest: fit on train": [], "leak: fit on train + val": [], "leak: target inside imputer": []}

for seed in range(20):
    rng = np.random.default_rng(seed)
    X, X_val = train[columns].astype(float), val[columns].astype(float)
    X.loc[rng.random(len(X)) < 0.8 * train["curb_weight"].rank(pct=True), "engine_size"] = np.nan
    X_val.loc[rng.random(len(X_val)) < 0.8 * val["curb_weight"].rank(pct=True), "engine_size"] = np.nan
    for name in scores:
        if name.endswith("inside imputer"):               # the target is in the table: wrong!
            table = pd.concat([X.assign(price=train["price"]), X_val.assign(price=val["price"])])
            filled = make_pipeline(StandardScaler(), KNNImputer()).fit_transform(table)[:, :7]
            A, B = filled[:len(X)], filled[len(X):]
        else:
            rows = X if name.startswith("honest") else pd.concat([X, X_val])
            pipe = make_pipeline(StandardScaler(), KNNImputer()).fit(rows)
            A, B = pipe.transform(X), pipe.transform(X_val)
        pred = LinearRegression().fit(A, train["price"]).predict(B)
        scores[name].append(np.sqrt(np.mean((val["price"] - pred) ** 2)))

for name, values in scores.items():
    print(f"{name:<29}val RMSE {np.mean(values):.0f}")
```
```output
honest: fit on train         val RMSE 5114
leak: fit on train + val     val RMSE 5080
leak: target inside imputer  val RMSE 4980
```

- Fitting on train + validation gives a **small fake gain** (5,114 → 5,080).
- With the target inside, the score looks **better still** (4,980). It is **fake**: for a new car you do **not know** the price, so the imputer cannot use it. (This third row also fits on train + validation, so it has **both** mistakes.)

A leak is not always big (here 1% and 3%; with a **mean** imputer, or on the natural holes of section 9, it changes very little). It is **still wrong**, because you cannot know in advance when it will matter.
In scikit-learn, put the imputer **inside a `Pipeline`** (Day 15), so `fit` sees training rows only.

**Quick check:** why is "fill all missing values, then split" a bad order?

**Interview answer:**
> "I split first and fit the imputer on the training data only, usually inside a pipeline. Otherwise information from validation or test rows, or from the target, leaks into training."

---

## 12. Error analysis

We take the simple choice of section 9 (**median + indicator**) and look at the worst validation cars.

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
imputer = SimpleImputer(strategy="median", add_indicator=True).fit(train[features])
model = LinearRegression().fit(imputer.transform(train[features]), train["price"])

report = val[["make", "body_style", "price", "engine_size", "normalized_losses"]].copy()
report["predicted"] = model.predict(imputer.transform(val[features])).round()
report["error"] = report["price"] - report["predicted"]
print(report.sort_values("error", key=abs, ascending=False).head(5).to_string())

luxury = val["make"].isin(["bmw", "jaguar", "mercedes-benz", "porsche"])
for title, group in [("rating missing?", val["normalized_losses"].isna()),
                     ("make is bmw, jaguar, mercedes-benz or porsche?", luxury)]:
    print(title)
    stats = report.groupby(group)["error"].agg(rows="count", mean_error="mean",
                                               MAE=lambda e: e.abs().mean())
    print(stats.round(0).to_string())
```
```output
              make   body_style    price  engine_size  normalized_losses  predicted    error
128        porsche  convertible  37028.0          194                NaN    24968.0  12060.0
74   mercedes-benz      hardtop  45400.0          304                NaN    36364.0   9036.0
12             bmw        sedan  20970.0          164              188.0    14124.0   6846.0
72   mercedes-benz  convertible  35056.0          234              142.0    28545.0   6511.0
102         nissan        wagon  14399.0          181              108.0    20708.0  -6309.0
rating missing?
                   rows  mean_error     MAE
normalized_losses
False                34       385.0  2293.0
True                  6      4514.0  4816.0
make is bmw, jaguar, mercedes-benz or porsche?
       rows  mean_error     MAE
make
False    33      -200.0  1821.0
True      7      6682.0  6682.0
```

- Four of the five worst cars are luxury cars, and the model prices them **too low**: about **6,700 too low** on average over the 7 luxury cars. The features describe the **brand** poorly.
  `make` is a text column: Day 10 shows how to encode it. I chose this group **after** seeing the worst rows, so treat it as an explanation to test, not as proof. The fifth car, a Nissan wagon, is priced too high.
- Rows with a **missing rating** have a **higher** error (MAE 4,816 against 2,293). But two of the five worst cars are luxury cars with a missing rating (section 3: missing ratings go with expensive makes).
  So the imputer may not be the cause: those cars are simply **harder to price**.

**Quick check:** the group with missing values has a **higher** MAE than the others. Does that prove the imputation is bad?

**Interview answer:**
> "I check errors separately for rows with missing values and for special groups. The biggest errors often point to a missing feature or an unusual group, not to the imputer."

---

## 13. Improve: the outlier ladder

The missing-value ladder was V1 to V4 in section 9. Now we fix the imputer (median + indicator) and change **only the outlier plan**. All limits come from **training rows**. The engine check (section 7) uses only the car's own columns, so it can also run on new cars.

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
long_tails = ["engine_size", "horsepower", "compression_ratio", "normalized_losses", "stroke"]
x = train[long_tails].astype(float)
q1, q3 = x.quantile(0.25), x.quantile(0.75)
low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
cylinders = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8, "twelve": 12}

def bad_engine(part):                       # the check across columns of section 7
    implied = np.pi / 4 * part["bore"] ** 2 * part["stroke"] * part["num_of_cylinders"].map(cylinders)
    return ((part["engine_size"] / implied - 1).abs() > 0.25).to_numpy()

def run(name, train_rows, caps=None, val_mask=None):
    tr, va = train.loc[train_rows, features].astype(float), val[features].astype(float)
    if caps is not None:                    # the same limits for train and val
        for part in (tr, va):
            part[long_tails] = part[long_tails].clip(caps[0], caps[1], axis=1)
    imputer = SimpleImputer(strategy="median", add_indicator=True).fit(tr)
    model = LinearRegression().fit(imputer.transform(tr), train.loc[train_rows, "price"])
    error = (val["price"] - model.predict(imputer.transform(va))).to_numpy()
    if val_mask is not None:
        error = error[val_mask]
    print(f"{name:<38}{len(tr):>6}{len(error):>6}{np.sqrt(np.mean(error ** 2)):>10.0f}"
          f"{np.abs(error).mean():>9.0f}")
    return error

everyone = pd.Series(True, index=train.index)
iqr_ok = ~((x < low) | (x > high)).any(axis=1)
print(f"{'outlier plan':<38}{'train':>6}{'val':>6}{'val RMSE':>10}{'val MAE':>9}")
e0 = run("O0 keep everything", everyone)
run("O1 remove IQR flags", iqr_ok)
run("O2 remove rows failing the engine check", pd.Series(~bad_engine(train), index=train.index))
e3 = run("O3 cap at 1st and 99th percentile", everyone, (x.quantile(0.01), x.quantile(0.99)))
run("O4 cap at 5th and 95th percentile", everyone, (x.quantile(0.05), x.quantile(0.95)))

top = np.argmax(e0 ** 2 - e3 ** 2)                         # the car that gains most from capping
rest = np.arange(len(e0)) != top
print(f"O3 gains most on: {val['make'].iloc[top]} {val['body_style'].iloc[top]}, price {val['price'].iloc[top]:.0f}")
print(f"without that car: O0 {np.sqrt(np.mean(e0[rest] ** 2)):.0f} -> O3 {np.sqrt(np.mean(e3[rest] ** 2)):.0f}")

val_ok = ~((val[long_tails] < low) | (val[long_tails] > high)).any(axis=1).to_numpy()
print("CHEATING: also remove the flagged rows from validation")
run("O1 scored on easier rows", iqr_ok, val_mask=val_ok)
run("O0 scored on easier rows", everyone, val_mask=val_ok)
```
```output
outlier plan                           train   val  val RMSE  val MAE
O0 keep everything                       121    40      3707     2672
O1 remove IQR flags                       94    40      5506     3539
O2 remove rows failing the engine check   117    40      3675     2640
O3 cap at 1st and 99th percentile        121    40      3516     2621
O4 cap at 5th and 95th percentile        121    40      4442     2933
O3 gains most on: porsche convertible, price 37028
without that car: O0 3219 -> O3 3106
CHEATING: also remove the flagged rows from validation
O1 scored on easier rows                  94    27      2334     1786
O0 scored on easier rows                 121    27      2680     1934
```

| Step | What really happened |
|---|---|
| O1 (remove many rows) | RMSE got much **worse**. The IQR rule removed 27 of 121 cars, among them all 7 diesel cars, so the model learned less about many kinds of cars |
| O2 (remove 4 cars that fail the engine check) | a **tiny** gain. The rule is clear and can be stated in advance, but the effect is small |
| O3 (cap at 1% and 99%) | the **best** RMSE: 3,707 → 3,516. About **40%** of this gain comes from one car (the Porsche convertible): without it, 3,219 → 3,106 |
| O4 (cap harder) | **much worse**: too much real information was cut |
| cheating rows | RMSE falls to about 2,300 to 2,700. **Fake:** 13 hard cars were removed from the exam. Even the **unchanged** model "improves" |

We picked O3 by looking at validation scores, so its validation score is a little **optimistic**, and with only 40 validation cars a gain of 190 is **not certain**. The 40 test rows stay unused. In a real project you would check them once, at the very end.

**Quick check:** why is O1's score on "easier rows" not comparable with O0's normal score?

**Interview answer:**
> "I test outlier treatments on the same full validation set. Heavy removal often hurts. Mild capping can help, but I check whether one row explains the gain."

---

## 14. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `df.isna()`, `df.fillna(value)` | finds, then fills | first look, simple rules | check how the file was read (`na_values`): a marker like `?` is invisible by default. Compute `value` from train yourself |
| `SimpleImputer` | mean, median, mode, constant; `add_indicator=True` adds 0/1 columns | most pipelines | it only flags columns that had holes in `fit` |
| `KNNImputer` | neighbour average | related columns, small or medium data | scale first; slow on big data |
| `IterativeImputer` | models each column from the others | related columns | experimental; scale first as a safe habit |
| `df.quantile`, `df.clip` | percentile caps | winsorizing | learn caps on train |
| `scipy.stats.mstats.winsorize` | winsorize by count | one-off analysis | it learns from the data you pass: not for new rows |
| `Pipeline` | joins steps | real projects | prevents many leaks (Day 15) |

For **time series**, forward fill (use the last known value) is common. Backward fill uses the **future**, so be careful: it can leak.

---

## 15. Summary

| Idea | One line |
|---|---|
| Missing types | MCAR: nothing; MAR: observed things; MNAR: the hidden value itself. Data can speak against MCAR, but cannot separate MAR from MNAR |
| Hidden missing | a file can mark missing with `?`: tell pandas, or the columns become text |
| Simple fill | mean, median, mode; less variance |
| KNN, iterative | use other columns; scale first as a habit |
| Indicator | keeps "it was missing" |
| Outliers | IQR, z (can be masked), modified z, checks across columns. Then: correct, keep, remove (train only), cap, transform |
| Leakage | split first; fit on train; keep the target out |
| Real data | strategies were close; drop rows was worst; 1% caps gave the best RMSE |

**Done when:** you have a table with numbers for each strategy (section 9) and you can say which one you would use, **and why**. Also say if the differences are big enough to matter.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
