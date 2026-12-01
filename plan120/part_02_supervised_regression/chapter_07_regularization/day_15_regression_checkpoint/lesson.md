# Day 15 — Regression checkpoint: the Price predictor

[← Day page](README.md)

This is the **checkpoint** of Part 2. You put the steps of Days 1–14 into **one pipeline**, save it, serve it, and prove the improvement with a results table.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Section 7 takes a few minutes.

The file [price_tools.py](price_tools.py) holds the shared code that later blocks import.

---

## 1. The idea: one recipe for training and for real use

**A story.** A bakery tests a new cake in its kitchen. The shop then bakes it **from memory**, with a slightly different oven and a different amount of sugar. The cakes in the shop are worse than the test cakes. The fix: **one written recipe**, used in both places.

A model has the same problem. Before the model, the data is cleaned, filled, encoded and scaled. If the real system does these steps **differently**, the predictions go wrong. This is called **training–serving skew**.

| Word | Definition |
|---|---|
| **Transformer** | a step with `fit` (learn from data, for example a median) and `transform` (apply it) |
| **Estimator / model** | a step with `fit` and `predict` |
| **Pipeline** | steps joined **in order** into one object with `fit` and `predict` |
| **ColumnTransformer** | sends **different columns** to different steps, then joins the results |

There is **no new equation** today. There is one rule:

```text
fit on TRAIN  →  transform EVERYTHING (train, validation, test, new data)
```

**Quick check:** In your own words, what is training–serving skew?

**Interview answer:**
> "I put all preprocessing and the model into one pipeline. It is fitted on training data only, and the same fitted object is used for validation, test and production. That prevents leakage from preprocessing and removes a common cause of training-serving skew."

---

## 2. The rule by hand, then in code

**Tiny practice numbers.** One column. Training values: 10, 20, 30 and one missing (`?`). New values: `?` and 50.

| Step | Calculation (from **training** rows only) |
|---|---|
| median of the known training values | median of 10, 20, 30 = **20** |
| fill the training column | 10, 20, 30, 20 |
| mean of the filled column | 80 ÷ 4 = **20** |
| standard deviation (divide by n) | √((100 + 0 + 100 + 0) ÷ 4) = √50 = **7.071** |
| new `?` | fill with 20, then (20 − 20) ÷ 7.071 = **0** |
| new 50 | (50 − 20) ÷ 7.071 = **4.243** |

**The wrong way** is to fit on all six values. The median of 10, 20, 30, 50 is 25, and the mean and spread change too. Then information from the new rows has **leaked** into the preparation.

```python
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

train = np.array([10.0, 20.0, 30.0, np.nan])
new = np.array([np.nan, 50.0])

# from scratch
median = np.nanmedian(train)
filled = np.where(np.isnan(train), median, train)
mean, std = filled.mean(), filled.std()
mine = (np.where(np.isnan(new), median, new) - mean) / std
print("median", median, "| mean", mean, "| std", round(std, 3))
print("new values, prepared:", mine.round(3))

# library
steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(train[:, None])
print("same as scikit-learn:", np.allclose(mine, steps.transform(new[:, None]).ravel()))

# the wrong way: fit on everything
leaky = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(np.r_[train, new][:, None])
print("train value 10 becomes: right", round(steps.transform([[10.0]])[0, 0], 3),
      "| leaky", round(leaky.transform([[10.0]])[0, 0], 3))
```
```output
median 20.0 | mean 20.0 | std 7.071
new values, prepared: [0.    4.243]
same as scikit-learn: True
train value 10 becomes: right -1.414 | leaky -1.374
```

**Quick check:** In the table, what would a new value of 20 become?

**Interview answer:**
> "Every number a transformer learns, such as a median, mean or category list, comes from the training data. New data is only transformed."

---

## 3. The data and the rules of the game

**Data:** the `diamonds` table. One row is one diamond, with its price in **US dollars**. The full table has 53,940 rows. We keep a **random sample of 8,000** rows (seed 42) in `datasets/`, so everything runs quickly.

| Column | Meaning |
|---|---|
| `price` | **target:** price in US dollars |
| `carat` | weight (1 carat = 0.2 grams) |
| `cut` | Fair, Good, Very Good, Premium, Ideal |
| `color` | D (best) to J (worst) |
| `clarity` | I1 (worst), SI2, SI1, VS2, VS1, VVS2, VVS1, IF (best) |
| `x`, `y`, `z` | length, width and depth in millimetres |
| `depth` | total depth as a percent: about z ÷ mean(x, y) × 100 |
| `table` | width of the top face as a percent of the widest point |

```python
from price_tools import FEATURES, load_diamonds, split_rows
import pandas as pd

raw = pd.read_csv("datasets/diamonds_sample.csv")
d = load_diamonds()                       # also drops exact duplicate rows
train, val, test = split_rows(len(d))     # 70 / 15 / 15, seed 42
print("rows:", len(raw), "| duplicates dropped:", len(raw) - len(d))
print("train", len(train), "| validation", len(val), "| test", len(test))
print("rows with a size of 0 mm:", int((d[["x", "y", "z"]] == 0).any(axis=1).sum()),
      "| of them in training:", int((d.iloc[train][["x", "y", "z"]] == 0).any(axis=1).sum()))
print("missing cells in the data:", int(d[FEATURES].isna().sum().sum()))
print("\ncorrelation with price, TRAINING rows:")
print(d.iloc[train].corr(numeric_only=True)["price"].drop("price").sort_values(key=abs, ascending=False).round(3))
```
```output
rows: 8000 | duplicates dropped: 5
train 5596 | validation 1199 | test 1200
rows with a size of 0 mm: 1 | of them in training: 0
missing cells in the data: 0

correlation with price, TRAINING rows:
carat    0.921
y        0.888
x        0.886
z        0.879
table    0.133
depth   -0.029
Name: price, dtype: float64
```

- We drop exact **duplicates** before splitting. A copy of a row in both training and test would make the test too easy.
- A size of **0 mm** is impossible. It is a **hidden missing value**.
- The training rows have **no missing values**. We still put imputers in the pipeline: **new data in real use can have gaps**.
- **The test rows stay locked** until section 9.

**Metrics** (Day 12), all in dollars except the last: **RMSE**, **MAE**, and **median % error**: the middle value of |error| ÷ true price × 100.

**Quick check:** Why must duplicates be removed before the split, not after?

**Interview answer:**
> "Before modelling I check duplicates, impossible values and missing values. I split early, keep the test set locked, and learn every cleaning value from the training rows."

---

## 4. The full pipeline: impute → encode → scale → model

```text
              ┌─ numbers (6) ─ impute median ─ scale ───────────┐
table ─ clean ┤                                                 ├─ powers ─ scale ─ model
              └─ words (3)  ─ impute most frequent ─ one-hot ───┘   (V4 only)

target: learn log(price), then turn predictions back into dollars with exp
```

- **Clean:** None becomes NaN, a size of 0 mm becomes NaN, and numbers must be numbers.
- **Encode:** one-hot (Day 10). `handle_unknown="ignore"` means: a new, unseen word gives zeros in all its columns instead of a crash. (Ordered encoding is possible too; [dataset practice](dataset_practice.md) compares them.)
- **log(price):** prices are very skewed (Day 11). `TransformedTargetRegressor` takes the log before fitting and applies `exp` to predictions.

Here is the whole pipeline, written out:

```python
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from price_tools import FEATURES, NUMBERS, WORDS, clean_table, load_diamonds, price_model, split_rows

d = load_diamonds()
train, val, _ = split_rows(len(d))
X, y = d[FEATURES], d.price.to_numpy(float)

numbers = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
words = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                  ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
pipeline = Pipeline([
    ("clean", FunctionTransformer(clean_table)),
    ("columns", ColumnTransformer([("numbers", numbers, NUMBERS), ("words", words, WORDS)])),
    ("model", LinearRegression()),
])
model = TransformedTargetRegressor(pipeline, func=np.log, inverse_func=np.exp)
model.fit(X.iloc[train], y[train])

print("input columns:", len(FEATURES))
print("columns after the ColumnTransformer:", model.regressor_[:-1].transform(X.iloc[val]).shape[1])
shared = price_model(LinearRegression()).fit(X.iloc[train], y[train])
print("same predictions as price_tools.price_model:",
      np.allclose(model.predict(X.iloc[val]), shared.predict(X.iloc[val])))
print("first 3 predictions:", model.predict(X.iloc[val[:3]]).round(0))
```
```output
input columns: 9
columns after the ColumnTransformer: 26
same predictions as price_tools.price_model: True
first 3 predictions: [12091.  3289.   825.]
```

**A trap that appears later.** A saved model remembers `clean_table` by its **name**, not by its code. So `clean_table` must live in a **file that can be imported** (`price_tools.py`). If it lived only in your training script or a notebook, loading the model in another program would fail.

**Quick check:** Where does the median used to fill a missing `carat` in new data come from?

**Interview answer:**
> "A ColumnTransformer applies different preprocessing to numeric and categorical columns. The whole thing is a Pipeline ending in the model, so one fit and one predict run every step."

---

## 5. Why every step must be inside cross-validation

Cross-validation (CV) cuts the training rows into 5 parts; Day 40 teaches it fully. The **whole pipeline** must be fitted again inside each part.

Here is why, with **made-up pure noise**. There are 100 rows and 5,000 columns of random numbers. The target is random too. **Nothing can predict it.** We choose the 20 columns that correlate most with the target.

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)
X = rng.normal(size=(100, 5000))
y = rng.normal(size=100)
cv = KFold(5, shuffle=True, random_state=42)
score = "neg_root_mean_squared_error"

chosen = SelectKBest(f_regression, k=20).fit_transform(X, y)        # WRONG: uses all rows
wrong = -cross_val_score(LinearRegression(), chosen, y, cv=cv, scoring=score)
inside = make_pipeline(SelectKBest(f_regression, k=20), LinearRegression())   # RIGHT
right = -cross_val_score(inside, X, y, cv=cv, scoring=score)

print("guess the mean, RMSE about   :", round(float(y.std()), 3))
print("selection OUTSIDE CV (wrong) :", round(float(wrong.mean()), 3))
print("selection INSIDE the pipeline:", round(float(right.mean()), 3))
```
```output
guess the mean, RMSE about   : 1.077
selection OUTSIDE CV (wrong) : 0.735
selection INSIDE the pipeline: 1.241
```

Selecting **outside** CV makes pure noise look **predictable**: much better than guessing the mean. The selection step had already seen the rows used for scoring. **Inside** the pipeline, the truth appears: it is worse than guessing.

Scaling or imputing outside CV usually leaks much **less** than this. But the same rule covers all of them, so you never need to judge which leak is small.

**Quick check:** Which steps must be inside the pipeline: only the model, or all learned steps?

**Interview answer:**
> "Any step that learns from data, including feature selection, imputation and scaling, must be inside the cross-validation loop. Otherwise the CV score is too optimistic."

---

## 6. The Price predictor ladder: V1 to V3, and a surprise

| Version | From | What it uses |
|---|---|---|
| V1 | Day 1 | the mean price of training rows |
| V2 | Day 4 | one feature: the one with the strongest training correlation, `carat` |
| V3a | Days 7–10 | all features, cleaning pipeline, linear model on **price** |
| V3b | Day 11 | the same, on **log(price)** |
| V4 without penalty | Day 14 | degree-2 powers and pairs, plain least squares |

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from price_tools import FEATURES, load_diamonds, price_model, split_rows

d = load_diamonds()
train, val, _ = split_rows(len(d))
X, y = d[FEATURES], d.price.to_numpy(float)
cv = KFold(5, shuffle=True, random_state=42)

def measures(p):
    e = y[val] - p
    return (f"val RMSE {np.sqrt(np.mean(e ** 2)):7.1f}  MAE {np.mean(np.abs(e)):7.1f}  "
            f"median err {np.median(np.abs(e) / y[val]) * 100:5.1f}%  prices <= 0: {(p <= 0).sum()}")

print("V1 mean baseline    ", measures(np.full(len(val), y[train].mean())))
versions = [("V2 carat only       ", LinearRegression(), X[["carat"]]),
            ("V3a all, price      ", price_model(LinearRegression(), log_price=False), X),
            ("V3b all, log price  ", price_model(LinearRegression()), X),
            ("V4 no penalty       ", price_model(LinearRegression(), degree=2), X)]
for name, model, table in versions:
    with np.errstate(over="ignore"):                       # silence the overflow warning of V4
        folds = -cross_val_score(model, table.iloc[train], y[train], cv=cv,
                                 scoring="neg_root_mean_squared_error")
    model.fit(table.iloc[train], y[train])
    print(name, measures(model.predict(table.iloc[val])))
    print("                     CV RMSE of the 5 folds:", ", ".join(f"{s:.4g}" for s in folds))
```
```output
V1 mean baseline     val RMSE  4139.0  MAE  3070.9  median err  76.1%  prices <= 0: 0
V2 carat only        val RMSE  1565.8  MAE  1010.3  median err  27.7%  prices <= 0: 32
                     CV RMSE of the 5 folds: 1596, 1578, 1540, 1649, 1397
V3a all, price       val RMSE  1124.8  MAE   739.0  median err  20.2%  prices <= 0: 87
                     CV RMSE of the 5 folds: 1179, 1176, 1182, 1255, 992.9
V3b all, log price   val RMSE   841.0  MAE   425.6  median err   8.6%  prices <= 0: 0
                     CV RMSE of the 5 folds: 793.8, 779, 835.2, 844.8, 789.3
V4 no penalty        val RMSE   654.3  MAE   343.0  median err   6.9%  prices <= 0: 0
                     CV RMSE of the 5 folds: 669.8, 1257, 1300, 3.412e+08, 1790
```

![Predicted against true price for V3a and V4 on validation rows](plots/predicted_vs_true.png)

(The right panel shows the final V4 of section 7. It has a penalty.)

**What the ladder shows**
- From V1 to V3b, each step lowers validation RMSE: 4,139 → 1,565.8 → 1,124.8 → 841.0.
- Working on **price**, V2 and V3a predict **zero or negative prices** (32 and 87 of the 1,199 validation diamonds). A price cannot be negative.
- **log(price)** (V3b) fixes that: `exp` of any number is above 0. The median error also falls from 20.2% to 8.6%.
- **V4 without a penalty has the lowest validation RMSE so far** (654.3). But look at its CV folds. One fold has an RMSE of about **341 million** dollars, and three more folds are far worse than the validation score. If we had checked only validation, we could have shipped a time bomb.

![RMSE of each cross-validation fold for three models](plots/cv_folds.png)

The black squares are V4 **with** a penalty (section 7). They stay low in every fold.

### Find the row that breaks the model
Do not guess. Find the fold, then the prediction, then the row.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from price_tools import FEATURES, load_diamonds, price_model, split_rows

d = load_diamonds()
train, _, _ = split_rows(len(d))
X, y = d[FEATURES], d.price.to_numpy(float)

for fold, (fit_part, score_part) in enumerate(KFold(5, shuffle=True, random_state=42).split(train), 1):
    model = price_model(LinearRegression(), degree=2).fit(X.iloc[train[fit_part]], y[train[fit_part]])
    p = model.predict(X.iloc[train[score_part]])
    print(f"fold {fold}: highest predicted price ${p.max():,.0f}")
    if p.max() > 1_000_000:
        row = d.iloc[train[score_part][np.argmax(p)]]
        print(row.to_string())
        print("z that fits this depth:", round(row.depth / 100 * (row.x + row.y) / 2, 2), "mm")
print("highest TRUE price in the training rows: $" + f"{y[train].max():,.0f}")
```
```output
fold 1: highest predicted price $20,897
fold 2: highest predicted price $39,936
fold 3: highest predicted price $56,783
fold 4: highest predicted price $11,412,561,010
carat       1.41
cut        Ideal
color          H
clarity      VS1
depth       60.7
table       56.0
price       9752
x           7.31
y           7.22
z           1.41
z that fits this depth: 4.41 mm
fold 5: highest predicted price $57,452
highest TRUE price in the training rows: $18,823
```

**The cause.** Fold 4 predicted **11.4 billion dollars** for one diamond. Its `z` is 1.41 mm, **the same number as its carat**. From its depth (60.7%), z should be about **4.41 mm**. So it is very likely a typing error, but we cannot be sure without the source.
- Powers and pairs of columns turn a strange input into a huge number. Then `exp` makes it astronomically large.
- Folds 2, 3 and 5 also predict 39,936 to 57,452 dollars, while no training diamond costs more than 18,823. Powers without a penalty can **extrapolate** (guess outside the usual range) very badly.
- No validation row happened to trigger this. CV scores **each training row once**, so it met the bad rows.

We could add a cleaning rule from the depth formula ([dataset practice](dataset_practice.md), lesson 4, tries it). The pipeline of this lesson does **not** use that rule. Instead we control the weights with a **penalty**, which also protects against strange rows that we have not seen yet. A penalty does not make every strange input safe, so section 10 also checks the input.

**Quick check:** Why did the single validation set not warn us?

**Interview answer:**
> "A polynomial model in log space can extrapolate badly, and exp makes the error enormous. Cross-validation exposed it. I look for the exact row, which was a data error, and I control the model with a penalty."

---

## 7. Ridge, Lasso and ElasticNet inside CV: V4

Now the penalty (Day 14). One `GridSearchCV` compares the three families on the **whole pipeline**. `l1_ratio = 1.0` is **Lasso**. CV uses training rows only.

(This block fits many models. It takes a few minutes.)

```python
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GridSearchCV, KFold

from price_tools import FEATURES, load_diamonds, price_model, split_rows

d = load_diamonds()
train, val, _ = split_rows(len(d))
X, y = d[FEATURES], d.price.to_numpy(float)

grid = [
    {"regressor__model": [Ridge()], "regressor__model__alpha": np.logspace(0, 3, 7)},
    {"regressor__model": [ElasticNet(max_iter=20000)], "regressor__model__alpha": [0.0003, 0.001, 0.003],
     "regressor__model__l1_ratio": [0.2, 0.8, 1.0]},
]
search = GridSearchCV(price_model(Ridge(), degree=2), grid, scoring="neg_root_mean_squared_error",
                      cv=KFold(5, shuffle=True, random_state=42)).fit(X.iloc[train], y[train])

results = search.cv_results_
best = {}
for i, params in enumerate(results["params"]):
    ratio = params.get("regressor__model__l1_ratio")
    family = "Ridge" if ratio is None else "Lasso" if ratio == 1.0 else "ElasticNet"
    if family not in best or results["mean_test_score"][i] > results["mean_test_score"][best[family]]:
        best[family] = i

for family, i in best.items():
    params = results["params"][i]
    model = clone(search.estimator).set_params(**clone(params, safe=False)).fit(X.iloc[train], y[train])
    e = y[val] - model.predict(X.iloc[val])
    w = model.regressor_[-1].coef_
    settings = {k.split("__")[-1]: round(float(v), 4) for k, v in params.items() if k != "regressor__model"}
    print(f"{family:<11} CV {-results['mean_test_score'][i]:6.1f} (spread {results['std_test_score'][i]:4.1f})  "
          f"val RMSE {np.sqrt(np.mean(e ** 2)):6.1f}  MAE {np.mean(np.abs(e)):6.1f}  "
          f"median err {np.median(np.abs(e) / y[val]) * 100:4.1f}%  weights used {(w != 0).sum()}/{len(w)}  {settings}")
```
```output
Ridge       CV  627.6 (spread 24.1)  val RMSE  648.1  MAE  347.3  median err  7.2%  weights used 318/377  {'alpha': 31.6228}
ElasticNet  CV  628.8 (spread 32.6)  val RMSE  661.5  MAE  348.6  median err  7.4%  weights used 160/377  {'alpha': 0.001, 'l1_ratio': 0.8}
Lasso       CV  633.9 (spread 35.4)  val RMSE  678.9  MAE  353.8  median err  7.6%  weights used 155/377  {'alpha': 0.001, 'l1_ratio': 1.0}
```

- All three penalties are **stable**: no exploding fold. Their CV scores (627.6 to 633.9) are clearly better than V3b (about 808, the mean of its five folds).
- Ridge, ElasticNet and Lasso differ by about 6 CV points or less, while each score changes much more from fold to fold (spread 24 to 35). Compared **fold by fold**, Ridge wins some folds and ElasticNet wins others. We treat the three as a **tie**.
- ElasticNet and Lasso use fewer weights (160 and 155). Ridge shows 318, not 377, because 59 columns are **always 0**: a diamond cannot be both "Fair" and "Good", so that product is always 0.
- The chosen ElasticNet settings (α = 0.001, `l1_ratio` = 0.8) are inside the grid, not at its edge.
- On this one validation set, V4 without a penalty scored a little **lower** (654.3) than V4 with ElasticNet (661.5). We still reject it: its CV shows that it can fail enormously.

**V4 = polynomial + ElasticNet:** CV 628.8, validation RMSE 661.5, median error 7.4%.

**Quick check:** Why did we search on the whole pipeline and not only on the final model?

**Interview answer:**
> "I compare model families with the same pipeline, the same folds and the same metric. If the gap is small and the winner changes from fold to fold, I call it a tie and choose by other needs, such as speed or fewer features."

---

## 8. Error analysis by slice (validation rows)

An average hides who suffers. A **slice** is a group of rows, such as one price band or one clarity grade. We study V4 on the validation rows. The model was fitted on training rows only.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet

from price_tools import FEATURES, load_diamonds, price_model, split_rows

d = load_diamonds()
train, val, _ = split_rows(len(d))
X, y = d[FEATURES], d.price.to_numpy(float)
v4 = price_model(ElasticNet(alpha=0.001, l1_ratio=0.8, max_iter=20000), degree=2).fit(X.iloc[train], y[train])

report = d.iloc[val].copy()
report["predicted"] = v4.predict(X.iloc[val]).round(0)
report["error"] = report.price - report.predicted                 # positive: guessed too LOW
report["abs_error"] = report.error.abs()
report["pct_error"] = report.abs_error / report.price * 100
report["price_band"] = pd.cut(report.price, [0, 1000, 2500, 5000, 10000, 20000],
                              labels=["up to 1000", "1001-2500", "2501-5000", "5001-10000", "above 10000"])

def slices(column):
    return report.groupby(column, observed=True).agg(
        rows=("price", "size"), mae=("abs_error", "mean"), median_pct=("pct_error", "median"),
        mean_error=("error", "mean")).round(1)

print(slices("price_band"))
print()
clarity = slices("clarity")
clarity.insert(0, "train_rows", d.iloc[train].clarity.value_counts())
print(clarity.loc[["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]])
print()
print(report.nlargest(5, "abs_error")[["carat", "cut", "color", "clarity", "price", "predicted", "error"]]
      .to_string(index=False))
```
```output
             rows     mae  median_pct  mean_error
price_band
up to 1000    324    72.2         9.3       -10.0
1001-2500     300   137.8         7.2       -14.9
2501-5000     275   325.5         6.5       -27.8
5001-10000    168   549.6         6.6        -2.7
above 10000   132  1298.5         8.4       135.3

         train_rows  rows    mae  median_pct  mean_error
clarity
I1               90    15  742.4        16.2      -517.9
SI2             966   220  557.1         7.1       -23.5
SI1            1309   322  293.3         6.9         9.7
VS2            1273   259  308.7         7.3         3.4
VS1             863   164  315.0         7.4       -30.3
VVS2            528   112  247.8         9.4       -26.8
VVS1            387    74  253.4         7.2       123.5
IF              180    33  355.1         6.7       297.8

 carat       cut color clarity  price  predicted   error
  2.00      Good     D     VS2  17760    22073.0 -4313.0
  2.00      Good     D     SI2  10528    14828.0 -4300.0
  1.83 Very Good     F     SI1  11782    15934.0 -4152.0
  1.12     Ideal     E    VVS1  14407    10304.0  4103.0
  1.27     Ideal     F     VS2   6543     9948.0 -3405.0
```

**What we learn**
- The error **in dollars** grows with the price: MAE 72.2 for the cheapest band and 1,298.5 above 10,000 dollars.
- **In percent**, the cheapest band (9.3%) and the most expensive band (8.4%) are the worst.
- `mean_error` is true − predicted. **Negative** means the model guessed **too high**.
- **I1** (the worst clarity) is the worst clarity slice: median error 16.2%, and on average 517.9 dollars too high. It is **rare**: 90 training rows. With only 15 validation rows, this number is also uncertain.
- **IF** and **VVS1** (the best grades) are guessed too low on average.
- The 5 worst rows are all above 1 carat. They are missed by about 3,400 to 4,300 dollars, in both directions. The table may be missing information that affects price; we cannot tell from these columns.

**Ideas to try next** (on validation only): more rows of rare grades, extra features, or a model that fits percent errors. Do not use anything that is computed from the price: that would be leakage.

**Quick check:** Which price band has the largest mean absolute error in dollars? Which has the largest percent error?

**Interview answer:**
> "I report errors by slice, such as price band and category, not only one average. I look at the worst rows and ask whether the data is wrong, a feature is missing, or the group is rare."

---

## 9. The final test: one time only

**Decide before you look.** Our rule: **V4 (ElasticNet)** is the final model. Ridge tied with it (section 7), and V4 uses fewer columns. Now we fit V4 on **training + validation** rows and score the **test** rows **once**.

```python
import numpy as np
from sklearn.linear_model import ElasticNet

from price_tools import FEATURES, load_diamonds, price_model, split_rows

d = load_diamonds()
train, val, test = split_rows(len(d))
X, y = d[FEATURES], d.price.to_numpy(float)
final_rows = np.concatenate([train, val])
final = price_model(ElasticNet(alpha=0.001, l1_ratio=0.8, max_iter=20000), degree=2)
final.fit(X.iloc[final_rows], y[final_rows])

for name, p in [("baseline (mean)", np.full(len(test), y[final_rows].mean())),
                ("final V4       ", final.predict(X.iloc[test]))]:
    e = y[test] - p
    print(f"{name} TEST RMSE {np.sqrt(np.mean(e ** 2)):7.1f}  MAE {np.mean(np.abs(e)):7.1f}  "
          f"median err {np.median(np.abs(e) / y[test]) * 100:5.1f}%   ({len(test)} rows)")
```
```output
baseline (mean) TEST RMSE  3994.3  MAE  3000.3  median err  74.6%   (1200 rows)
final V4        TEST RMSE   688.7  MAE   351.6  median err   7.3%   (1200 rows)
```

The test RMSE (688.7) is a little higher than the validation RMSE of V4 (661.5). The median error is almost the same (7.3% and 7.4%). That is a normal kind of difference. (The final model was fitted on more rows: training + validation.)

**The report:** on 1,200 test diamonds, RMSE is about **689 dollars**, MAE about **352 dollars**, and the typical (median) error about **7%**. The baseline RMSE is 3,994 dollars. This holds for diamonds **like these**. Prices change over time, so a real service must keep checking.

**Do not** change the model now to improve the test number. If you do, the test rows become a second validation set, and you no longer have an honest final score.

**Quick check:** The test score is a little different from the validation score. Is that a reason to change the model?

**Interview answer:**
> "I touch the test set once, after all choices are fixed. It estimates performance on new data. If I tuned on it, it would stop being honest."

---

## 10. Save, load, and a new CSV in one call

`joblib.dump` saves the whole fitted pipeline. We also save a small **note** (library version, columns), because a model saved with one scikit-learn version may not load correctly in another.

**Security:** loading a joblib or pickle file **can run code**. Load only files that you made or fully trust.

`datasets/new_diamonds.csv` is **made for practice**: 5 validation rows, with the price removed, the columns reordered, an extra `shop` column, and three problems added: a size of 0, an unknown cut `"Superb"`, and an empty `carat`.

```python
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import ElasticNet

from price_tools import FEATURES, load_diamonds, price_model, split_rows

d = load_diamonds()
train, val, _ = split_rows(len(d))
X, y = d[FEATURES], d.price.to_numpy(float)
rows = np.concatenate([train, val])
model = price_model(ElasticNet(alpha=0.001, l1_ratio=0.8, max_iter=20000), degree=2).fit(X.iloc[rows], y[rows])

def predict_csv(model_path, csv_path):
    """One call: new CSV in, prices out."""
    saved = joblib.load(model_path)                 # only load files you trust
    table = pd.read_csv(csv_path)
    missing = [c for c in saved["columns"] if c not in table.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return saved["model"].predict(table[saved["columns"]])

with tempfile.TemporaryDirectory() as folder:        # in a real project, use a models/ folder
    path = Path(folder) / "price_model.joblib"
    joblib.dump({"model": model, "columns": FEATURES, "sklearn": sklearn.__version__}, path)
    reloaded = joblib.load(path)
    print("saved with scikit-learn", reloaded["sklearn"])
    print("same predictions after reload:",
          np.array_equal(model.predict(X.iloc[val]), reloaded["model"].predict(X.iloc[val])))

    prices = predict_csv(path, "datasets/new_diamonds.csv")
    new = pd.read_csv("datasets/new_diamonds.csv")[["carat", "cut", "z"]]
    new["predicted"] = prices.round(0)
    new["same_row_unchanged"] = model.predict(X.iloc[val[:5]]).round(0)
    new["true_price"] = y[val[:5]]
    print(new.to_string(index=False))

    pd.read_csv("datasets/new_diamonds.csv").drop(columns="clarity").to_csv(Path(folder) / "bad.csv", index=False)
    try:
        predict_csv(path, Path(folder) / "bad.csv")
    except ValueError as problem:
        print("\nbad file ->", problem)
```
```output
saved with scikit-learn 1.8.0
same predictions after reload: True
 carat       cut    z  predicted  same_row_unchanged  true_price
  2.22 Very Good 5.17    14222.0             14222.0     15047.0
  0.68   Premium 0.00     3353.0              3342.0      2854.0
  0.31    Superb 2.71      896.0               803.0       789.0
   NaN   Premium 3.75     3259.0              4182.0      4137.0
  1.21   Premium 4.18     6210.0              6210.0      6031.0

bad file -> missing columns: ['clarity']
```

(`same_row_unchanged` is what the model says for the original row, before we added the problem. These 5 rows were used to fit this final model, so their errors look kinder than on truly new rows.)

The whole file went through **in one call**. The extra `shop` column was ignored, and the new column order did not matter. But look at rows 1–3:

| Row | Problem | What the pipeline did, without any error message |
|---|---|---|
| 0 | none | the same price as the original row |
| 1 | z = 0 | treated as missing and filled with the median: 3,353 instead of 3,342 |
| 2 | unknown cut "Superb" | all cut columns became 0: 896 instead of 803 |
| 3 | empty carat | filled with the median carat: **3,259** instead of 4,182 (true price 4,137) |
| 4 | none | the same price as the original row |

How much damage a gap does depends on the row. [Dataset practice](dataset_practice.md), lesson 5, empties the carat of a 2.22-carat diamond, with a much bigger effect.

### Check the input, do not trust silence
The pipeline **does not crash** on bad values. It **guesses**. So check the new rows and **warn** (or refuse) before you trust the price.

```python
import pandas as pd

from price_tools import FEATURES, load_diamonds, split_rows

d = load_diamonds()
train, _, _ = split_rows(len(d))
seen = {column: set(d.iloc[train][column]) for column in ["cut", "color", "clarity"]}
low, high = d.iloc[train].carat.min(), d.iloc[train].carat.max()

new = pd.read_csv("datasets/new_diamonds.csv")
for i, row in new.iterrows():
    problems = [f"{c} is empty" for c in FEATURES if pd.isna(row[c])]
    problems += [f"{c} is 0 mm" for c in ["x", "y", "z"] if row[c] == 0]
    problems += [f"unknown {c} '{row[c]}'" for c in seen if pd.notna(row[c]) and row[c] not in seen[c]]
    if pd.notna(row.carat) and not low <= row.carat <= high:
        problems.append("carat outside the training range")
    print(f"row {i}: {', '.join(problems) if problems else 'ok'}")
```
```output
row 0: ok
row 1: z is 0 mm
row 2: unknown cut 'Superb'
row 3: carat is empty
row 4: ok
```

**Quick check:** For which column would you **refuse** to predict if it is empty? Why?

**Interview answer:**
> "I save the fitted pipeline with its column list and library versions. At prediction time I check the schema and the values. A pipeline can silently impute or ignore bad input, so I log or reject suspicious rows."

---

## 11. Wrap it in an API: FastAPI `/predict` + one pytest

An **API** lets other programs ask your model for a prediction over the network. **FastAPI** is a Python library for web APIs. An **endpoint** is one address of the API, here `/predict`.

| Step | What |
|---|---|
| 1 | load the model **once**, when the server starts (not for every request) |
| 2 | receive JSON: `{"rows": [ {...}, ... ]}` |
| 3 | check that **every** row has all the columns; answer with status **422** ("I cannot process this") if something is wrong |
| 4 | call `model.predict`, return JSON |

`TestClient` calls the app **inside Python**, without starting a server. So we can test it. (On this computer, importing it prints a `StarletteDeprecationWarning` about `httpx`. The test still works.)

```python
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sklearn.linear_model import ElasticNet

from price_tools import FEATURES, load_diamonds, price_model, split_rows

class PredictRequest(BaseModel):
    rows: list[dict]

def build_app(model):
    app = FastAPI(title="Price predictor")

    @app.post("/predict")
    def predict(request: PredictRequest):
        if not request.rows:
            raise HTTPException(422, "send at least one row")
        for position, row in enumerate(request.rows):     # check EVERY row
            missing = [c for c in FEATURES if c not in row]
            if missing:
                raise HTTPException(422, f"row {position} is missing columns: {missing}")
        table = pd.DataFrame(request.rows)
        try:
            prices = model.predict(table[FEATURES])
        except ValueError as problem:                     # for example text in a number column
            raise HTTPException(422, f"bad value: {problem}")
        return {"predictions": [round(float(p), 2) for p in prices]}

    return app

d = load_diamonds()
train, val, _ = split_rows(len(d))
model = price_model(ElasticNet(alpha=0.001, l1_ratio=0.8, max_iter=20000), degree=2)
model.fit(d[FEATURES].iloc[train], d.price.iloc[train])
client = TestClient(build_app(model))

good = d[FEATURES].iloc[val[:2]].to_dict(orient="records")

def test_predict():                                       # the one pytest
    answer = client.post("/predict", json={"rows": good})
    assert answer.status_code == 200
    assert np.allclose(answer.json()["predictions"], model.predict(d[FEATURES].iloc[val[:2]]), atol=0.01)
    assert client.post("/predict", json={"rows": [{"carat": 1.0}]}).status_code == 422
    assert client.post("/predict", json={"rows": [good[0], {"carat": 1.0}]}).status_code == 422

test_predict()
print("test passed")
print(client.post("/predict", json={"rows": good}).json())
answer = client.post("/predict", json={"rows": [{**good[0], "carat": "big"}]})
print(answer.status_code, answer.json()["detail"].splitlines()[0])
print(client.post("/predict", json={"rows": []}).json())
```
```output
test passed
{'predictions': [14219.01, 3331.19]}
422 bad value: could not convert string to float: 'big'
{'detail': 'send at least one row'}
```

**Why check every row, and not only the table?** A table made from many rows has a column if **any one** row has it. The other rows get an empty value there. So with only a table check, a second row with just `carat` would get a price, with no error.

**What this API still does not check:** a `null` value, an unknown word, a size of 0, or a negative number. For these, the pipeline can still return a price without any warning (section 10 shows how to check input). In [practice.py](practice.py), your API also reports `rows_with_gaps`.

### Run it as a real server
The day folder has [train_model.py](train_model.py) (train and save) and [app.py](app.py) (the server). From the day folder:

```text
..\..\..\..\venv\Scripts\python.exe train_model.py
..\..\..\..\venv\Scripts\python.exe -m uvicorn app:server --factory
then open http://127.0.0.1:8000/docs
```

These are terminal commands. The checker does not run them, because the second one starts a server that keeps running. Press Ctrl+C to stop it. `train_model.py` writes `price_model.joblib` into this folder; you can delete it at any time and make it again.

This is a **learning** server. A real service also needs login or API keys, limits on request size, logging, and monitoring (later Parts).

**Quick check:** Why load the model once at start-up and not inside `predict`?

**Interview answer:**
> "I load the saved pipeline once at start-up, validate the request, call predict, and return JSON. A test with the FastAPI test client checks that the API gives the same numbers as the model and rejects bad input."

---

## 12. The diabetes story: its one final check

Many days used the diabetes data with the Day 1 split. The book's rule: its **67 test patients** stay untouched **until today**. First the ladder on the Day 1 split:

| Version | Recipe | From |
|---|---|---|
| V1 | training mean | Day 1 |
| V2 | one feature, the strongest training correlation (`bmi`) | Day 4 |
| V3 | all 10 columns, linear | Day 7 (no missing values or text here, so Days 9–10 add nothing) |
| V4 | degree 2 + ElasticNet (α = 0.251, ρ = 0.99), chosen by CV | Day 14 |

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

data = load_diabetes(as_frame=True, scaled=False)
X, y = data.data, data.target.to_numpy()
order = np.random.default_rng(42).permutation(442)
train, val, test = order[:309], order[309:375], order[375:]
cv = KFold(5, shuffle=True, random_state=42)

def linear():
    return make_pipeline(StandardScaler(), LinearRegression())

v4 = make_pipeline(PolynomialFeatures(2, include_bias=False), StandardScaler(),
                   ElasticNet(alpha=10 ** -0.6, l1_ratio=0.99, max_iter=100000))

print(f"V1 mean          val RMSE {np.sqrt(np.mean((y[val] - y[train].mean()) ** 2)):.3f}")
for name, model, cols in [("V2 bmi only     ", linear(), ["bmi"]), ("V3 all 10 linear", linear(), list(X.columns)),
                          ("V4 poly + EN    ", v4, list(X.columns))]:
    A = X[cols].to_numpy()
    folds = -cross_val_score(model, A[train], y[train], cv=cv, scoring="neg_root_mean_squared_error")
    p = model.fit(A[train], y[train]).predict(A[val])
    print(f"{name} val RMSE {np.sqrt(np.mean((y[val] - p) ** 2)):.3f}   CV {folds.mean():.3f}")

# DECISION made before this line (Day 14): keep V3, the simplest of the best.
both = order[:375]
final = linear().fit(X.to_numpy()[both], y[both])
print("\nTEST, used once (67 patients)")
for name, p in [("baseline mean", np.full(len(test), y[both].mean())), ("final V3     ", final.predict(X.to_numpy()[test]))]:
    print(f"{name} RMSE {np.sqrt(np.mean((y[test] - p) ** 2)):.2f}   MAE {np.mean(np.abs(y[test] - p)):.2f}")
```
```output
V1 mean          val RMSE 75.299
V2 bmi only      val RMSE 59.284   CV 63.639
V3 all 10 linear val RMSE 48.528   CV 56.232
V4 poly + EN     val RMSE 49.022   CV 55.848

TEST, used once (67 patients)
baseline mean RMSE 80.90   MAE 67.01
final V3      RMSE 52.11   MAE 43.04
```

- On validation, V3 (48.53) and V4 (49.02) are much better than V2 (59.28) and V1 (75.30). V3 and V4 are a tie (CV 56.23 and 55.85). We chose **V3**, as on Day 14.
- **On the 67 test patients:** V3 has RMSE **52.11** and the baseline **80.90**. The model's RMSE is about 36% lower than the baseline's.
- The test RMSE is higher than the validation RMSE (48.53). A difference like this is normal: validation helped to choose, and with fewer than 70 rows a score moves a lot by chance.

The diabetes test rows are now **used**. Any later change to this model needs **new** data for an honest score.

**Quick check:** Why did we not also compute the test score of V4 to compare?

**Interview answer:**
> "I choose the model with CV and validation, then report one test score for that choice against the baseline. Testing several models and picking the best one would turn the test set into a validation set."

---

## 13. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `Pipeline` / `make_pipeline` | joins steps | almost every model with preparation | step names are used in grids: `step__setting` |
| `ColumnTransformer` | different steps per column group | mixed number and text columns | unlisted columns are **dropped** by default |
| `FunctionTransformer` | your own function as a step | cleaning rules | the function must be **importable** to load the saved model |
| `SimpleImputer` | fill gaps | numbers: median; words: most frequent | `None` in text columns is not treated as missing |
| `OneHotEncoder(handle_unknown="ignore")` | text → 0/1 columns | categories | an unknown word becomes all zeros, **silently** |
| `TransformedTargetRegressor` | transform y, then undo it | log targets | `exp` makes big mistakes even bigger |
| `GridSearchCV` | tune the whole pipeline | settings and model families | slow with large grids |
| `joblib.dump` / `load` | save the fitted object | deployment | **load only trusted files**; keep versions |
| `FastAPI`, `TestClient` | web API and its tests | serving | validate input; add security before real use |

---

## 14. The workflow, the results table and day summary

```text
1. Split first. Lock the test rows
2. Build ONE pipeline: clean → impute → encode → scale → model
3. Baseline, then add one thing at a time (V1, V2, V3, V4)
4. Choose with CV on the whole pipeline; check validation
5. Error analysis by slice; look at the worst rows
6. Fix the final choice, then test ONCE
7. Save with versions and columns; reload and compare
8. Check new input; serve; test the API
9. Write the results table and commit your work
```

### The results table: V1 → V4 (Price predictor)

"CV RMSE" is the mean of the 5 folds on the training rows.

| Version | CV RMSE | Validation RMSE | Median % error (val) | Negative prices (val) |
|---|---|---|---|---|
| V1 mean baseline | not run | 4139.0 | 76.1 | 0 |
| V2 best single feature (carat) | 1552 | 1565.8 | 27.7 | 32 |
| V3a all features + cleaning, price | 1157 | 1124.8 | 20.2 | 87 |
| V3b + log(price) | 808 | 841.0 | 8.6 | 0 |
| V4 without penalty | **broken** (one fold about 341 million) | 654.3 | 6.9 | 0 |
| **V4 polynomial + ElasticNet** | **628.8** | 661.5 | 7.4 | 0 |

**Final test (once), V4:** RMSE **688.7**, MAE 351.6, median error 7.3%. Baseline RMSE 3994.3.

![Validation RMSE of each step of the Price predictor](plots/ladder.png)

| Idea | One line |
|---|---|
| Pipeline | the same steps in training and in real use |
| Fit on train | every learned number comes from training rows |
| CV | fit the whole pipeline again in each fold |
| Worst fold | a huge error in one fold points to a real problem |
| Test | one time, after all choices |
| Saved model | needs importable code, same versions, trusted file |
| New data | the pipeline may guess silently: check input |

**Commit your work** when you finish (the commands, for you to run):
```text
git add plan120/part_02_supervised_regression
git commit -m "Day 15: regression checkpoint, price predictor"
```

**Interview file:** answer the 20 questions in [interview notes](interview_notes.md) **in your own words**, and save your answers in a new file `plan120/interview_regression.md`.

**Done when:** a new CSV goes through the saved pipeline in **one call**, and your [results log](results_log.md) shows V1 → V4.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
