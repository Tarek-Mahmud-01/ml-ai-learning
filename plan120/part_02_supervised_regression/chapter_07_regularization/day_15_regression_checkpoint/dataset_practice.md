# Day 15 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. No model here is fitted or scored on the **test** rows. (Lesson 1 reads the `carat` values of **all** rows, only to show what the wrong way would change.)

| Dataset | One row is... | From |
|---|---|---|
| `diamonds_sample.csv` | one diamond with its price | 8,000 random rows of the seaborn `diamonds` data |
| `new_diamonds.csv` | one "new" diamond with problems | **made for practice** from validation rows |

---

## Lesson 1 — How much would fitting on all rows change? (diamonds)
**Predict:** if the imputer and scaler learned from **all** rows, would the numbers for `carat` change a lot?

```python
from price_tools import load_diamonds, split_rows

d = load_diamonds()
train, _, _ = split_rows(len(d))
for name, rows in [("training rows", d.iloc[train]), ("all rows (wrong)", d)]:
    print(f"{name:<17} carat median {rows.carat.median():.3f}  mean {rows.carat.mean():.4f}  std {rows.carat.std(ddof=0):.4f}")
```

<details><summary>Check after you try</summary>

Very little. The median is 0.700 in both. The mean moves from 0.7967 to 0.7974, and the std from 0.4769 to 0.4790.

This kind of leak is **small** here, with thousands of random rows. It can be larger with little data, with time-ordered data, or with learned things such as target encoding or feature selection (lesson section 5). Keep the rule anyway: it costs nothing.
</details>

---

## Lesson 2 — One-hot or ordered numbers? (diamonds)
`cut`, `color` and `clarity` have a natural order. **Predict:** which gives the lower CV RMSE for the linear log model: one-hot, or one number for each grade?

```python
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import OrdinalEncoder

from price_tools import FEATURES, WORDS, load_diamonds, price_model, split_rows

d = load_diamonds()
train, _, _ = split_rows(len(d))
X, y = d[FEATURES].iloc[train], d.price.to_numpy(float)[train]
cv = KFold(5, shuffle=True, random_state=42)
orders = [["Fair", "Good", "Very Good", "Premium", "Ideal"], list("JIHGFED"),
          ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]]

one_hot = price_model(LinearRegression())
ordered = price_model(LinearRegression())
ordered.regressor.set_params(columns__words=ColumnTransformer(
    [("grade", OrdinalEncoder(categories=orders), WORDS)], verbose_feature_names_out=False))
for name, model in [("one-hot", one_hot), ("ordered numbers", ordered)]:
    folds = -cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    print(f"{name:<16} CV RMSE {folds.mean():.1f}")
```

<details><summary>Check after you try</summary>

**One-hot** wins: CV RMSE **808.4** against **910.0** for ordered numbers.

One number per grade forces equal steps between grades. For a linear model on log(price), each step must then multiply the price by the same factor. One-hot lets each grade have its own effect. It costs more columns (5 + 7 + 8 instead of 3). Other models, such as trees, may behave differently.
</details>

---

## Lesson 3 — Who gets a negative price? (diamonds)
V3a is the linear model on **price**. **Predict:** does it give negative prices to small or to large diamonds?

```python
from sklearn.linear_model import LinearRegression

from price_tools import FEATURES, load_diamonds, price_model, split_rows

d = load_diamonds()
train, val, _ = split_rows(len(d))
model = price_model(LinearRegression(), log_price=False).fit(d[FEATURES].iloc[train], d.price.iloc[train])
table = d.iloc[val].assign(predicted=model.predict(d[FEATURES].iloc[val]))
bad = table[table.predicted <= 0]
print("prices <= 0:", len(bad))
print("carat of these rows:  min", bad.carat.min(), " median", bad.carat.median(), " max", bad.carat.max())
print("their true prices:    min", bad.price.min(), " median", bad.price.median(), " max", bad.price.max())
```

<details><summary>Check after you try</summary>

Mostly **small** diamonds: 87 negative or zero prices, with carat from 0.25 to 0.7 (median 0.32). Their true prices go from 335 to 1,788 dollars.

A straight model on price adds fixed dollar amounts. For small, cheap stones those sums can go below 0. A model on **log(price)** cannot give a negative price.
</details>

---

## Lesson 4 — Can a cleaning rule stop the explosion? (diamonds)
Rule: if `z` differs from `depth/100 × (x + y)/2` by more than 0.1 mm, treat `z` as missing.

**Predict:** with this rule, will degree-2 plain least squares be stable in all 5 folds?

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from price_tools import FEATURES, load_diamonds, price_model, split_rows

d = load_diamonds()
train, _, _ = split_rows(len(d))
X, y = d[FEATURES].iloc[train].copy(), d.price.to_numpy(float)[train]

wrong = (X.z - X.depth / 100 * (X.x + X.y) / 2).abs() > 0.1
print("training rows changed by the rule:", int(wrong.sum()))
X.loc[wrong, "z"] = np.nan                      # the pipeline's imputer then fills it
with np.errstate(over="ignore"):
    folds = -cross_val_score(price_model(LinearRegression(), degree=2), X, y,
                             cv=KFold(5, shuffle=True, random_state=42), scoring="neg_root_mean_squared_error")
print("CV RMSE of the 5 folds:", ", ".join(f"{s:.4g}" for s in folds))
```

<details><summary>Check after you try</summary>

The rule changes 4 training rows. The billion-dollar fold is gone, but the model is **still unstable**: the folds are 664.3, 643.5, **1262**, **2008** and 690.5.

So one cleaning rule is not enough. Unpenalized powers can break on other unusual rows. A penalty handles this more generally (lesson section 7). The rule is also uncertain: in some rows it may be x, y or depth that is wrong, not z.
</details>

---

## Lesson 5 — An empty carat on a large diamond (new data)
**Predict:** for a 2.22-carat diamond, what happens to V4's price if the carat is empty? And if `x`, `y`, `z` are empty too?

```python
import numpy as np
from sklearn.linear_model import ElasticNet

from price_tools import FEATURES, load_diamonds, price_model, split_rows

d = load_diamonds()
train, val, _ = split_rows(len(d))
model = price_model(ElasticNet(alpha=0.001, l1_ratio=0.8, max_iter=20000), degree=2)
model.fit(d[FEATURES].iloc[train], d.price.iloc[train])
one = d[FEATURES].iloc[val[:1]]
print("carat:", one.carat.iloc[0], "| true price:", d.price.iloc[val[0]])
for label, gaps in [("complete row", []), ("carat empty", ["carat"]), ("carat, x, y, z empty", ["carat", "x", "y", "z"])]:
    row = one.copy()
    row[gaps] = np.nan
    print(f"{label:<22} predicted {model.predict(row)[0]:,.0f}")
```

<details><summary>Check after you try</summary>

| Input | Predicted price (true: 15,047) |
|---|---|
| complete row | 14,219 |
| carat empty | **6,215** |
| carat, x, y, z empty | **1,750** |

The pipeline fills every gap with the training median: a typical, **small** diamond. For a large stone this is badly wrong, and **no error is raised**. For this model, an API should **refuse** a row without carat, or at least return a clear warning.
</details>

---

## Lesson 6 — Slices by color (diamonds)
**Predict:** which color grade has the largest median percent error?

```python
from sklearn.linear_model import ElasticNet

from price_tools import FEATURES, load_diamonds, price_model, split_rows

d = load_diamonds()
train, val, _ = split_rows(len(d))
model = price_model(ElasticNet(alpha=0.001, l1_ratio=0.8, max_iter=20000), degree=2)
model.fit(d[FEATURES].iloc[train], d.price.iloc[train])
table = d.iloc[val].assign(predicted=model.predict(d[FEATURES].iloc[val]))
table["pct_error"] = (table.price - table.predicted).abs() / table.price * 100
print(table.groupby("color").agg(rows=("price", "size"), median_pct=("pct_error", "median")).round(1))
```

<details><summary>Check after you try</summary>

**J** (the weakest color grade in this scale) has the largest median error, 9.8%. It also has the fewest rows, only 58, so the number is uncertain. **F** is next with 8.2%.
</details>

---

## Lesson 7 — The saved-function trap
Here the cleaning function is written **in the script itself**, not in an importable file.

**Predict:** the model saves without error. What happens when **another program** loads it?

```python
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

def my_cleaning(table):                      # lives only in this script
    return table

model = make_pipeline(FunctionTransformer(my_cleaning), LinearRegression()).fit([[1.0], [2.0]], [1.0, 2.0])
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "trap.joblib"
    joblib.dump(model, path)
    print("saved in this program")
    other = subprocess.run([sys.executable, "-c", f"import joblib; joblib.load({str(path)!r})"],
                           capture_output=True, text=True)
    print("the other program says:", other.stderr.strip().splitlines()[-1])
```

<details><summary>Check after you try</summary>

Saving works. **Loading in another program fails**: `AttributeError: Can't get attribute 'my_cleaning' on <module '__main__'...>`.

joblib stored only the **name** of the function. The other program has no function with that name. The fix: put the function in a module file that both programs import, as `price_tools.py` does.
</details>

---

## Final task — the checkpoint report
1. Copy the results table V1 → V4 into [results_log.md](results_log.md), using **your own runs**.
2. Write 5 sentences for a manager:
   - What does the model predict, and on which data was it tested?
   - How good is it, compared with the baseline? (test numbers)
   - On which group is it weakest?
   - What can go wrong with new input?
   - What would you check before real use?
