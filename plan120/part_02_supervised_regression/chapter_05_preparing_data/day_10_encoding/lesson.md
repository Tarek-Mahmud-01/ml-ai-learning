# Day 10 — Encoding: how can a model read a word?

[← Day page](README.md)

On Day 9 you repaired **empty** cells. Today you work with cells that hold **words**, such as an area name or a quality level.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

---

## 1. The idea

A linear model calculates `ŷ = w × x + b`. If x is the word `"North_Ames"`, what is `w × x`? There is no answer. The model needs **numbers**.

**Definition:** **Encoding** turns a **categorical** column into one or more **number** columns.

A **category** is one possible value, such as `Lake`. **Cardinality** is the number of **different** categories: `red, blue, red` has cardinality 2. **Nominal** categories have no order and **ordinal** ones have an order (Day 2).

| Encoder | What it makes | Uses the target y? |
|---|---|---|
| **Label** | one column of integer codes, in any order | no |
| **Ordinal** | one column of integer codes, in the **real** order | no |
| **One-hot** | one 0/1 column for each category | no |
| **Binary** | a few 0/1 columns: the code written in base 2 | no |
| **Frequency** | one column: how common the category is | no |
| **Target** (mean) | one column: the average target of the category | **yes** |
| **Embedding** | a few numbers that a neural network learns | **yes**, in training |

**The steps are the same for every encoder.** Your code does them, and you choose the rules.

| Step | What and when |
|---|---|
| **Fit** | before training, learn a small table (such as `Lake → 1`) from **training rows only** |
| **Transform** | look up every row in that **same** table: training, validation, test and live data |
| **Unknown** | decide **in advance** what happens to a category that is not in the table |

**Quick check:** A column holds `red, blue, red, green, blue`. What is its cardinality?

**Interview answer:**
> "Most models need numeric input. I learn the encoding from the training data only, and I decide in advance what to do with an unseen category."

---

## 2. Label encoding

**Story:** a shirt number is only a **name**. Player 10 is not "twice player 5".

**Definition:** **Label encoding** gives each category an integer in an arbitrary order, often alphabetical.

### By hand: why this can hurt a linear model
Three areas with a house price in thousands (**tiny practice numbers**). The codes are Hill = 0, Lake = 1, Park = 2, and the prices are 30, 90, 60. The model draws **one straight line** through the codes (formulas from Day 4):

```text
mean code = 1        mean price = 60
w = Σ(x − 1)(y − 60) / Σ(x − 1)² = [(−1)(−30) + 0 × 30 + 1 × 0] / (1 + 0 + 1) = 30 / 2 = 15
b = 60 − 15 × 1 = 45
```

| Area | Prediction `15 × code + 45` | True price | Error (true − prediction) |
|---|---|---|---|
| Hill | 45 | 30 | −15 |
| Lake | 60 | 90 | **+30** |
| Park | 75 | 60 | −15 |

The codes told a **false story**: "Lake is between Hill and Park, and each step adds the same amount."

```python
import numpy as np
from sklearn.preprocessing import LabelEncoder

areas = ["Lake", "Hill", "Park", "Lake"]
table = {name: code for code, name in enumerate(sorted(set(areas)))}   # from scratch
print("scratch:", [table[name] for name in areas])
print("sklearn:", LabelEncoder().fit_transform(areas).tolist())

w, b = np.polyfit([0, 1, 2], [30, 90, 60], 1)
print("w =", round(w, 2), " b =", round(b, 2))
```
```output
scratch: [1, 0, 2, 1]
sklearn: [1, 0, 2, 1]
w = 15.0  b = 45.0
```

sklearn's `LabelEncoder` is made for the **target y**: it takes one list, not a table. For feature columns use `OrdinalEncoder`.

| Label codes are... | When | Why |
|---|---|---|
| fine | for class labels (classification) | the codes are only names there |
| often usable | in **tree** models (Part 3) | a tree can cut the codes several times |
| a bad choice | for **nominal** features in linear models, KNN or SVM | they read the codes as order and distance |

**Quick check:** With these codes, which two areas look "farthest apart" to the model?

**Interview answer:**
> "Label encoding gives arbitrary integers. A linear or distance-based model reads them as order and distance, which is false for nominal data. I use it mainly for class labels, and sometimes for trees."

---

## 3. Ordinal encoding

**Definition:** **Ordinal encoding** gives integer codes that follow the **real order**. **You** give the order. The library cannot know it. For kitchen quality: Poor = 0, Fair = 1, Typical = 2, Good = 3, Excellent = 4.

### The trap: alphabetical order is the default

```python
from sklearn.preprocessing import OrdinalEncoder

order = ["Poor", "Fair", "Typical", "Good", "Excellent"]
rows = [[name] for name in order]

print("default:   ", OrdinalEncoder().fit_transform(rows).ravel().astype(int).tolist())
right = OrdinalEncoder(categories=[order], handle_unknown="use_encoded_value", unknown_value=-1)
print("your order:", right.fit_transform(rows).ravel().astype(int).tolist())
table = {name: code for code, name in enumerate(order)}              # from scratch
print("scratch:   ", [table.get(name, -1) for name in order + ["Luxury"]])
print("unknown:   ", right.transform([["Luxury"]]).ravel().astype(int).tolist())
```
```output
default:    [3, 1, 4, 2, 0]
your order: [0, 1, 2, 3, 4]
scratch:    [0, 1, 2, 3, 4, -1]
unknown:    [-1]
```

With the default, `Excellent` gets 0 and `Poor` gets 3. Nothing crashes and no warning appears. **Always pass `categories=`** for ordinal data. Here an unknown value gets −1, which is **below** `Poor`. Check that this makes sense for your column.

### The limit: the steps may not be equal
A linear model with these codes adds the **same** amount at every step. We check the training rows of a real house table (section 9).

```python
import numpy as np
import pandas as pd

houses = pd.read_csv("datasets/ames_houses.csv")
train = houses.iloc[np.random.default_rng(42).permutation(len(houses))[:2051]]
order = ["Poor", "Fair", "Typical", "Good", "Excellent"]
table = train.groupby("Kitchen_Qual").Sale_Price.agg(["count", "mean"]).loc[order]
table["step"] = table["mean"].diff()
print(table.round(0).to_string())
```
```output
              count      mean      step
Kitchen_Qual
Poor              1  107500.0       NaN
Fair             53  111163.0    3663.0
Typical        1036  139206.0   28043.0
Good            805  211199.0   71993.0
Excellent       156  340822.0  129623.0
```

![Average sale price for each kitchen quality level](plots/kitchen_steps.png)

From Fair to Typical the average rises by about 28 thousand dollars, and from Good to Excellent by about 130 thousand. The steps are **not equal**. (`Poor` has only **1** house, so its average means very little.)

**Use it** when the order is real and you want one column. **Compare it with one-hot** when the gaps may be very unequal.

**Quick check:** Sizes are `Large, Medium, Small`. What order will the default `OrdinalEncoder` use?

**Interview answer:**
> "I use ordinal encoding for categories with a real order, and I pass the order myself, because the default is alphabetical. A linear model then assumes equal steps, so I compare it with one-hot on validation data."

---

## 4. One-hot encoding

**Definition:** **One-hot encoding** makes one column per category. A row has **1** in its own column and **0** in the others.

```text
k categories → k columns      (or k − 1 columns)
```

| Area | is_Hill | is_Lake | is_Park |
|---|---|---|---|
| Hill | 1 | 0 | 0 |
| Lake | 0 | 1 | 0 |
| Park | 0 | 0 | 1 |

Now each area gets **its own weight**. With b = 0 and weights 30, 90, 60, all three predictions are **exact**.

### k or k − 1?
In every row the three columns add to **1**. A linear model with an intercept already has a column of 1s (Day 7). So one column **repeats information**. This is the **dummy variable trap**.

```python
import numpy as np

one_hot = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
ones = np.ones((4, 1))
for name, columns in [("k", one_hot), ("k-1", one_hot[:, 1:])]:
    X = np.hstack([ones, columns])
    print(f"{name:<4} columns with intercept: {X.shape[1]}  independent (rank): {np.linalg.matrix_rank(X)}")
```
```output
k    columns with intercept: 4  independent (rank): 3
k-1  columns with intercept: 3  independent (rank): 3
```

With `k` columns, there are 4 columns but only 3 independent ones, so `XᵀX` has no inverse (Day 7).

- **k − 1** for a plain linear model when you want to **read** the weights. Each weight is then the difference from the dropped category.
- **k** is usual for Ridge, Lasso (Day 14), KNN, trees and neural networks.
- sklearn's `LinearRegression` still predicts with `k` columns. But the single weights are **not unique**: many different sets of weights give the same predictions.

### Unknown and rare categories

```python
from sklearn.preprocessing import OneHotEncoder

train = [["Hill"], ["Hill"], ["Hill"], ["Lake"], ["Lake"], ["Park"], ["Dock"]]
new = [["Lake"], ["Park"], ["Moon"]]

columns = sorted({row[0] for row in train})                        # from scratch
enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train)
print("columns:", columns)
print("scratch:", [[int(row[0] == c) for c in columns] for row in new])
print("sklearn:", enc.transform(new).astype(int).tolist())

grouped = OneHotEncoder(min_frequency=2, handle_unknown="infrequent_if_exist").fit(train)
print([str(n) for n in grouped.get_feature_names_out(["area"])])
```
```output
columns: ['Dock', 'Hill', 'Lake', 'Park']
scratch: [[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
sklearn: [[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
['area_Hill', 'area_Lake', 'area_infrequent_sklearn']
```

- `Moon` was not in training, so it becomes **all zeros**.
- With `drop="first"`, all zeros **also** means "the dropped category". The two then look the same, and sklearn warns you.
- `min_frequency=2` puts categories with fewer than 2 rows into one **infrequent** column.
- By default sklearn returns a **sparse matrix**. It stores only the non-zero cells, which saves much memory.

**Use it** for nominal data with few categories. With thousands of categories there are very many weights, and many of them rest on one or two rows.

**Quick check:** A column has 12 months. How many columns does one-hot make with `drop="first"`?

**Interview answer:**
> "One-hot makes one binary column per category, so it adds no false order. In an unregularised linear model with an intercept I drop one column. For many categories I group the rare ones or use another encoder."

---

## 5. Binary and frequency encoding

### Binary encoding
**Definition:** give each category a code from 1, then write the code in **base 2**. Each digit is one column. Base 2 uses only 0 and 1, and the places are worth `4, 2, 1` (then 8, 16, ...).

| Category | Code | 4s | 2s | 1s |
|---|---|---|---|---|
| A | 1 | 0 | 0 | 1 |
| B | 2 | 0 | 1 | 0 |
| C | 3 | 0 | 1 | 1 |
| D | 4 | 1 | 0 | 0 |
| E | 5 | 1 | 0 | 1 |

5 categories need only **3** columns, and `000` is free for an **unknown** category.

```python
import pandas as pd
from category_encoders import BinaryEncoder

train = pd.DataFrame({"area": ["A", "B", "C", "D", "E"]})
new = pd.DataFrame({"area": ["E", "B", "Z"]})                      # Z was never seen
codes = {name: i + 1 for i, name in enumerate(train.area.unique())}
width = len(codes).bit_length()                                    # digits for the largest code

print("scratch:", [[int(d) for d in format(codes.get(n, 0), f"0{width}b")] for n in new.area])
print("library:", BinaryEncoder(cols=["area"]).fit(train).transform(new).to_numpy().tolist())
for k in [28, 1000, 10000]:
    print(f"{k:>6} categories: one-hot {k:>6} columns, binary {k.bit_length():>3}")
```
```output
scratch: [[1, 0, 1], [0, 1, 0], [0, 0, 0]]
library: [[1, 0, 1], [0, 1, 0], [0, 0, 0]]
    28 categories: one-hot     28 columns, binary   5
  1000 categories: one-hot   1000 columns, binary  10
 10000 categories: one-hot  10000 columns, binary  14
```

It is compact. But the digits have **no meaning**: `A` (001) and `C` (011) share a 1, and that does not make them similar.

### Frequency encoding
**Definition:** replace a category with its **share of the training rows**.

```text
frequency(c) = count(c) / n        c = one category, n = number of training rows
```

Six houses (**practice numbers**, price in thousands). Sections 6 and 7 use them too.

| Row | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Area | A | A | A | B | B | C |
| Price | 10 | 20 | 30 | 40 | 60 | 100 |

```text
A: 3/6 = 0.5     B: 2/6 = 0.333     C: 1/6 = 0.167     unknown: 0
```

It gives one column at any cardinality. It helps only if **how common** a category is has a link with the target. Two categories with the **same count** become identical.

**Quick check:** Write the code 6 with the places 4, 2, 1. Then: areas B and D each have 20 of 100 rows. What are their frequency codes?

**Interview answer:**
> "Binary encoding writes each category code in base 2, so it needs about log2 of k columns. Frequency encoding uses the category's share of the training data. Both are compact, but they may carry little signal."

---

## 6. Target encoding (mean encoding)

**Story:** you know only the area of a house. A sensible price guess is the **average price in that area**.

**Definition:** **Target encoding** replaces a category with a number made from the **average target** of its training rows.

For the six houses: A = 60 / 3 = **20**, B = 100 / 2 = **50**, C = 100 / 1 = **100**. All rows: 260 / 6 = **43.33**.

**The problem:** "C is worth 100" rests on **one** house.

**Smoothing** pulls a category average **toward the overall average**, more strongly when the category has few rows.

```text
encoded(c) = (Σy_c + m × ȳ) / (n_c + m)
```

| Symbol | Meaning |
|---|---|
| `Σy_c` | the sum of the target in category c |
| `n_c` | the number of training rows in category c |
| `ȳ` | the average target of **all** training rows |
| `m` | the smoothing strength: like `m` **imaginary rows** with the average target |

With m = 2 and ȳ = 43.333:

```text
A: (60  + 2 × 43.333) / (3 + 2) = 146.667 / 5 = 29.333
B: (100 + 2 × 43.333) / (2 + 2) = 186.667 / 4 = 46.667
C: (100 + 2 × 43.333) / (1 + 2) = 186.667 / 3 = 62.222
unknown area: ȳ = 43.333
```

C moved a long way, from 100 to 62.2. A category with 1,000 rows would hardly move.

```python
import pandas as pd
from category_encoders import MEstimateEncoder, TargetEncoder as CETargetEncoder
from sklearn.preprocessing import TargetEncoder

X = pd.DataFrame({"area": ["A", "A", "A", "B", "B", "C"]})
y = pd.Series([10.0, 20, 30, 40, 60, 100])
stats = y.groupby(X.area).agg(["sum", "count"])                       # from scratch
mine = X.area.map((stats["sum"] + 2 * y.mean()) / (stats["count"] + 2))

sk = TargetEncoder(smooth=2, target_type="continuous").fit(X, y).transform(X)[:, 0]
me = MEstimateEncoder(cols=["area"], m=2).fit(X, y).transform(X).area
ce = CETargetEncoder(cols=["area"]).fit(X, y).transform(X).area
print("scratch                 ", mine.round(3).tolist())
print("sklearn TargetEncoder   ", sk.round(3).tolist())
print("category_encoders M-est.", me.round(3).tolist())
print("category_encoders Target", ce.round(3).tolist())
```
```output
scratch                  [29.333, 29.333, 29.333, 46.667, 46.667, 62.222]
sklearn TargetEncoder    [29.333, 29.333, 29.333, 46.667, 46.667, 62.222]
category_encoders M-est. [29.333, 29.333, 29.333, 46.667, 46.667, 62.222]
category_encoders Target [39.729, 39.729, 39.729, 44.279, 44.279, 50.706]
```

`category_encoders.TargetEncoder` uses a **different** formula (an S-shaped weight set by `min_samples_leaf` and `smoothing`). Same name, different numbers.

**Quick check:** A category has 2 rows with prices 10 and 30. ȳ = 50 and m = 2. What is its code?

**Interview answer:**
> "Target encoding replaces a category with its mean target, so one column works for any cardinality. I smooth it toward the global mean, so that rare categories do not get extreme values."

---

## 7. Why target encoding leaks, and the out-of-fold fix

**Story:** a "hint" in an exam is calculated from your own correct answer. Your score looks excellent and means nothing.

**Look at row 6.** Its area has no other house. Without smoothing its code is **100**, and its price is **100**. The feature **is the answer**. This is **target leakage**. Smoothing makes it smaller but does not remove it: 62.2 still contains the 100.

**Definition:** in **out-of-fold** (OOF) encoding, each training row is encoded with a table learned **without that row**. A **fold** is one of K parts of the training rows.

| Step | What to do |
|---|---|
| 1 | cut the training rows into K folds at random, with a seed |
| 2 | take one fold out and learn the table from the **other** folds |
| 3 | encode the held-out fold. A category that the other folds lack gets their average |
| 4 | repeat for every fold |
| 5 | for validation, test and live data use one table from **all** training rows (their targets are not in it) |

### By hand: 2 folds, m = 2
Fold 1 holds rows **1, 3, 5**. Fold 2 holds rows **2, 4, 6**.

```text
Encode fold 1 with fold 2: (A,20), (B,40), (C,100);  ȳ = 160/3 = 53.333
  rows 1 and 3 (A): (20 + 2 × 53.333) / (1 + 2) = 42.222
  row 5        (B): (40 + 2 × 53.333) / (1 + 2) = 48.889

Encode fold 2 with fold 1: (A,10), (A,30), (B,60);   ȳ = 100/3 = 33.333
  row 2 (A): (40 + 2 × 33.333) / (2 + 2) = 26.667
  row 4 (B): (60 + 2 × 33.333) / (1 + 2) = 42.222
  row 6 (C): no C in fold 1 → (0 + 2 × 33.333) / (0 + 2) = 33.333
```

Row 6 now gets **33.3**. Its own price is not inside.

### From scratch, sklearn, and a leakage check
We use 8,400 real hospital rows (section 9). The target is the logarithm of a payment. We also make a **fake ID**: a random number from 0 to 2,999. It is **made up**, so it cannot know anything. A correct encoder must find **nothing** in it.

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import TargetEncoder

data = pd.read_csv("datasets/hospital_payments.csv", dtype={"drg_code": str, "provider_id": str})
train = data.iloc[np.random.default_rng(42).permutation(len(data))[:8400]]
y = np.log(train.total_payment.to_numpy())
hospital = train.provider_id.to_numpy()

mine = np.zeros(len(y))                                  # out-of-fold from scratch, m = 3
for others, held in KFold(5, shuffle=True, random_state=42).split(hospital):
    stats = pd.Series(y[others]).groupby(hospital[others]).agg(["sum", "count"])
    table = (stats["sum"] + 3 * y[others].mean()) / (stats["count"] + 3)
    mine[held] = pd.Series(hospital[held]).map(table).fillna(y[others].mean())

enc = TargetEncoder(smooth=3.0, target_type="continuous", cv=5, random_state=42)
crossed = enc.fit_transform(train[["provider_id"]], y)[:, 0]
leaky = enc.fit(train[["provider_id"]], y).transform(train[["provider_id"]])[:, 0]
print(f"scratch vs fit_transform,      largest gap: {np.abs(mine - crossed).max():.1e}")
print(f"scratch vs fit then transform, largest gap: {np.abs(mine - leaky).max():.3f}")

fake = np.random.default_rng(42).integers(0, 3000, len(y)).reshape(-1, 1)
enc = TargetEncoder(smooth=0.0, target_type="continuous", cv=5, random_state=42)
oof = enc.fit_transform(fake, y)[:, 0]
naive = enc.fit(fake, y).transform(fake)[:, 0]
print(f"fake ID, naive:       r with the target = {np.corrcoef(naive, y)[0, 1]:.3f}")
print(f"fake ID, out-of-fold: r with the target = {np.corrcoef(oof, y)[0, 1]:.3f}")
```
```output
scratch vs fit_transform,      largest gap: 3.6e-15
scratch vs fit then transform, largest gap: 0.712
fake ID, naive:       r with the target = 0.572
fake ID, out-of-fold: r with the target = -0.028
```

![Naive and out-of-fold encoding of a random fake ID](plots/leakage_fake_id.png)

On the left, the straight diagonal line is made of fake IDs with **one** row: their code **is** their own target. On the right, the vertical line is made of rows whose ID was missing from the other folds, so they got the average.

**Pure noise** shows r ≈ 0.57 with the target when it is encoded the naive way. Out-of-fold shows r near 0, which is the truth. A model would trust the naive column, although it is useless.

**Two library traps:**
- In sklearn, **`fit_transform` is not the same as `fit` then `transform`**. Only `fit_transform` works out-of-fold (sklearn calls it **cross fitting**).
- In `category_encoders` 2.11.2, `TargetEncoder.fit_transform` gives the **same** values as `fit` then `transform`. It does **not** cross fit.

**Quick check:** A category appears in only one training row. Can that row's out-of-fold code contain its own target?

**Interview answer:**
> "Target encoding leaks because a row's own target is inside its category mean, especially for rare categories. I encode the training rows out-of-fold, and new data with one table from all training rows. Smoothing helps, but it does not remove the leak."

---

## 8. Embedding encoding

**Story:** a map describes each city with two numbers. An embedding is a "map" of categories that the model draws **by itself**.

**Definition:** an **embedding** gives each category a short list of `d` numbers (a **vector**, Day 7). The numbers are **learned** during training.

**By hand, it is a table lookup.** The table `E` has one row per category. Here d = 2 and the values are made up.

| Category | number 1 | number 2 |
|---|---|---|
| Hill | 0.2 | −0.7 |
| Lake | 0.5 | 0.1 |
| Park | −0.4 | 0.9 |

`Lake` becomes its row, **[0.5, 0.1]**. That equals the one-hot row `[0, 1, 0]` times the matrix `E`:

```text
number 1: 0 × 0.2    + 1 × 0.5 + 0 × (−0.4) = 0.5
number 2: 0 × (−0.7) + 1 × 0.1 + 0 × 0.9    = 0.1
```

```python
import torch
from torch import nn

values = torch.tensor([[0.2, -0.7], [0.5, 0.1], [-0.4, 0.9]])
table = nn.Embedding.from_pretrained(values, freeze=False)
lake_one_hot = torch.tensor([0.0, 1.0, 0.0])
with torch.no_grad():
    print("lookup:         ", [round(v, 2) for v in table(torch.tensor(1)).tolist()])
    print("one-hot x table:", [round(v, 2) for v in (lake_one_hot @ table.weight).tolist()])
```
```output
lookup:          [0.5, 0.1]
one-hot x table: [0.5, 0.1]
```

At the start the table holds small random numbers. Gradient descent (Day 6) changes them to make the error smaller. Categories that act alike **can** end with similar rows. Embeddings suit very many categories **with much data** inside a neural network (Part 6). Rare categories get poor vectors.

**Quick check:** 10,000 categories and d = 16. How many numbers are in the table?

**Interview answer:**
> "An embedding is a lookup table with one learned vector per category, trained with a neural network. It suits very high cardinality with enough data."

---

## 9. Measure on real data

### First: Ames houses (low and medium cardinality)
**Data:** 2,930 house sales in Ames, Iowa, 2006 to 2010. **Target:** `Sale_Price` in dollars.
**Split** (seed 42): 2,051 training rows, 439 validation rows, 440 test rows (not used today).
**Model:** `LinearRegression` with `Gr_Liv_Area` (living area, square feet) and `Year_Built`, plus **one** categorical column. **Metric:** validation RMSE. **Baseline:** the training mean.

```python
import numpy as np
import pandas as pd
from category_encoders import BinaryEncoder
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

houses = pd.read_csv("datasets/ames_houses.csv")
rows = np.random.default_rng(42).permutation(len(houses))
train, val = houses.iloc[rows[:2051]], houses.iloc[rows[2051:2490]]
y_train, y_val = train.Sale_Price.to_numpy(), val.Sale_Price.to_numpy()
numbers = ["Gr_Liv_Area", "Year_Built"]


def score(name, extra=None):
    A, B = train[numbers].to_numpy(float), val[numbers].to_numpy(float)
    if extra is not None:
        A, B = np.column_stack([A, extra[0]]), np.column_stack([B, extra[1]])
    pred = LinearRegression().fit(A, y_train).predict(B)
    print(f"{name:<26}{A.shape[1]:>3} columns  RMSE {np.sqrt(np.mean((y_val - pred) ** 2)):>7,.0f}")


def use(encoder, column, target=None):
    a = encoder.fit_transform(train[[column]], target)
    return np.asarray(a), np.asarray(encoder.transform(val[[column]]))


print(f"baseline RMSE {np.sqrt(np.mean((y_val - y_train.mean()) ** 2)):,.0f}")
score("numbers only")

col = "Neighborhood"
print(f"--- add {col} ({train[col].nunique()} categories in training)")
score("label (alphabetical)", use(OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), col))
share = train[col].value_counts() / len(train)
score("frequency", (train[col].map(share), val[col].map(share).fillna(0)))
score("binary", use(BinaryEncoder(cols=[col]), col))
score("one-hot", use(OneHotEncoder(handle_unknown="ignore", sparse_output=False), col))
score("target, cross fit, m=10", use(TargetEncoder(smooth=10.0, target_type="continuous", random_state=42), col, y_train))

col = "Kitchen_Qual"
order = ["Poor", "Fair", "Typical", "Good", "Excellent"]
print(f"--- add {col} (ordinal)")
score("alphabetical codes", use(OrdinalEncoder(), col))
score("ordinal, real order", use(OrdinalEncoder(categories=[order]), col))
score("one-hot", use(OneHotEncoder(handle_unknown="ignore", sparse_output=False), col))
```
```output
baseline RMSE 69,340
numbers only                2 columns  RMSE  39,099
--- add Neighborhood (27 categories in training)
label (alphabetical)        3 columns  RMSE  38,840
frequency                   3 columns  RMSE  39,312
binary                      7 columns  RMSE  37,794
one-hot                    29 columns  RMSE  34,903
target, cross fit, m=10     3 columns  RMSE  35,801
--- add Kitchen_Qual (ordinal)
alphabetical codes          3 columns  RMSE  35,644
ordinal, real order         3 columns  RMSE  34,533
one-hot                     7 columns  RMSE  32,846
```

| Finding | Reason |
|---|---|
| **One-hot** is best for `Neighborhood` | each area gets its own price level, and about 2,000 rows can support 27 of them |
| **Target** encoding is close, with **1** new column instead of 27 | one number says "how expensive is this area" |
| **Label** helps very little, **frequency** is slightly worse than numbers only | neither number says how expensive the area is |
| **Binary** helps a little with 5 new columns | a linear model gets little from digits without meaning |
| Kitchen: real order beats alphabetical, **one-hot beats both** | the price steps are not equal (section 3) |

(For this model the validation error is much lower than the training error. One reason: the training rows hold 5 houses over 4,000 square feet, and the validation rows hold none. [Dataset practice](dataset_practice.md), lesson 5, checks it.)

### Second: hospital payments (high cardinality)
**Data:** a random sample of **12,000** rows of US Medicare hospital payments for fiscal year 2011, public data from the Centers for Medicare & Medicaid Services (CMS). One row is **one treatment group at one hospital**.

| Column | Meaning |
|---|---|
| `drg_code` | treatment group (**DRG**, Diagnosis Related Group), 100 values. Names: `datasets/drg_names.csv` |
| `provider_id` | the hospital. **High cardinality**: 2,628 hospitals in training, about 3 rows each, 619 with only 1 row |
| `state` | the US state of the hospital |
| `discharges` | number of patient stays behind the row |
| `total_payment` | **target**: average total payment in US dollars |

The source also has two other money columns about the **same stays**. We would not know them in advance, so they would be **leakage**. We left them out.

We predict `log(total_payment)`. On a log scale, "10 % more" is the same step for a cheap and a costly treatment (Day 11). An RMSE of 0.10 means a typical miss of **roughly 10 %**. **Split** (seed 42): 8,400 training, 1,800 validation, 1,800 test (not used). **Model:** `Ridge`, a linear regression with a small penalty on big weights (Day 14). It stays stable with thousands of columns. `drg_code` is **always** one-hot. We change only the **hospital** encoding.

**Quick check:** Why would "average Medicare payment for this row" be leakage?

---

## 10. Improve: the ladder on a high-cardinality column

**V1** label → **V2** one-hot → **V3** smoothed out-of-fold target. We also build a **V4**:

```text
leftover = log payment − average log payment of this treatment
V4 code of a hospital = smoothed, out-of-fold average of its leftovers
```

A positive code means "this hospital is paid **more** than usual for its treatments". The treatment averages must also be learned **inside the folds**. The average leftover is about 0, so smoothing pulls toward 0.

```python
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

data = pd.read_csv("datasets/hospital_payments.csv", dtype={"drg_code": str, "provider_id": str})
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:8400]], data.iloc[rows[8400:10200]]
y_train, y_val = np.log(train.total_payment.to_numpy()), np.log(val.total_payment.to_numpy())
hospital, treatment = train.provider_id.to_numpy(), train.drg_code.to_numpy()
drg = OneHotEncoder(handle_unknown="ignore").fit(train[["drg_code"]])


def score(name, extra=None, alpha=1.0):
    A, B = drg.transform(train[["drg_code"]]), drg.transform(val[["drg_code"]])
    if extra is not None:
        A = sparse.hstack([A, sparse.csr_matrix(extra[0])]).tocsr()
        B = sparse.hstack([B, sparse.csr_matrix(extra[1])]).tocsr()
    model = Ridge(alpha=alpha).fit(A, y_train)
    tr = np.sqrt(np.mean((y_train - model.predict(A)) ** 2))
    va = np.sqrt(np.mean((y_val - model.predict(B)) ** 2))
    print(f"{name:<27}{A.shape[1]:>5} columns  train {tr:.4f}  validation {va:.4f}")


def use(encoder, target=None):
    a = encoder.fit_transform(train[["provider_id"]], target)
    return a, encoder.transform(val[["provider_id"]])


def leftover_table(fit_rows, m):
    usual = pd.Series(y_train[fit_rows]).groupby(treatment[fit_rows]).mean()
    left = y_train[fit_rows] - pd.Series(treatment[fit_rows]).map(usual).to_numpy()
    stats = pd.Series(left).groupby(hospital[fit_rows]).agg(["sum", "count"])
    return stats["sum"] / (stats["count"] + m)


def leftover(m):
    encoded = np.zeros(len(train))
    for others, held in KFold(5, shuffle=True, random_state=42).split(hospital):
        encoded[held] = pd.Series(hospital[held]).map(leftover_table(others, m)).fillna(0)
    new = val.provider_id.map(leftover_table(np.arange(len(train)), m)).fillna(0)
    return encoded[:, None], new.to_numpy()[:, None]


print(f"V0 baseline (training mean): validation {np.sqrt(np.mean((y_val - y_train.mean()) ** 2)):.4f}")
score("no hospital column")
score("V1 label", use(OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))
one_hot = use(OneHotEncoder(handle_unknown="ignore"))
score("V2 one-hot", one_hot)
score("V3 smoothed OOF target", use(TargetEncoder(smooth=3.0, target_type="continuous", random_state=42), y_train))
for m in [0, 0.3, 1, 3, 10]:
    score(f"V4 leftover, m={m}", leftover(m))
for alpha in [0.03, 0.1, 0.3]:
    score(f"V2 one-hot, alpha={alpha}", one_hot, alpha)

# why V3 struggles: a hospital's raw average also shows WHICH treatments it had
t = train.assign(y=y_train)
t["treatment_average"] = t.groupby("drg_code").y.transform("mean")
means = t.groupby("provider_id")[["y", "treatment_average"]].mean()
means = means[train.provider_id.value_counts().reindex(means.index) >= 3]
print("r(hospital average, average of its treatments):", round(means.y.corr(means.treatment_average), 3))
```
```output
V0 baseline (training mean): validation 0.5618
no hospital column           100 columns  train 0.2075  validation 0.2129
V1 label                     101 columns  train 0.2048  validation 0.2088
V2 one-hot                  2728 columns  train 0.0803  validation 0.1078
V3 smoothed OOF target       101 columns  train 0.1829  validation 0.1798
V4 leftover, m=0             101 columns  train 0.1124  validation 0.0974
V4 leftover, m=0.3           101 columns  train 0.1126  validation 0.0971
V4 leftover, m=1             101 columns  train 0.1152  validation 0.1002
V4 leftover, m=3             101 columns  train 0.1217  validation 0.1087
V4 leftover, m=10            101 columns  train 0.1306  validation 0.1197
V2 one-hot, alpha=0.03      2728 columns  train 0.0611  validation 0.0954
V2 one-hot, alpha=0.1       2728 columns  train 0.0616  validation 0.0952
V2 one-hot, alpha=0.3       2728 columns  train 0.0646  validation 0.0965
r(hospital average, average of its treatments): 0.813
```

### The honest ladder

| Step | Hospital encoding (Ridge alpha = 1 unless shown) | Columns | Validation RMSE (log) |
|---|---|---|---|
| V0 | baseline: training mean | 0 | 0.5618 |
| — | no hospital (treatment only) | 100 | 0.2129 |
| V1 | label | 101 | 0.2088 |
| V2 | one-hot | 2,728 | 0.1078 |
| V3 | smoothed OOF target, m = 3 | 101 | 0.1798 |
| V4 | smoothed OOF **leftover**, m = 0.3 | 101 | **0.0971** |
| V2 tuned | one-hot, alpha = 0.1 | 2,728 | **0.0952** |

The usual story says "target encoding is the top step". **Here V3 is clearly worse than one-hot.** (I chose m = 3 after trying 0, 1, 3, 5, 10, 30 and 100 on validation.)

**Why?** A hospital's average payment depends on **which hospital** it is and on **which treatments** are in its rows. A cheap hospital with two costly operations gets a high average. For hospitals with 3 or more rows, r between the hospital average and its treatment mix is **0.81**. So V3 mostly repeats what `drg_code` already says. One-hot does not have this problem, because it fits treatment weights and hospital weights **together**. V4 removes the treatment part first.

**Be fair when you compare.** One-hot also has a setting, the penalty `alpha`. After tuning it, one-hot is **slightly** better (0.0952 against 0.0971). V4 gets almost the same score with about **27 times fewer columns**. The gap of 0.002 comes from one validation split, so do not call a winner too strongly.

**How much did the leak matter?** With V3 at m = 0, the naive version scores 0.1599 on training and 0.2031 on validation. The out-of-fold version scores 0.1853 and **0.1839**. The naive one looks better in training and is worse on new rows (dataset practice, lesson 7).

**Two more experiments** (dataset practice, lessons 8 and 9):
- **Frequency** (0.2129) and **binary** (0.2127) score about the same as having **no** hospital column. Their numbers say nothing about the hospital's price.
- A small **embedding network** scored 0.105 with d = 1, 0.108 with d = 2 and 0.118 with d = 4. The largest vector overfits (Day 13). Here it does not beat V4. It was only lightly tuned.

**Quick check:** Why did V3 lose to one-hot?

**Interview answer:**
> "I compare encoders on validation with the same model. Plain target encoding can be confounded, because a category's mean also reflects the mix of its rows. Encoding the residual out-of-fold, or sparse one-hot with regularisation, can work much better."

---

## 11. Error analysis: which rows are still wrong?

We take V4 (m = 0.3) and group validation rows by **how many training rows their hospital had**. Then we test **V5**: V4 plus `state`.

```python
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

data = pd.read_csv("datasets/hospital_payments.csv", dtype={"drg_code": str, "provider_id": str})
names = pd.read_csv("datasets/drg_names.csv", dtype=str).set_index("drg_code").drg_name
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:8400]], data.iloc[rows[8400:10200]]
y_train, y_val = np.log(train.total_payment.to_numpy()), np.log(val.total_payment.to_numpy())
hospital, treatment = train.provider_id.to_numpy(), train.drg_code.to_numpy()


def leftover_table(fit_rows, m=0.3):
    usual = pd.Series(y_train[fit_rows]).groupby(treatment[fit_rows]).mean()
    left = y_train[fit_rows] - pd.Series(treatment[fit_rows]).map(usual).to_numpy()
    stats = pd.Series(left).groupby(hospital[fit_rows]).agg(["sum", "count"])
    return stats["sum"] / (stats["count"] + m)


encoded = np.zeros(len(train))
for others, held in KFold(5, shuffle=True, random_state=42).split(hospital):
    encoded[held] = pd.Series(hospital[held]).map(leftover_table(others)).fillna(0)
new = val.provider_id.map(leftover_table(np.arange(len(train)))).fillna(0).to_numpy()
seen = val.provider_id.map(train.provider_id.value_counts()).fillna(0).to_numpy()
groups = {"new hospital": seen == 0, "1 row": seen == 1, "2-3 rows": (seen >= 2) & (seen <= 3), "4+ rows": seen >= 4}


def run(title, columns):
    enc = OneHotEncoder(handle_unknown="ignore").fit(train[columns])
    A = sparse.hstack([enc.transform(train[columns]), sparse.csr_matrix(encoded[:, None])]).tocsr()
    B = sparse.hstack([enc.transform(val[columns]), sparse.csr_matrix(new[:, None])]).tocsr()
    pred = Ridge(alpha=1.0).fit(A, y_train).predict(B)
    error = y_val - pred
    print(f"{title}: all rows RMSE {np.sqrt(np.mean(error ** 2)):.4f}")
    for name, group in groups.items():
        print(f"   {name:<13}{group.sum():>4} rows  RMSE {np.sqrt(np.mean(error[group] ** 2)):.4f}")
    return pred, error


pred, error = run("V4", ["drg_code"])
worst = np.argsort(-np.abs(error))[:20]
print("worst 20: predicted too low:", int((error[worst] > 0).sum()),
      "| hospital with 0 or 1 training row:", int((seen[worst] <= 1).sum()))
for i in worst[:4]:
    r = val.iloc[i]
    print(f"  {names[r.drg_code][:30]:<31}{r.state}  true {r.total_payment:>7,.0f}  predicted {np.exp(pred[i]):>7,.0f}")
run("V5 = V4 + state", ["drg_code", "state"])
```
```output
V4: all rows RMSE 0.0971
   new hospital  130 rows  RMSE 0.2020
   1 row         247 rows  RMSE 0.1059
   2-3 rows      592 rows  RMSE 0.0795
   4+ rows       831 rows  RMSE 0.0788
worst 20: predicted too low: 19 | hospital with 0 or 1 training row: 13
  PULMONARY EDEMA & RESPIRATORY  MD  true  23,728  predicted  11,433
  KIDNEY & URINARY TRACT INFECTI MD  true  16,740  predicted   9,171
  SEPTICEMIA OR SEVERE SEPSIS W/ CA  true  23,070  predicted  12,783
  ACUTE MYOCARDIAL INFARCTION, D TX  true  14,204  predicted   7,912
V5 = V4 + state: all rows RMSE 0.0968
   new hospital  130 rows  RMSE 0.1885
   1 row         247 rows  RMSE 0.1061
   2-3 rows      592 rows  RMSE 0.0805
   4+ rows       831 rows  RMSE 0.0823
```

| Clue | Meaning |
|---|---|
| A new hospital has an error about **2.6 times** that of a hospital with 4+ rows | its leftover code is 0, so the model knows nothing special about it |
| 19 of the 20 worst rows are predicted **too low** | some rows are paid far more than usual, and the model cannot see why |
| 13 of the 20 worst rows are hospitals with 0 or 1 training row | little history gives weak codes |
| **V5** helps new hospitals (0.2020 → 0.1885) | the state is known even for a new hospital |
| Over **all** rows V5 moves only from 0.0971 to 0.0968, and the 4+ group gets a little worse | **too small** to call an improvement from one split |

**Next idea:** find more facts that exist for a **new** hospital (such as its size or type), if we can get them honestly.

**Quick check:** Why is the model weak for a new hospital?

**Interview answer:**
> "I split the errors by how often each category appeared in training. Unseen categories were clearly worse, so the next step is information that exists even for a new category."

---

## 12. Choose an encoder in 10 seconds

```text
1. The TARGET of a classifier?          → LabelEncoder
2. A REAL order?                        → ordinal, with your order (for a linear model, also try one-hot)
3. Nominal, FEW categories?             → one-hot
4. Nominal, MANY categories?
     linear model                       → sparse one-hot + regularisation (group rare ones),
                                          or out-of-fold target encoding
     tree model                         → integer codes, or out-of-fold target encoding
     neural network with much data      → embedding
```

"Few" has no fixed number. A rough start is **up to 15 or 20**, and it depends on how many rows each category has.

| Encoder | A common rule for an **unknown** category |
|---|---|
| ordinal / label | a special code such as −1 |
| one-hot | all zeros, or the "infrequent" column |
| binary | all zeros |
| frequency | 0 |
| target | the training average ȳ |
| embedding | one extra row kept for "unknown" |

### The interview classic: 10,000 categories
Name options to **compare** on validation:

| Option | Watch out for |
|---|---|
| group rare categories into "Other" | you lose detail inside "Other" |
| sparse one-hot with regularisation | still very many weights |
| smoothed out-of-fold target encoding | leakage if done wrong, and confounding (section 10) |
| frequency (1 column) or binary (14 columns) | they may carry no signal |
| **hashing**: a hash function sends each category to one of a fixed number of columns (`FeatureHasher`) | **collisions**: two categories share a column |
| embedding | needs much data and a neural network |
| replace an ID with real facts (region, size) | you must have the facts at prediction time |

Some tree libraries, such as LightGBM and CatBoost, can also take categorical columns directly. We do not use them today.

**Quick check:** What would you try first in a linear model for `T-shirt size`, and for `colour` with 6 values?

**Interview answer:**
> "I ask whether there is a real order, how many categories there are, and which model I use. For very high cardinality I compare grouping, sparse one-hot, out-of-fold target encoding and, with enough data, embeddings."

---

## 13. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `OneHotEncoder` (sklearn) | 0/1 columns and remembers the categories | real projects | set `handle_unknown`; output is sparse by default |
| `OrdinalEncoder` (sklearn) | integer codes for feature columns | ordinal data, trees | the default order is **alphabetical** |
| `LabelEncoder` (sklearn) | integer codes for **y** | class labels | not for feature tables |
| `TargetEncoder` (sklearn) | smoothed target encoding | high cardinality | only `fit_transform` cross fits |
| `pd.get_dummies` (pandas) | quick one-hot | exploring | it does not remember the training columns for new data |
| `category_encoders` | many encoders (`BinaryEncoder`, `MEstimateEncoder`, ...) | ones sklearn lacks | its `TargetEncoder` has another formula and no cross fitting |
| `nn.Embedding` (PyTorch) | a learned lookup table | neural networks | keep a row for unknown values |

On Day 15 the encoder goes inside a `Pipeline`, so training and live data take the same steps.

**Quick check:** Why is `pd.get_dummies` risky for live data?

**Interview answer:**
> "In production I use a fitted encoder object, because it remembers the training categories and has a clear rule for unknown values."

---

## 14. Day summary

| Idea | One line |
|---|---|
| Label | arbitrary codes; mainly class labels, sometimes trees |
| Ordinal | codes in the real order that **you** give |
| One-hot | one 0/1 column each; drop one for a plain linear model with an intercept |
| Binary | the code in base 2; few columns, no meaning |
| Frequency | count / n; equal counts become equal numbers |
| Target | `(Σy_c + m·ȳ) / (n_c + m)` |
| Leakage | a row's own target inside its feature; use out-of-fold |
| Embedding | a learned lookup table |
| Honest result | the "usual best" encoder is not always best: measure it |

**Done when:** you can pick the encoder for any column in 10 seconds and say why. Practise with the drill at the end of [dataset practice](dataset_practice.md).

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
