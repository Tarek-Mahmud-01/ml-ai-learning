# Day 10 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| `ames_houses.csv` | one house sale in Ames, Iowa | Dean De Cock's Ames housing data (OpenML 43926) |
| `hospital_payments.csv` | one treatment group at one US hospital | CMS Medicare data, fiscal year 2011 (OpenML 42559) |

Test rows are never used here.

---

## Lesson 1 — Count the categories (Ames)
**Predict:** which column has more categories, `Neighborhood` or `Kitchen_Qual`? Which one is ordinal?

```python
import pandas as pd

import numpy as np

houses = pd.read_csv("datasets/ames_houses.csv")
train = houses.iloc[np.random.default_rng(42).permutation(len(houses))[:2051]]
for col in ["Neighborhood", "Foundation", "House_Style", "Kitchen_Qual", "Central_Air"]:
    counts = train[col].value_counts()
    print(f"{col:<14} categories: {len(counts):>3}   rarest has {counts.min()} row(s)")
```

<details><summary>Check after you try</summary>

In the training rows, `Neighborhood` has **27** categories and `Kitchen_Qual` has **5**. Only `Kitchen_Qual` has a real order. `Foundation` has 6, `House_Style` 8 and `Central_Air` 2. Some categories are very rare: `Kitchen_Qual` has one with only **1** row, and `Neighborhood` one with only **2**.
</details>

---

## Lesson 2 — The order trap (Ames)
**Predict:** with the default `OrdinalEncoder`, which kitchen level gets the **largest** code?

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

houses = pd.read_csv("datasets/ames_houses.csv")
train = houses.iloc[np.random.default_rng(42).permutation(len(houses))[:2051]].copy()
train["code"] = OrdinalEncoder().fit_transform(train[["Kitchen_Qual"]])[:, 0]
print(train.groupby(["code", "Kitchen_Qual"]).Sale_Price.mean().round(0).to_string())
```

<details><summary>Check after you try</summary>

`Typical` gets the largest code (4), and `Excellent` gets 0. The average price **falls and rises** as the code grows, so one straight line cannot describe it.
</details>

---

## Lesson 3 — One-hot and unknown categories (hospital)
**Predict:** will every hospital in the validation rows also be in the training rows?

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

data = pd.read_csv("datasets/hospital_payments.csv", dtype={"drg_code": str, "provider_id": str})
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:8400]], data.iloc[rows[8400:10200]]

for col in ["state", "drg_code", "provider_id"]:
    table = OneHotEncoder(handle_unknown="ignore").fit(train[[col]]).transform(val[[col]])
    unknown = int((np.asarray(table.sum(axis=1)).ravel() == 0).sum())
    print(f"{col:<12} columns: {table.shape[1]:>5}   validation rows with an unknown value: {unknown}")
```

<details><summary>Check after you try</summary>

`state` makes **51** columns and `drg_code` **100**, with no unknown values. `provider_id` makes **2,628** columns, and **130** validation rows come from a hospital that was never in training. Their hospital part is all zeros. High-cardinality columns will meet new values.
</details>

---

## Lesson 4 — Frequency ties (Ames)
**Predict:** can two different neighbourhoods get the same frequency code?

```python
import numpy as np
import pandas as pd

houses = pd.read_csv("datasets/ames_houses.csv")
train = houses.iloc[np.random.default_rng(42).permutation(len(houses))[:2051]]
counts = train.Neighborhood.value_counts()
ties = counts[counts.duplicated(keep=False)]
price = train.groupby("Neighborhood").Sale_Price.mean()
for name in ties.index:
    print(f"{name:<42} rows {ties[name]:>3}   average price {price[name]:>9,.0f}")
```

<details><summary>Check after you try</summary>

Yes. `Brookside` and `Mitchell` both have **79** rows, but their average prices are about 127,000 and 159,000 dollars. `Briardale` and `Meadow_Village` both have **23** rows. Each pair gets **identical** frequency codes, so the model cannot tell them apart with this one column.
</details>

---

## Lesson 5 — Why is validation easier than training? (Ames)
**Predict:** with only `Gr_Liv_Area` and `Year_Built`, the training RMSE is 48,512 and the validation RMSE is 39,099. What could be different about the training rows?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

houses = pd.read_csv("datasets/ames_houses.csv")
rows = np.random.default_rng(42).permutation(len(houses))
train, val = houses.iloc[rows[:2051]], houses.iloc[rows[2051:2490]]
cols = ["Gr_Liv_Area", "Year_Built"]
model = LinearRegression().fit(train[cols], train.Sale_Price)

for name, part in [("training", train), ("validation", val)]:
    error = part.Sale_Price - model.predict(part[cols])
    usual = part.Gr_Liv_Area <= 4000
    print(f"{name:<11} houses over 4000 sq ft: {(~usual).sum()}   RMSE all {np.sqrt(np.mean(error ** 2)):>7,.0f}"
          f"   RMSE without them {np.sqrt(np.mean(error[usual] ** 2)):>7,.0f}")
print(train[train.Gr_Liv_Area > 4000][["Gr_Liv_Area", "Sale_Price", "Neighborhood"]].to_string(index=False))
```

<details><summary>Check after you try</summary>

The training rows hold **5** houses over 4,000 square feet, and the validation rows hold **none**. Three of the five sold for under 185,000 dollars, and a straight line misses them badly. Without the five, the training RMSE is 45,359. That explains **part** of the gap, not all of it. The rest comes from which rows fell in each part. We did **not** delete these rows in the lesson: Day 9 teaches how to decide.
</details>

---

## Lesson 6 — Smoothing: a rare and a common category (Ames)
**Predict:** which neighbourhood moves more when `m` grows: one with 1 or 2 houses, or one with 300?

```python
import numpy as np
import pandas as pd

houses = pd.read_csv("datasets/ames_houses.csv")
train = houses.iloc[np.random.default_rng(42).permutation(len(houses))[:2051]]
stats = train.groupby("Neighborhood").Sale_Price.agg(["sum", "count"]).sort_values("count")
prior = train.Sale_Price.mean()
show = [stats.index[0], stats.index[-1]]
print("overall average:", round(prior))
for m in [0, 1, 10, 100]:
    table = (stats["sum"] + m * prior) / (stats["count"] + m)
    print(f"m={m:<4}" + "   ".join(f"{n} (n={stats['count'][n]}): {table[n]:,.0f}" for n in show))
```

<details><summary>Check after you try</summary>

`Green_Hills` has only 2 houses. Its code falls from 280,000 to about 184,000, close to the overall average of 182,057. `North_Ames` has 309 houses. It moves much less, from 145,799 to 154,664, because its own rows outweigh the imaginary rows for small `m`.
</details>

---

## Lesson 7 — How much does the leak matter? (hospital)
**Predict:** which has the better **training** score, naive or out-of-fold target encoding? Which has the better **validation** score?

```python
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

data = pd.read_csv("datasets/hospital_payments.csv", dtype={"drg_code": str, "provider_id": str})
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:8400]], data.iloc[rows[8400:10200]]
y_train, y_val = np.log(train.total_payment.to_numpy()), np.log(val.total_payment.to_numpy())
drg = OneHotEncoder(handle_unknown="ignore").fit(train[["drg_code"]])

enc = TargetEncoder(smooth=0.0, target_type="continuous", cv=5, random_state=42)
oof = enc.fit_transform(train[["provider_id"]], y_train)
naive = enc.fit(train[["provider_id"]], y_train).transform(train[["provider_id"]])
new = enc.transform(val[["provider_id"]])

for name, hospital in [("naive", naive), ("out-of-fold", oof)]:
    A = sparse.hstack([drg.transform(train[["drg_code"]]), sparse.csr_matrix(hospital)]).tocsr()
    B = sparse.hstack([drg.transform(val[["drg_code"]]), sparse.csr_matrix(new)]).tocsr()
    model = Ridge(alpha=1.0).fit(A, y_train)
    print(f"{name:<12} train {np.sqrt(np.mean((y_train - model.predict(A)) ** 2)):.4f}"
          f"   validation {np.sqrt(np.mean((y_val - model.predict(B)) ** 2)):.4f}")
```

<details><summary>Check after you try</summary>

**Naive** wins on training (0.1599 against 0.1853) and **loses** on validation (0.2031 against 0.1839). The naive training score is a false promise.
</details>

---

## Lesson 8 — Frequency and binary on a high-cardinality column (hospital)
**Predict:** will frequency or binary encoding of the hospital beat having **no** hospital column?

```python
import numpy as np
import pandas as pd
from category_encoders import BinaryEncoder
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

data = pd.read_csv("datasets/hospital_payments.csv", dtype={"drg_code": str, "provider_id": str})
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:8400]], data.iloc[rows[8400:10200]]
y_train, y_val = np.log(train.total_payment.to_numpy()), np.log(val.total_payment.to_numpy())
drg = OneHotEncoder(handle_unknown="ignore").fit(train[["drg_code"]])


def score(name, extra=None):
    A, B = drg.transform(train[["drg_code"]]), drg.transform(val[["drg_code"]])
    if extra is not None:
        A = sparse.hstack([A, sparse.csr_matrix(extra[0])]).tocsr()
        B = sparse.hstack([B, sparse.csr_matrix(extra[1])]).tocsr()
    pred = Ridge(alpha=1.0).fit(A, y_train).predict(B)
    print(f"{name:<20}{A.shape[1]:>4} columns   validation {np.sqrt(np.mean((y_val - pred) ** 2)):.4f}")


score("no hospital column")
share = train.provider_id.value_counts() / len(train)
score("frequency", (train.provider_id.map(share).to_numpy()[:, None],
                    val.provider_id.map(share).fillna(0).to_numpy()[:, None]))
binary = BinaryEncoder(cols=["provider_id"])
score("binary", (binary.fit_transform(train[["provider_id"]]).to_numpy(float),
                 binary.transform(val[["provider_id"]]).to_numpy(float)))
```

<details><summary>Check after you try</summary>

No. Frequency (**0.2129**) and binary (**0.2127**) are about the same as no hospital column (**0.2129**). Neither number tells the model anything about how expensive a hospital is.
</details>

---

## Lesson 9 — An embedding network (hospital)
**Predict:** which vector size will do best on validation: d = 1, 2 or 4? (About 3 rows per hospital.)

Neural networks come in Part 6. Here you only compare the scores.

```python
import numpy as np
import pandas as pd
import torch
from torch import nn

torch.set_num_threads(1)
data = pd.read_csv("datasets/hospital_payments.csv", dtype={"drg_code": str, "provider_id": str})
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:8400]], data.iloc[rows[8400:10200]]
y_train, y_val = np.log(train.total_payment.to_numpy()), np.log(val.total_payment.to_numpy())


def codes(column):
    table = {name: i + 1 for i, name in enumerate(sorted(train[column].unique()))}   # 0 = unknown
    as_tensor = lambda part: torch.tensor(part[column].map(table).fillna(0).to_numpy(int))
    return as_tensor(train), as_tensor(val), len(table) + 1


d_train, d_val, n_drg = codes("drg_code")
h_train, h_val, n_hospital = codes("provider_id")
target = torch.tensor(y_train - y_train.mean(), dtype=torch.float32)


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.treatment = nn.Embedding(n_drg, 8)
        self.hospital = nn.Embedding(n_hospital, d)
        self.head = nn.Sequential(nn.Linear(8 + d, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, t, h):
        return self.head(torch.cat([self.treatment(t), self.hospital(h)], dim=1))[:, 0]


for d in [1, 2, 4]:
    torch.manual_seed(42)
    net = Net(d)
    optimiser = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=0.001)
    shuffle = torch.Generator().manual_seed(42)
    for epoch in range(20):
        for batch in torch.randperm(len(target), generator=shuffle).split(256):
            loss = ((net(d_train[batch], h_train[batch]) - target[batch]) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    with torch.no_grad():
        on_train = net(d_train, h_train).numpy() + y_train.mean()
        on_val = net(d_val, h_val).numpy() + y_train.mean()
    print(f"d={d}  train {np.sqrt(np.mean((y_train - on_train) ** 2)):.3f}"
          f"  validation {np.sqrt(np.mean((y_val - on_val) ** 2)):.3f}")
```

<details><summary>Check after you try</summary>

On this computer: **d = 1** gave 0.105, **d = 2** gave 0.108 and **d = 4** gave 0.118 on validation. The largest vector has the lowest training error (0.061) and the worst validation error: it overfits. The network does not beat the leftover encoding (0.097). Another PyTorch version or other settings can give slightly different numbers.
</details>

---

## Final task A — the 10-second drill
Pick an encoder for each column. Say it **in 10 seconds** each, then give one reason.

| # | Column | Model |
|---|---|---|
| 1 | T-shirt size: S, M, L, XL | linear regression |
| 2 | car colour, 6 values | linear regression |
| 3 | class label: spam, not spam | any classifier |
| 4 | postcode, 5,000 values | linear regression |
| 5 | education level: primary, secondary, university | tree model |
| 6 | payment method, 4 values | KNN |
| 7 | product ID, 2 million values, 500 million rows | neural network |
| 8 | country, 190 values, many with very few rows | linear regression |
| 9 | yes / no answer | any model |
| 10 | month of a sale, 12 values | linear regression |

Check with [answers.md](answers.md).

## Final task B — report to a manager
A manager says: **"Target encoding is the most advanced encoder, so use it everywhere."**

Write 4 sentences:
1. What did our hospital data show? (use two numbers)
2. Why did the plain version do badly there?
3. What is the main risk of target encoding?
4. What would you do before choosing an encoder for a new column?

Put your answer in [results_log.md](results_log.md).
