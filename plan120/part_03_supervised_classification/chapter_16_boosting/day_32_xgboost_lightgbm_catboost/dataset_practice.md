# Day 32 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The code imports [gbm_tools.py](gbm_tools.py).

| Data | One row is... | From |
|---|---|---|
| `datasets/adult_sample.csv` (lessons 1, 3, 4, 5 and 6) | one adult in the 1994 US census | UCI Adult, CC BY 4.0; a random sample of 15,000 rows; 6 duplicates removed; Day 1 split (10,495 training and 2,249 validation rows) |
| a leaf of 4 rows (lesson 2) | one row of a made-up leaf | **made up for practice** |

The **test rows are not used** in any lesson. The positive class is **income over 50K**.

---

## Lesson 1 — How lucky is one validation set?
**Predict:** in the lesson the validation AUC (0.93) was higher than the CV AUC (0.91). We split the same table 10 times with other seeds, fit LightGBM (100 trees, learning rate 0.1) on the training part and score the validation part. Will the validation AUC be 0.93 each time?

```python
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from gbm_tools import load_adult, split_rows, text_columns

warnings.filterwarnings("ignore")
table, y = load_adult()
for column in text_columns(table):
    table[column] = table[column].astype("category")
scores = []
for seed in range(10):
    train, val, _ = split_rows(len(y), seed)
    model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=0, verbose=-1).fit(table.iloc[train], y[train])
    scores.append(roc_auc_score(y[val], model.predict_proba(table.iloc[val])[:, 1]))
print("validation AUC for 10 splits:", np.round(scores, 4).tolist())
print(f"mean {np.mean(scores):.4f}, standard deviation {np.std(scores):.4f}, smallest {min(scores):.4f}, biggest {max(scores):.4f}")
```

<details><summary>Check after you try</summary>

**No.** The validation AUC for the 10 splits goes from 0.9030 to 0.9289, with a mean of 0.9192 and a standard deviation of 0.0082. The lesson's split (0.93) is at the high end: it was an **easy draw**. The CV AUC (0.91) is closer to the usual value (and part of the gap is that the CV models fit on a little less data). So one validation set gives a score of about ± 0.008, and a difference of 0.002 between two libraries cannot be seen on it.
</details>

---

## Lesson 2 — A leaf by hand, with the log loss
**Predict:** a leaf holds 4 rows. The model says `p` = 0.2, 0.2, 0.8 and 0.8, and the true classes `y` are 0, 1, 1, 1. Will the leaf value `w*` be positive or negative? Will a larger `λ` make it bigger or smaller?

```python
import numpy as np

p = np.array([0.2, 0.2, 0.8, 0.8])
y = np.array([0, 1, 1, 1])
g = p - y                         # the slope of the log loss
h = p * (1 - p)                   # its curvature
G, H = g.sum(), h.sum()
print(f"g = {g.round(2).tolist()}, h = {h.round(2).tolist()}, G = {G:.2f}, H = {H:.2f}")
for reg_lambda in (0, 1, 5):
    print(f"lambda {reg_lambda}: w* = -G / (H + lambda) = {-G / (H + reg_lambda):.4f}")
print(f"first-order version (mean of y - p) = {np.mean(y - p):.4f}")
```

<details><summary>Check after you try</summary>

The value is **positive**: `G` = −1.00 (the model is too low for these rows, because three of the four rows are class 1), so `w*` = 1.5625 for `λ = 0`: raise the log-odds. A larger `λ` makes it **smaller**: 0.6098 for `λ = 1` and 0.1773 for `λ = 5`. The Newton step with `λ = 0` (1.5625) is about six times the first-order mean residual (0.25): the curvature `H = 0.64` is small, so the step is long (Day 31, section 8).
</details>

---

## Lesson 3 — Level by level, or leaf by leaf, with the same number of leaves
**Predict:** XGBoost with `max_depth=3` has at most 8 leaves per tree. LightGBM with `num_leaves=8` also has 8. Which one has the better validation AUC?

```python
import warnings

from gbm_tools import adult_split, validation_score

warnings.filterwarnings("ignore")
X, y, X_val, y_val = adult_split()
print("model                              validation AUC   log loss   trees")
for name, library, options in [("XGBoost, max_depth 3 (8 leaves)", "xgboost", {"max_depth": 3}),
                               ("LightGBM, num_leaves 8", "lightgbm", {"num_leaves": 8}),
                               ("LightGBM, num_leaves 31 (default)", "lightgbm", {}),
                               ("XGBoost, max_depth 6 (default)", "xgboost", {})]:
    auc, loss, trees = validation_score(library, X, y, X_val, y_val, **options)
    print(f"{name:34s} {auc:12.4f} {loss:10.4f} {trees:7d}")
```

<details><summary>Check after you try</summary>

The order is LightGBM with 8 leaves (0.9352, log loss 0.2664), LightGBM with 31 leaves (0.9337), XGBoost with depth 3 (0.9326) and XGBoost with depth 6 (0.9307). The whole range is 0.0045, **smaller than the 0.008 of lesson 1**, so we cannot name a winner. What we can say: the small trees (8 leaves) are at least as good as the default big ones on this table of about 10,000 rows, and they need more trees (123 and 137 instead of 43 and 74). With the same 8 leaves, the leaf-wise tree is a little ahead of the level-wise tree (0.9352 against 0.9326), but not by more than noise.
</details>

---

## Lesson 4 — Does a useless column hurt?
**Predict:** `fnlwgt` is a census sampling weight. XGBoost used it more often than any column except `occupation` and `education`. We drop it. Will the 5-fold CV AUC fall, stay, or rise?

```python
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score
from gbm_tools import FOLDS, adult_split, new_model, inner_split, fit_stopping, probability

warnings.filterwarnings("ignore")
X, y, _, _ = adult_split()
for label, table in [("all 14 columns", X), ("without fnlwgt", X.drop(columns="fnlwgt")),
                     ("without fnlwgt and education", X.drop(columns=["fnlwgt", "education"]))]:
    scores = []
    for fit_rows, score_rows in FOLDS.split(table, y):
        a, b = inner_split(len(fit_rows))
        model = new_model("xgboost", max_depth=3)
        fit_stopping("xgboost", model, table.iloc[fit_rows[a]], y[fit_rows[a]], table.iloc[fit_rows[b]], y[fit_rows[b]])
        scores.append(roc_auc_score(y[score_rows], probability("xgboost", model, table.iloc[score_rows])))
    print(f"{label:30s} CV AUC {np.mean(scores):.4f} ± {np.std(scores):.4f}")
```

<details><summary>Check after you try</summary>

It **stays**: 0.9120 with all 14 columns, 0.9119 without `fnlwgt` and 0.9126 without `fnlwgt` and `education`. The three numbers are within 0.0007, and the spread between folds is 0.002 to 0.003. So `fnlwgt` was used in many questions (high **weight** importance) but adds nothing that we can measure here: the **gain** importance was right and the weight importance was misleading. `education` and `education_num` say the same thing in two forms, so dropping one costs nothing here. We chose these columns with CV on the training rows, not with the validation rows.
</details>

---

## Lesson 5 — The threshold for recall
**Predict:** at the threshold 0.5, the model finds 66% of the "over 50K" people. We want to find about 80%. What happens to the precision?

```python
import warnings

import xgboost as xgb
from sklearn.metrics import precision_score, recall_score
from gbm_tools import adult_split, inner_split

warnings.filterwarnings("ignore")
X, y, X_val, y_val = adult_split()
a, b = inner_split(len(y))
model = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.1, max_depth=3, early_stopping_rounds=50, enable_categorical=True, random_state=0)
model.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], verbose=False)
p = model.predict_proba(X_val)[:, 1]
print("threshold  precision  recall  rows called 'over 50K'")
for threshold in (0.5, 0.4, 0.35, 0.3, 0.2):
    said = p > threshold
    print(f"{threshold:9.2f}  {precision_score(y_val, said):9.3f}  {recall_score(y_val, said):6.3f}  {said.sum():12d}")
```

<details><summary>Check after you try</summary>

The precision **falls** as the recall rises: 0.788 and 0.656 at 0.5; 0.684 and 0.789 at 0.35; 0.636 and 0.835 at 0.30; 0.562 and 0.919 at 0.2. To find about 80% of the "over 50K" people you need a threshold of about 0.3 to 0.35, and then 32% to 36% of the people that you call "over 50K" are wrong. The number of rows called "over 50K" grows from 449 to 709 (there are 540 real ones in the validation rows). Choose the threshold from the costs of the two mistakes (Day 22), and on rows that are not the ones you report.
</details>

---

## Lesson 6 — The learning rate and the trees that early stopping keeps
**Predict:** with learning rates 0.3, 0.1 and 0.03, will the number of trees kept change? Will the validation AUC change?

```python
import warnings

from gbm_tools import adult_split, validation_score

warnings.filterwarnings("ignore")
X, y, X_val, y_val = adult_split()
print("learning rate   XGBoost: trees, AUC      LightGBM: trees, AUC")
for rate in (0.3, 0.1, 0.03):
    xg = validation_score("xgboost", X, y, X_val, y_val, learning_rate=rate)
    lg = validation_score("lightgbm", X, y, X_val, y_val, learning_rate=rate)
    print(f"{rate:13.2f}   {xg[2]:14d}, {xg[0]:.4f}      {lg[2]:14d}, {lg[0]:.4f}")
```

<details><summary>Check after you try</summary>

A smaller rate keeps **many more trees**: XGBoost 29, 74 and 263; LightGBM 15, 43 and 179 for the rates 0.3, 0.1 and 0.03. The AUC changes little: XGBoost 0.9302, 0.9307, 0.9326; LightGBM 0.9320, 0.9337, 0.9344. The rise from rate 0.3 to rate 0.03 is about 0.0024 in both libraries, which is below the noise of one validation set (lesson 1). The product `rate × trees` is nearly the same for XGBoost (8.7, 7.4 and 7.9): the same law as on Day 31. The price of 0.03 is about nine times more trees than at 0.3, to fit and to keep. A usual way: work with 0.1, and lower the rate at the end for the last bit.
</details>

---

## Final task — advice to a bank
A bank asks for a model that predicts whether a customer will repay a loan. The table has **2 million rows** and 40 columns. 12 of them are **text** (for example the town, with up to 5,000 values, and the job title). The model must answer one customer in **5 milliseconds**. A manager says: "Use CatBoost, it is the best with text."

Write 4 sentences:
1. What do you check first about the data (rows, the 12 text columns, the label)?
2. Which library would you try first, and which second? Say why.
3. How would you choose the number of trees, and on which rows?
4. What would you measure besides the score before you decide?

Put your answer in [results_log.md](results_log.md).
