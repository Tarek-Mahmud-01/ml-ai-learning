# Day 32 — XGBoost, LightGBM and CatBoost: gradient boosting made fast and careful

[← Day page](README.md)

On Day 31 you wrote the boosting loop yourself, and it worked. But it has three weak points for real work. It is **slow** on big tables. It uses only the **slope** of the loss, not its curvature, and it has no penalty against big or complicated trees. And it cannot read **missing values** or **text categories** without help. Three libraries, XGBoost, LightGBM and CatBoost, fix these, and scikit-learn has a fast version of its own, `HistGradientBoosting`. They are the most used models for tables today.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [gbm_tools.py](gbm_tools.py): it holds the data split and the early-stopping helper. A block with CatBoost takes up to a minute.
**Data:** the Adult income table (an extract of the 1994 US census, often used to compare methods). **The test rows are not used today.** The table has columns such as race and sex. Predicting a person's income from them is a topic of fairness and law: we use the data to **compare libraries**, not to build a tool that judges people.

---

## 1. The idea: what the libraries add

**Definition:** **XGBoost** (Chen and Guestrin, 2016), **LightGBM** (Microsoft, Ke et al., 2017) and **CatBoost** (Yandex, Prokhorenkova et al., 2018) are libraries for gradient boosting with trees. All three keep the loop of Day 31. They add:

| What they add | What it does | Section |
|---|---|---|
| **second derivative** (the Hessian) | a better step for each leaf: slope ÷ curvature, as in section 8 of Day 31 | 2 |
| **a penalty** on the leaves | `γ` for every leaf and `λ` against big leaf values: less overfitting | 2 |
| **histograms** | each column is cut into at most 255 groups, so a split search tests about 254 cuts, not thousands | 5 |
| **tree growth rules** | level by level (XGBoost), leaf by leaf (LightGBM), symmetric (CatBoost) | 5 |
| **missing values and categories** | read without help | 6 |
| **early stopping**, column sampling | built in | 3 |

| | XGBoost | LightGBM | CatBoost | `HistGradientBoosting` (scikit-learn) |
|---|---|---|---|---|
| trees grow | level by level | **leaf by leaf** (`num_leaves`) | **symmetric** trees (the same question on every node of a level) | leaf by leaf (`max_leaf_nodes`) |
| text categories | `enable_categorical=True` and the pandas `category` type | the pandas `category` type | **raw text** (`cat_features`), with ordered target statistics | `categorical_features="from_dtype"` |
| missing values | learns a default direction at every question | the same | a rule for numbers (`nan_mode`); text must not be empty | the same as XGBoost |

The defaults are different, so a comparison with defaults is not a comparison of the ideas. Here they are, read from the libraries:

```python
import json
import warnings

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

warnings.filterwarnings("ignore")
rows = np.arange(24, dtype=float).reshape(12, 2)           # 12 tiny rows, only to get fitted models
labels = np.array([0, 1] * 6)
booster = xgb.XGBClassifier().fit(rows, labels).get_booster()
s = json.loads(booster.save_config())["learner"]["gradient_booster"]["tree_train_param"]
light = lgb.LGBMClassifier(verbose=-1).get_params()
hist = HistGradientBoostingClassifier().get_params()
cat = CatBoostClassifier(verbose=0, allow_writing_files=False).fit(rows, labels).get_all_params()
print("XGBoost ", {"trees": len(booster.get_dump()), "learning_rate": round(float(s["learning_rate"]), 2), "max_depth": s["max_depth"],
                   "reg_lambda": s["lambda"], "gamma": s["gamma"]})
print("LightGBM", {"trees": light["n_estimators"], "learning_rate": light["learning_rate"], "num_leaves": light["num_leaves"],
                   "reg_lambda": light["reg_lambda"]})
print("HistGB  ", {"trees": hist["max_iter"], "learning_rate": hist["learning_rate"], "max_leaf_nodes": hist["max_leaf_nodes"],
                   "l2_regularization": hist["l2_regularization"]})
print("CatBoost", {"trees": cat["iterations"], "depth": cat["depth"], "l2_leaf_reg": cat["l2_leaf_reg"], "grow_policy": cat["grow_policy"]},
      "(its learning rate is chosen from the data)")
```
```output
XGBoost  {'trees': 100, 'learning_rate': 0.3, 'max_depth': '6', 'reg_lambda': '1', 'gamma': '0'}
LightGBM {'trees': 100, 'learning_rate': 0.1, 'num_leaves': 31, 'reg_lambda': 0.0}
HistGB   {'trees': 100, 'learning_rate': 0.1, 'max_leaf_nodes': 31, 'l2_regularization': 0.0}
CatBoost {'trees': 1000, 'depth': 6, 'l2_leaf_reg': 3, 'grow_policy': 'SymmetricTree'} (its learning rate is chosen from the data)
```

**When it is a good choice:** a table with mixed columns and many rows. **A bad choice:** when you need to explain every decision, when you have very few rows (a simple model may do as well, Day 31), or for images and text (Part 6).

**Quick check:** XGBoost, LightGBM and CatBoost all say "gradient boosting". Name two things that they have and your Day 31 code does not.

**Interview answer:**
> "They are fast, regularised versions of gradient boosting. They use the second derivative of the loss for each leaf, a penalty on the leaves, histogram split search, and built-in handling of missing values, categories and early stopping."

---

## 2. New maths: the second derivative, and a leaf with a penalty

**The second derivative.** The first derivative (the slope) tells **which way** to move. The **second derivative** tells how fast the slope itself changes: the **curvature**. If the curve bends fast (a big curvature), take a small step. If it bends slowly, you can take a long step. The best step is `−slope ÷ curvature` (Newton's rule). For one row, call the slope `g` and the curvature `h`:

| Loss | `g` (slope of the loss at `F`) | `h` (curvature) |
|---|---|---|
| squared error `½(y − F)²` | `F − y` | `1` |
| log loss, `p = 1 ÷ (1 + e^(−F))` | `p − y` | `p(1 − p)` |

(On Day 31 we used the **negative** slope, `y − F` or `y − p`. Here `g` is the plain slope, so the sign is the other way.)

**One leaf.** A new tree adds one number `w` to every row in a leaf. Let `G` = the sum of `g` of the rows in the leaf and `H` = the sum of their `h`. For a small change `w`, the loss changes by about `G·w + ½·H·w²` (a slope part and a curvature part). The libraries minimise **the loss plus a penalty** for each tree `f`: `objective = Σ L(yᵢ, ŷᵢ) + Σ Ω(f)`, with `Ω(f) = γ·T + ½·λ·Σ w²` (`Ω` is the Greek letter omega: the penalty of one tree, and `ŷᵢ` is the answer for row `i`). `T` is the number of leaves of the tree, and `Σ w²` adds the squares of its leaf values. For one leaf this is the penalty `½·λ·w²` (λ is `reg_lambda`: big leaf values cost more) and `γ` (a price for each leaf). The best `w` makes the sum smallest. Its slope is zero: `G + (H + λ)·w = 0`, so

```text
w* = −G ÷ (H + λ)
```

and the loss goes down by `½ · G² ÷ (H + λ)`. With `λ = 0` and squared error, `w* = −G ÷ H` is the **mean residual**: the leaf of Day 31. A bigger `λ` pulls `w*` toward 0.

**A question.** If a question splits a node into a left part (`G_L`, `H_L`) and a right part (`G_R`, `H_R`), the loss goes down by the **gain**:

```text
gain = ½ × [ G_L² ÷ (H_L + λ)  +  G_R² ÷ (H_R + λ)  −  (G_L + G_R)² ÷ (H_L + H_R + λ) ]  −  γ
```

The first two terms are the two new leaves; the third is the old leaf. **Make the question only if the gain is above 0**: so γ is the price of one more leaf, and it prunes weak questions.

### By hand: the six students of Day 31, squared error
The start is `F = 6`, so `g = F − y = 6 − y` = 4, 2, 1, −3, −4, 0, and `h = 1` for every row. We cut between hours 3 and 4:

| | rows | `G` | `H` | `w* = −G ÷ (H + λ)`, `λ = 0` | `λ = 1` | `λ = 3` |
|---|---|---|---|---|---|---|
| left | 1, 2, 3 | 4 + 2 + 1 = **7** | 3 | −7 ÷ 3 = **−2.333** | −7 ÷ 4 = **−1.75** | −7 ÷ 6 = **−1.167** |
| right | 4, 5, 6 | −3 − 4 + 0 = **−7** | 3 | **+2.333** | **+1.75** | **+1.167** |

```text
gain, λ = 1:   ½ × [ 7² ÷ 4  +  7² ÷ 4  −  0² ÷ 7 ]  =  ½ × 24.5  =  12.25
gain, λ = 0:   ½ × [ 49 ÷ 3 + 49 ÷ 3 − 0 ]            =  16.33
```

With `λ = 0` the leaves are the Day 31 means (−2.333 and +2.333). With `λ = 1` they shrink to ±1.75, and with `λ = 3` to ±1.167: **λ is a shrinkage inside each leaf**, on top of the learning rate. For log loss, the first round has `p = 0.5` for every row: `g` = ±0.5 and `h` = 0.25. If the three left rows are classes 0 and the three right rows are classes 1, then `G_L = 1.5`, `H_L = 0.75`, and with `λ = 1`: `w* = −1.5 ÷ (0.75 + 1) = −0.857`. A leaf that is **pure** would want a log-odds of minus infinity: `λ` keeps the value finite.

We check all of it with XGBoost (a tree of depth 1, learning rate 1, so that the leaf value is `w*`):

```python
import warnings

import numpy as np
import xgboost as xgb

warnings.filterwarnings("ignore")
hours = np.array([1, 2, 3, 4, 5, 6.0]).reshape(-1, 1)
score = np.array([2, 4, 5, 9, 10, 6.0])


def one_tree(reg_lambda, gamma=0.0):
    model = xgb.XGBRegressor(n_estimators=1, max_depth=1, learning_rate=1.0, base_score=6.0, reg_lambda=reg_lambda,
                             gamma=gamma, tree_method="exact", random_state=0).fit(hours, score)
    return model.get_booster().trees_to_dataframe()


for reg_lambda in (0, 1, 3):
    tree = one_tree(reg_lambda)
    leaves = tree[tree.Feature == "Leaf"]
    print(f"lambda {reg_lambda}: question hours <= {tree.Split.iloc[0]}, leaf values {leaves.Gain.round(4).tolist()}, "
          f"printed Gain {tree.Gain.iloc[0]:.3f}")
for gamma in (24.4, 24.6):
    print(f"lambda 1, gamma {gamma}: the tree has {len(one_tree(1, gamma))} nodes")

y01 = np.array([0, 0, 0, 1, 1, 1])
tree = xgb.XGBClassifier(n_estimators=1, max_depth=1, learning_rate=1.0, base_score=0.5, reg_lambda=1,
                         tree_method="exact", min_child_weight=0).fit(hours, y01).get_booster().trees_to_dataframe()
print("log loss, lambda 1: leaf values", tree[tree.Feature == "Leaf"].Gain.round(4).tolist(), "| printed Gain", round(tree.Gain.iloc[0], 4))
```
```output
lambda 0: question hours <= 3.5, leaf values [-2.3333, 2.3333], printed Gain 32.667
lambda 1: question hours <= 3.5, leaf values [-1.75, 1.75], printed Gain 24.500
lambda 3: question hours <= 3.5, leaf values [-1.1667, 1.1667], printed Gain 16.333
lambda 1, gamma 24.4: the tree has 3 nodes
lambda 1, gamma 24.6: the tree has 1 nodes
log loss, lambda 1: leaf values [-0.8571, 0.8571] | printed Gain 2.5714
```

What the numbers say:
- The **leaf values** are those of the table (±2.3333, ±1.75, ±1.1667) and, for log loss, ±0.8571. The **printed Gain** is exactly **twice** the gain of the formula (32.667 = 2 × 16.33, 24.5 = 2 × 12.25): XGBoost leaves out the ½.
- And `γ` is compared with that doubled number: with `γ = 24.4` the tree still has its question (3 nodes), with `γ = 24.6` it does not (1 node). So in XGBoost, `gamma` is on a scale **twice** as big as in the formula above. The formula is the paper's, the number in the library is its own: always check.

**Quick check:** a leaf has `G = −6`, `H = 4` and `λ = 2`. What is `w*`?

**Interview answer:**
> "The libraries use a second-order approximation of the loss. Each leaf gets the value minus G over H plus lambda, where G and H are the sums of the first and second derivatives. A question is made only if its gain, minus gamma, is positive."

---

## 3. The same task for four libraries, and early stopping

The Adult table has 14 columns: 6 numbers (`age`, `education_num`, `capital_gain`, ...) and 8 text columns (`workclass`, `occupation`, `native_country`, ...). The task: is the yearly income **over 50K**? That is the **positive class** (1). The file `datasets/adult_sample.csv` is a random sample of 15,000 rows of the UCI table (see the day page for the licence). We use the Day 1 split after removing duplicate rows. In the text columns, `?` in the original file is an empty value: **three columns have missing values**.

```python
from gbm_tools import adult_split, load_adult, split_rows, text_columns

table, y = load_adult()
train, val, test = split_rows(len(y))
print(f"{len(y)} rows after removing duplicates | train {len(train)}, validation {len(val)}, test {len(test)}")
print(f"positive class = income over 50K: {y[train].mean():.1%} of the training rows")
X, y_train, X_val, y_val = adult_split()
print("always 'at most 50K' on the validation rows: accuracy", round((y_val == 0).mean(), 4))
print("text columns:", {c: int(table[c].nunique()) for c in text_columns(table)})
print("missing values:", {c: int(n) for c, n in table.isna().sum().items() if n})
```
```output
14994 rows after removing duplicates | train 10495, validation 2249, test 2250
positive class = income over 50K: 23.9% of the training rows
always 'at most 50K' on the validation rows: accuracy 0.7599
text columns: {'workclass': 8, 'education': 16, 'marital_status': 7, 'occupation': 14, 'relationship': 6, 'race': 5, 'sex': 2, 'native_country': 41}
missing values: {'workclass': 855, 'occupation': 856, 'native_country': 266}
```

Because only 24% of the rows are positive, accuracy alone is not enough: the "always no" model already has 76%. We also use the **ROC AUC** and the **log loss** (Days 20 and 22).

**Early stopping, in four dialects.** On Day 31 you chose the number of trees with a curve. Every library can do it while training: you give it a part of the rows to **watch** (not the validation rows, and never the test rows), and a patience of 50. When the log loss on these rows has not improved for 50 trees, training stops and the best tree count is kept. We take 80% of the training rows to fit and 20% to watch. The four calls look different (`HistGradientBoosting` keeps its own 10% of the rows aside, so it has no `eval_set`):

```python
import warnings

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from gbm_tools import adult_split, for_catboost, inner_split, text_columns

warnings.filterwarnings("ignore")
X, y, X_val, y_val = adult_split()
fit, stop = inner_split(len(y))                      # 80% of the training rows to fit, 20% to watch
Xf, yf, Xs, ys = X.iloc[fit], y[fit], X.iloc[stop], y[stop]

xg = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.1, enable_categorical=True, early_stopping_rounds=50, random_state=0)
xg.fit(Xf, yf, eval_set=[(Xs, ys)], verbose=False)
lg = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.1, random_state=0, verbose=-1)
lg.fit(Xf, yf, eval_set=[(Xs, ys)], callbacks=[lgb.early_stopping(50, verbose=False)])
hg = HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.1, early_stopping=True, n_iter_no_change=50, random_state=0)
hg.fit(Xf, yf)                                       # it keeps 10% of Xf aside by itself
cb = CatBoostClassifier(iterations=1000, learning_rate=0.1, early_stopping_rounds=50, random_seed=0, verbose=0,
                        allow_writing_files=False)
cb.fit(for_catboost(Xf), yf, cat_features=text_columns(Xf), eval_set=(for_catboost(Xs), ys))

print("library    trees kept   validation AUC   validation log loss")
for name, model, kept, rows in [("xgboost", xg, xg.best_iteration + 1, X_val), ("lightgbm", lg, lg.best_iteration_, X_val),
                                ("histgb", hg, hg.n_iter_, X_val), ("catboost", cb, cb.get_best_iteration() + 1, for_catboost(X_val))]:
    p = model.predict_proba(rows)[:, 1]
    print(f"{name:10s} {kept:8d}   {roc_auc_score(y_val, p):14.4f}   {log_loss(y_val, p):18.4f}")
```
```output
library    trees kept   validation AUC   validation log loss
xgboost          74           0.9307               0.2731
lightgbm         43           0.9337               0.2704
histgb          105           0.9312               0.2725
catboost        340           0.9349               0.2668
```

All four reach a validation AUC between 0.9307 and 0.9349 and **stop at very different tree counts**: LightGBM at 43, XGBoost at 74, `HistGradientBoosting` at 105 and CatBoost at 340. CatBoost needs far more trees. A likely reason is that its symmetric trees are weaker, so each tree does less (we did not test this). The log-loss curves on the rows that we watch are in the picture. Each falls fast and then goes flat. The stop comes 50 trees **after** the lowest point, and the library returns the best tree:

![Log loss on the watched rows against the number of trees](plots/curves.png)

**Quick check:** why must the rows that watch the early stopping be different from the validation rows that you use for your final look?

**Interview answer:**
> "Early stopping watches the loss on rows held out of fitting and stops when it has not improved for a number of rounds. In XGBoost I pass early_stopping_rounds and an eval_set. The watched rows must not be the rows I use to report the score."

---

## 4. Measure: score, time and memory

We compare the four with the same 5 folds as Day 26. In each fold, 80% of the fitting rows fit the model, and 20% watch the early stopping.

```python
import warnings

import numpy as np
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from gbm_tools import FOLDS, LIBRARIES, adult_split, fit_stopping, inner_split, new_model, probability

warnings.filterwarnings("ignore")
X, y, X_val, y_val = adult_split()
print("library    CV accuracy   CV AUC            CV log loss   trees (mean)")
for library in LIBRARIES:
    scores, trees = [], []
    for fit_rows, score_rows in FOLDS.split(X, y):
        a, b = inner_split(len(fit_rows))
        model = new_model(library)
        trees.append(fit_stopping(library, model, X.iloc[fit_rows[a]], y[fit_rows[a]], X.iloc[fit_rows[b]], y[fit_rows[b]]))
        p = probability(library, model, X.iloc[score_rows])
        scores.append((accuracy_score(y[score_rows], p > 0.5), roc_auc_score(y[score_rows], p), log_loss(y[score_rows], p)))
    s = np.array(scores)
    print(f"{library:10s} {s[:, 0].mean():11.4f}   {s[:, 1].mean():.4f} ± {s[:, 1].std():.4f}   {s[:, 2].mean():11.4f}   {np.mean(trees):10.0f}")
```
```output
library    CV accuracy   CV AUC            CV log loss   trees (mean)
xgboost         0.8616   0.9103 ± 0.0035        0.3080           77
lightgbm        0.8595   0.9097 ± 0.0035        0.3091           57
histgb          0.8574   0.9057 ± 0.0053        0.3213          113
catboost        0.8602   0.9139 ± 0.0033        0.3026          226
```

- **All four beat the baseline** by a wide margin (AUC 0.91 against 0.50). The libraries are **close**: 0.9057 to 0.9139. The spread between folds is about 0.0035, so XGBoost, LightGBM and CatBoost (0.9097 to 0.9139, a gap of 0.004) are too close to rank with this evidence. `HistGradientBoosting` is 0.004 to 0.008 behind them.
- The score on the **validation rows** (section 3, 0.93) is higher than the CV score (0.91). The CV models are fitted on less data, but the main reason is that these validation rows are an **easy draw**: `dataset_practice.md` shows that other random splits of the same table give 0.90 to 0.93. This is the Day 26 lesson again: **one validation set is noisy**.

**Time and size.** The numbers change at every run, so they are not checked. This is **one run on the author's computer** of [time_libraries.py](time_libraries.py): 300 trees, learning rate 0.1, no early stopping, for each library.

```text
Adult income sample: 10495 training rows, 14 columns, 300 trees
library    fit (s)  predict 1000 rows (ms)  saved model (KB)
xgboost       1.65                  10.6               933
lightgbm      0.17                   9.8               998
histgb        0.76                  18.5              1257
catboost     27.43                   4.6               729
```

- On the **Adult table** LightGBM is the fastest and **CatBoost is about 160 times slower than LightGBM**. On a made-up **numeric** table of 100,000 rows and 30 columns (the same script), CatBoost needed about 5 s and LightGBM about 2 s: only a few times more. When we gave CatBoost only the 6 number columns of the Adult table, it needed about 1.5 s instead of 27 s (one run). So most of its time on Adult goes to the **statistics for the text columns** (section 6).
- CatBoost **predicts fastest** and stores the **smallest** model: symmetric trees are cheap to run.
- By **memory** I mean the size of the saved model. I did not measure the peak memory during training: the tool for it (`psutil`) is not installed here, so we do not guess.

**Quick check:** which library would you try first on a table with 5 million rows and no text columns? Which one on 20,000 rows with many text columns?

**Interview answer:**
> "On a clean numeric table the three libraries often give nearly the same score, so I choose by speed and by how they treat categories. LightGBM and XGBoost are fast on big tables. CatBoost is slower to train but strong with text categories and fast to predict."

---

## 5. Why they are fast, and how the trees grow

### Histograms
To find the best question for a column, the Day 31 tree tries a cut between **every two neighbouring values**: for `fnlwgt` (a weight that the census gives to each row) there are 8,865 values. The three libraries first **cut each column into bins** (about 255 by default), using the quantiles, and only try cuts between bins. Then the gradients `g` and `h` are added up for each bin **once**, and every cut is scored from these small sums. We test how much gain we lose, with the formula of section 2 on round 1 of the log loss:

```python
import numpy as np
from gbm_tools import adult_split

X, y, _, _ = adult_split()
p = y.mean()
g, h = p - y, np.full(len(y), p * (1 - p))               # round 1 of the log loss: the same p for every row


def best_gain(column, cuts, reg_lambda=1.0):
    best = 0.0
    G, H = g.sum(), h.sum()
    for cut in cuts:
        left = column <= cut
        GL, HL = g[left].sum(), h[left].sum()
        GR, HR = G - GL, H - HL
        best = max(best, 0.5 * (GL ** 2 / (HL + reg_lambda) + GR ** 2 / (HR + reg_lambda) - G ** 2 / (H + reg_lambda)))
    return best


print("column            distinct values | best gain, all cuts | best gain, 16 bins | best gain, 255 bins | cuts tested (16 / 255 bins)")
for name in ["age", "hours_per_week", "fnlwgt"]:
    column = X[name].to_numpy(float)
    values = np.unique(column)
    exact_cuts = (values[:-1] + values[1:]) / 2
    cells = []
    for bins in (16, 255):
        edges = np.unique(np.quantile(column, np.linspace(0, 1, bins + 1)[1:-1]))
        cells.append((best_gain(column, edges), len(edges)))
    print(f"{name:16s} {len(values):10d} | {best_gain(column, exact_cuts):19.2f} | {cells[0][0]:18.2f} | {cells[1][0]:19.2f} | {cells[0][1]} / {cells[1][1]}")
```
```output
column            distinct values | best gain, all cuts | best gain, 16 bins | best gain, 255 bins | cuts tested (16 / 255 bins)
age                      71 |              408.55 |             400.38 |              408.55 | 15 / 59
hours_per_week           86 |              287.46 |             285.78 |              285.78 | 7 / 39
fnlwgt                 8865 |                6.09 |               5.23 |                5.90 | 15 / 254
```

- With `age`, the best gain with 255 bins is **the same** as with all cuts, because there are fewer than 255 values. With 16 bins it is 98%.
- With `fnlwgt`, 254 cuts instead of about 8,900 give 97% of the best gain (5.90 against 6.09). For `hours_per_week`, the 255 bins give 99.4% of the gain (285.78 against 287.46). 47% of the rows work exactly 40 hours, so many quantiles are equal to 40 and merge: only 39 cuts remain, with edges at 40 and 42. The best exact cut is 41.5, between them, so the bins miss it.
- **The price is small and the saving is big**: 254 tests instead of 8,865. In `practice.py` you write the binning.

### Three ways to grow a tree
- **Level by level** (XGBoost): all nodes of one level are split before the next level, up to `max_depth`.
- **Leaf by leaf** (LightGBM and `HistGradientBoosting`): always split the leaf with the **best gain**, wherever it is, until `num_leaves` is reached. Trees become **lopsided and deep**, and use the leaves where they help most. They can overfit small data: set `min_child_samples` or `num_leaves` with care.
- **Symmetric** (CatBoost): all nodes of one level ask the **same** question. A tree of depth 6 is 6 questions and 64 leaves. This is a strong limit: less overfitting, and very fast prediction (in section 4, CatBoost predicts fastest).

```python
import warnings
from collections import Counter

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from gbm_tools import adult_split, for_catboost, inner_split, text_columns

warnings.filterwarnings("ignore")
X, y, _, _ = adult_split()
fit, stop = inner_split(len(y))
Xf, yf = X.iloc[fit], y[fit]

xg = xgb.XGBClassifier(n_estimators=40, learning_rate=0.1, enable_categorical=True, random_state=0).fit(Xf, yf)
depth = [max(line.count("\t") for line in tree.splitlines()) for tree in xg.get_booster().get_dump()]
print(f"XGBoost  (level by level, max_depth 6): depth of the 40 trees from {min(depth)} to {max(depth)}")
lg = lgb.LGBMClassifier(n_estimators=40, learning_rate=0.1, random_state=0, verbose=-1).fit(Xf, yf)
nodes = lg.booster_.trees_to_dataframe()
leaves = nodes.groupby("tree_index").split_feature.apply(lambda s: int(s.isna().sum()))
depth = nodes.groupby("tree_index").node_depth.max() - 1        # the root counts as 1: subtract it, to count the questions in a row
print(f"LightGBM (leaf by leaf, num_leaves 31): leaves per tree {leaves.min()} to {leaves.max()}, depth from {depth.min()} to {depth.max()}")
cb = CatBoostClassifier(iterations=40, learning_rate=0.1, random_seed=0, verbose=0, allow_writing_files=False)
cb.fit(for_catboost(Xf), yf, cat_features=text_columns(Xf))
counts = Counter(int(n) for n in cb.get_tree_leaf_counts())
print("CatBoost (symmetric trees, depth 6): number of trees with 8, 32 or 64 leaves:", dict(sorted(counts.items())))
```
```output
XGBoost  (level by level, max_depth 6): depth of the 40 trees from 6 to 6
LightGBM (leaf by leaf, num_leaves 31): leaves per tree 31 to 31, depth from 8 to 20
CatBoost (symmetric trees, depth 6): number of trees with 8, 32 or 64 leaves: {8: 1, 32: 2, 64: 37}
```

In this run, every XGBoost tree has depth 6; every LightGBM tree has exactly 31 leaves, but its depth is between 8 and 20; and the CatBoost trees have 2 to the power of their depth as leaves (nearly all have 64).

**Quick check:** LightGBM has `num_leaves=31` and no `max_depth`. How deep can one tree get? Is that a problem?

**Interview answer:**
> "XGBoost grows trees level by level, LightGBM leaf by leaf, taking the leaf with the best gain, and CatBoost builds symmetric trees. Leaf-wise trees fit the data with fewer leaves, but they can be deep and overfit on small data. All three use histograms to find splits fast."

---

## 6. Missing values and categories: why CatBoost is called "good with categories"

**Missing values.** In our table, 855 rows have no `workclass` and 856 no `occupation`. XGBoost, LightGBM and `HistGradientBoosting` handle an empty value without help: at every question, they try sending the missing rows to the left and to the right, and keep the side with the better gain. CatBoost needs **text** in a categorical column, so `for_catboost` writes `"missing"` there.

**Text categories.** A model needs numbers. The ways:
1. **One-hot** (Day 10): one 0/1 column for each value. Many values means many columns. **Codes as numbers**: `Private` = 3, `State-gov` = 5; a question "code ≤ 3" has no meaning here.
2. **Native** categories (XGBoost, LightGBM, `HistGradientBoosting`): the library looks for the best **group** of values to send to the left.
3. **Target statistics** (CatBoost): replace each value by a number from the **target**: roughly, "how often is the answer 1 for this value?". This is strong, but there is a trap: if a row's own target helps to make its own number, the model sees **the answer in the input** (**target leakage**, Day 21).

**CatBoost's answer: ordered target statistics.** Put the rows in a random order. For each row, use **only the rows before it**:

```text
statistic = ( sum of the targets of earlier rows with the same value  +  weight × prior ) ÷ ( number of such rows  +  weight )
```

The `prior` is a global guess (here 0.5, in practice the mean of the target) and `weight` says how much to trust it. A made-up table of 6 rows:

```python
import pandas as pd

rows = pd.DataFrame({"city": ["A", "A", "B", "A", "B", "A"], "target": [1, 0, 1, 1, 0, 1]})
prior, weight = 0.5, 1.0
before_sum = rows.groupby("city").target.cumsum() - rows.target          # sum of the targets of EARLIER rows of the same city
before_count = rows.groupby("city").cumcount()                           # number of EARLIER rows of the same city
rows["ordered statistic"] = (before_sum + weight * prior) / (before_count + weight)
rows["plain mean (leaks)"] = rows.groupby("city").target.transform("mean")
print(rows.round(3).to_string())
```
```output
  city  target  ordered statistic  plain mean (leaks)
0    A       1              0.500                0.75
1    A       0              0.750                0.75
2    B       1              0.500                0.50
3    A       1              0.500                0.75
4    B       0              0.750                0.50
5    A       1              0.625                0.75
```

Look at row 3 (`A`, target 1): the statistic is 0.5, from rows 0 and 1 only (targets 1 and 0). The plain mean of all `A` rows is 0.75 and **contains the row's own target 1**. With a value that appears once, the plain mean would equal the target itself. CatBoost repeats this with several random orders. The price is **time**: this is most likely the reason for the 27 seconds of section 4.

**How much does it matter?** First, five ways to give the same table to a model:

```python
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder
from gbm_tools import adult_split, text_columns, validation_score

warnings.filterwarnings("ignore")
X, y, X_val, y_val = adult_split()
words = text_columns(X)
codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan).fit(X[words].astype(object))


def as_codes(table):
    table = table.copy()
    table[words] = codes.transform(table[words].astype(object))
    return table.astype(float)


both = pd.get_dummies(pd.concat([X, X_val]).astype({c: object for c in words}), columns=words, dtype=float)
runs = [("XGBoost, one-hot columns", "xgboost", both.iloc[:len(X)], both.iloc[len(X):]),
        ("XGBoost, codes as numbers", "xgboost", as_codes(X), as_codes(X_val)),
        ("XGBoost, enable_categorical", "xgboost", X, X_val),
        ("LightGBM, category type", "lightgbm", X, X_val),
        ("CatBoost, raw text", "catboost", X, X_val)]
print("way to give the categories     validation AUC   log loss   trees")
for name, library, train, valid in runs:
    auc, loss, trees = validation_score(library, train, y, valid, y_val)
    print(f"{name:28s} {auc:12.4f} {loss:10.4f} {trees:7d}")
```
```output
way to give the categories     validation AUC   log loss   trees
XGBoost, one-hot columns           0.9369     0.2627     116
XGBoost, codes as numbers          0.9331     0.2680      89
XGBoost, enable_categorical        0.9307     0.2731      74
LightGBM, category type            0.9337     0.2704      43
CatBoost, raw text                 0.9349     0.2668     340
```

The five scores are **within about 0.006 of each other**, which is the size of the noise of one validation set. On this table the **categories have few values** (at most 41), so no way is clearly the best. XGBoost with one-hot is highest here, and XGBoost with `enable_categorical` is lowest, but we cannot call a winner.

The difference appears when a column has **many** values. We add a column of **3000 groups that have nothing to do with the income** (made up, with a fixed seed), and compare each library with and without it:

```python
import warnings

import numpy as np
import pandas as pd
from gbm_tools import adult_split, validation_score

warnings.filterwarnings("ignore")
X, y, X_val, y_val = adult_split()
ids = np.random.default_rng(0).integers(0, 3000, len(X) + len(X_val))       # made up: 3000 groups, no link to the target
kind = pd.CategoricalDtype(sorted(set(ids[:len(X)])))
with_id, val_id = X.copy(), X_val.copy()
with_id["random_id"] = pd.Series(ids[:len(X)], index=X.index).astype(kind)
val_id["random_id"] = pd.Series(ids[len(X):], index=X_val.index).astype(kind)
print("validation AUC          without the id column | with the id column")
for library in ["xgboost", "lightgbm", "catboost"]:
    before = validation_score(library, X, y, X_val, y_val)[0]
    after = validation_score(library, with_id, y, val_id, y_val)[0]
    print(f"{library:10s} {before:26.4f} | {after:.4f}")
```
```output
validation AUC          without the id column | with the id column
xgboost                        0.9307 | 0.8861
lightgbm                       0.9337 | 0.9337
catboost                       0.9349 | 0.9336
```

- **XGBoost** with native categories **loses 0.045 AUC**. A likely reason (we did not test it): with 3000 groups of 3 or 4 rows each, it can find groups that, by luck, contain mostly "over 50K" rows, and it memorises them.
- **LightGBM** does not change at all. Its defaults for categorical columns ask for a minimum number of rows in a group, which most likely keeps it from using the 3000 small groups (we did not check which setting does it).
- **CatBoost** loses 0.0013: ordered statistics do not let a row's own target decide its own number. This is the answer to "Why is CatBoost good with categories?": it is **safe by design**. XGBoost's native categories need care when a column has thousands of values.

**Quick check:** a categorical column has 5,000 values, and the median value appears 2 times. Which way of encoding is most likely to overfit?

**Interview answer:**
> "CatBoost replaces a category by a target statistic, but computes it only from rows that come earlier in a random order, so a row's own target never leaks into its own feature. That is why it is robust with high-cardinality categories, at the price of slower training."

---

## 7. Feature importance: three numbers for XGBoost

XGBoost reports three kinds of importance for a column: **weight** (how many times it is used in a question), **gain** (the average loss saved by those questions) and **cover** (how many rows pass through them). They answer different questions.

```python
import warnings

import pandas as pd
from gbm_tools import adult_split, fitted_models

warnings.filterwarnings("ignore")
X, y, _, _ = adult_split()
models = fitted_models(X, y, ["xgboost", "lightgbm", "catboost"])


def top(scores, n=5):
    scores = pd.Series(scores).sort_values(ascending=False)
    return [(name, round(float(share), 3)) for name, share in (scores / scores.sum()).head(n).items()]


booster = models["xgboost"].get_booster()
print("XGBoost  'weight' (how often a column is used):", top(booster.get_score(importance_type="weight")))
print("XGBoost  'gain' (loss saved by its questions): ", top(booster.get_score(importance_type="gain")))
print("LightGBM 'gain':                               ", top(dict(zip(X.columns, models["lightgbm"].booster_.feature_importance("gain")))))
print("CatBoost (change of the prediction):           ", top(dict(zip(X.columns, models["catboost"].get_feature_importance()))))
```
```output
XGBoost  'weight' (how often a column is used): [('occupation', 0.172), ('education', 0.118), ('fnlwgt', 0.117), ('age', 0.111), ('hours_per_week', 0.088)]
XGBoost  'gain' (loss saved by its questions):  [('relationship', 0.389), ('capital_gain', 0.128), ('marital_status', 0.093), ('education', 0.078), ('capital_loss', 0.046)]
LightGBM 'gain':                                [('relationship', 0.332), ('capital_gain', 0.181), ('education_num', 0.139), ('age', 0.083), ('occupation', 0.077)]
CatBoost (change of the prediction):            [('capital_gain', 0.156), ('relationship', 0.141), ('age', 0.119), ('hours_per_week', 0.102), ('occupation', 0.1)]
```

![Importance of the columns in XGBoost: weight and gain](plots/importance.png)

- By **weight**, the top column is `occupation`, then `education`, and then **`fnlwgt`** (11.7%). But `fnlwgt` is only a census weight with no meaning for income, and it is not in the top 5 by gain. A column with **many different values** is easy to use in many questions, each for a small gain. The count of questions is **misleading**.
- By **gain**, `relationship` (the family role: husband, wife, own-child, ...) is first, with 39%, then `capital_gain` and `marital_status`. LightGBM's gain and CatBoost's own measure also put `relationship` and `capital_gain` in their top two.
- These numbers show **where the loss was saved inside the trees**. They are a hint, not a cause: `relationship` and `marital_status` overlap a lot (nearly every `Husband` or `Wife` is `Married-civ-spouse`). For a more reliable number, use **permutation importance** (Day 29), and for one row, SHAP (Day 41).

**Quick check:** your top column by `weight` is a customer ID with 10,000 different values. What do you suspect?

**Interview answer:**
> "XGBoost gives weight, gain and cover importance. Weight counts how often a column is used, so columns with many distinct values look important. Gain is better, but all of them are only a hint, so I check with permutation importance."

---

## 8. The improve ladder, and the five parameters

We use XGBoost and 5-fold CV (AUC), with the same folds as before. V2 fits on all rows of the fitting folds. For V3 and later, 20% of those rows watch the early stopping, so they fit on a little less.

```python
import warnings

import numpy as np
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score
from gbm_tools import FOLDS, adult_split, inner_split

warnings.filterwarnings("ignore")
X, y, X_val, y_val = adult_split()
base = dict(enable_categorical=True, random_state=0)
steps = [
    ("V2 defaults: 100 trees, rate 0.3, depth 6", dict(), False),
    ("V3 rate 0.1, early stopping", dict(learning_rate=0.1), True),
    ("V4 + max_depth 3", dict(learning_rate=0.1, max_depth=3), True),
    ("V5 + subsample 0.8, colsample_bytree 0.8", dict(learning_rate=0.1, max_depth=3, subsample=0.8, colsample_bytree=0.8), True),
    ("V6 + reg_lambda 10", dict(learning_rate=0.1, max_depth=3, subsample=0.8, colsample_bytree=0.8, reg_lambda=10), True),
]


def fit(rows, stopping, options):
    if not stopping:
        return xgb.XGBClassifier(**base, **options).fit(X.iloc[rows], y[rows])
    a, b = inner_split(len(rows))                                   # 80% fit, 20% watch
    model = xgb.XGBClassifier(n_estimators=1000, early_stopping_rounds=50, **base, **options)
    return model.fit(X.iloc[rows[a]], y[rows[a]], eval_set=[(X.iloc[rows[b]], y[rows[b]])], verbose=False)


print(f"V1 always 'at most 50K': CV AUC 0.5000 | accuracy {(y == 0).mean():.4f}")
print("version                                      CV AUC (5 folds)    validation AUC   validation log loss")
for name, options, stopping in steps:
    scores = [roc_auc_score(y[s], fit(f, stopping, options).predict_proba(X.iloc[s])[:, 1]) for f, s in FOLDS.split(X, y)]
    p = fit(np.arange(len(y)), stopping, options).predict_proba(X_val)[:, 1]
    print(f"{name:42s} {np.mean(scores):.4f} ± {np.std(scores):.4f}     {roc_auc_score(y_val, p):.4f}           {log_loss(y_val, p):.4f}")
```
```output
V1 always 'at most 50K': CV AUC 0.5000 | accuracy 0.7611
version                                      CV AUC (5 folds)    validation AUC   validation log loss
V2 defaults: 100 trees, rate 0.3, depth 6  0.9034 ± 0.0048     0.9266           0.2841
V3 rate 0.1, early stopping                0.9103 ± 0.0035     0.9307           0.2731
V4 + max_depth 3                           0.9120 ± 0.0026     0.9326           0.2709
V5 + subsample 0.8, colsample_bytree 0.8   0.9107 ± 0.0025     0.9310           0.2713
V6 + reg_lambda 10                         0.9104 ± 0.0030     0.9311           0.2727
```

What the ladder says:
- **V3 is the big step**: a smaller rate (0.1) and early stopping lift the CV AUC from 0.9034 to 0.9103. **V4** (depth 3 instead of 6) adds 0.0017, which is less than the fold spread (0.0025 to 0.0035): a small gain at best, but also a smaller model.
- **V5 and V6 did not help**: subsample, column sampling and a stronger `reg_lambda` leave the CV AUC at 0.9107 and 0.9104, slightly below V4 and within noise. On 10,000 rows and 14 columns, there is little overfit to cure. They matter more with many columns or noisy labels.
- V3 to V6 are **within 0.002**. We stop here: a long search is Day 41 (Optuna).

**The five parameters to know** (the answer to "Done when"):

| Parameter (XGBoost; LightGBM name) | What it does | A usual range |
|---|---|---|
| `learning_rate` (`learning_rate`) | the part of each tree that is kept | 0.01 to 0.3. Small, and let early stopping find the trees |
| `n_estimators` with early stopping (`n_estimators`) | how many trees | set big (1000) and stop early |
| `max_depth` (`num_leaves`) | the size of each tree: depth, or number of leaves | depth 3 to 8; leaves 15 to 63 |
| `subsample` and `colsample_bytree` (`bagging_fraction`, `feature_fraction`) | the share of rows and of columns for each tree | 0.5 to 1 |
| `reg_lambda` (`reg_lambda`), and `min_child_weight` (`min_child_samples`) | the penalty on leaf values; the least `H` (or rows) in a leaf | `reg_lambda` 1 to 10 |

**Quick check:** your model has a very low training loss and a high validation loss. Name three parameters that you move, and the direction.

**Interview answer:**
> "The five I tune first are the learning rate, the number of trees with early stopping, the tree size (max depth or num leaves), the row and column sampling, and the L2 penalty reg_lambda. I start with a small rate and let early stopping choose the trees."

---

## 9. Error analysis

We take V4 and look at the validation rows (threshold 0.5).

```python
import warnings

from sklearn.metrics import confusion_matrix
import xgboost as xgb
from gbm_tools import adult_split, inner_split

warnings.filterwarnings("ignore")
X, y, X_val, y_val = adult_split()
a, b = inner_split(len(y))
model = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.1, max_depth=3, early_stopping_rounds=50, enable_categorical=True, random_state=0)
model.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], verbose=False)
p = model.predict_proba(X_val)[:, 1]
wrong = (p > 0.5) != y_val
tn, fp, fn, tp = confusion_matrix(y_val, p > 0.5).ravel()
print(f"validation rows: {tn} correct 'at most 50K', {fp} false alarms, {fn} missed 'over 50K', {tp} found | accuracy {1 - wrong.mean():.4f}")
print(f"precision {tp / (tp + fp):.3f}, recall {tp / (tp + fn):.3f} for 'over 50K'")
missing = X_val["occupation"].isna().to_numpy()
print(f"rows with no occupation: {missing.sum()}, error rate {wrong[missing].mean():.3f} (others {wrong[~missing].mean():.3f}); "
      f"share over 50K {y_val[missing].mean():.3f} (others {y_val[~missing].mean():.3f})")
```
```output
validation rows: 1614 correct 'at most 50K', 95 false alarms, 186 missed 'over 50K', 354 found | accuracy 0.8751
precision 0.788, recall 0.656 for 'over 50K'
rows with no occupation: 130, error rate 0.085 (others 0.127); share over 50K 0.115 (others 0.248)
```

- **186 missed** "over 50K" against **95 false alarms**: the recall of the positive class is only 0.656. The threshold 0.5 is not sacred (Day 22): if missing a high earner costs more than a false alarm, lower it.
- The 130 rows with **no occupation** have a *lower* error rate (8.5%), but mainly because they are mostly "at most 50K" (11.5% positive). The missing value is **itself a signal**, which a tree can use. This is one more reason not to delete such rows.

**Quick check:** the error rate is lower for the rows with a missing occupation. Is the model better for these people?

**Interview answer:**
> "After the score I read the errors by group. A lower error rate in a group can come from a different class balance, not from a better model. I also check the threshold, because recall at 0.5 can be too low for the cost of a miss."

---

## 10. Libraries and day summary

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `xgboost.XGBClassifier` / `XGBRegressor` | level-wise boosting with penalties | a strong first choice on tables | `early_stopping_rounds` needs an `eval_set`; `enable_categorical=True` needs the pandas `category` type |
| `lightgbm.LGBMClassifier` | leaf-wise boosting, very fast | big tables | `num_leaves` too big overfits small data; set `verbose=-1` |
| `catboost.CatBoostClassifier` | symmetric trees, ordered statistics | many text categories, small data | slow with text columns; no `NaN` in them; set `allow_writing_files=False` to stop it writing a folder |
| `HistGradientBoostingClassifier` | fast boosting inside scikit-learn | you want no extra install | early stopping is automatic only above 10,000 rows (`"auto"`) |

**Remember:** a second derivative gives the leaf `−G ÷ (H + λ)` · gain = ½[…] − γ (XGBoost prints it without the ½) · histograms make the split search fast · level-wise, leaf-wise, symmetric · CatBoost's ordered statistics avoid leakage · weight importance misleads · small rate and early stopping first.

**Done when:** you can compute a leaf value and a split gain by hand (section 2), name the five parameters of section 8 and say what each does, and explain aloud why CatBoost copes with a column of 3000 groups.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
