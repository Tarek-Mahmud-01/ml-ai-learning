# Day 31 — Gradient boosting: each tree fixes the mistakes of the last

[← Day page](README.md)

On Day 29 you built many deep trees **at the same time** and averaged them. On Day 30 you built weak trees **one after another**, and each one gave more weight to the rows that the last one got wrong. Today the trees are also built one after another, but each new tree learns **the mistakes themselves**: how far the model is still from the truth on each row. We find out why this is called **gradient** boosting, build it from scratch, and watch it overfit when we give it too many trees.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [boost_tools.py](boost_tools.py): it holds the data split and the same code that you read in section 4.
**Datasets:** diabetes (a number to predict, the same 309 / 66 / 67 split as Day 1) and spambase (spam or not, as on Day 26). **The test rows are not used today.**

---

## 1. The idea: fix the mistakes, a little at a time

**A story.** You play golf. The first shot lands 60 m short of the hole. You do not start again: your next shot **starts where the ball lies**, and you aim only at the **remaining distance**. Each shot is a small correction of the last.

**Definition:** **gradient boosting** builds a model as a **sum of small trees**. It starts with one simple answer. Then, round after round, a new small tree is trained to predict **what is still wrong**, and a small part of its answer is added to the model.

| Step | What it means | Who does it | How |
|---|---|---|---|
| 0. Start | the same answer for every row: the mean of `y` | the code, once | `y.mean()` |
| 1. Mistakes | for each training row: truth minus the current answer (the **residual**) | every round | `y - F` |
| 2. A weak tree | a **small** tree (depth 1 to 5) learns to predict the residuals from the columns | `DecisionTreeRegressor` | `fit(X, residual)` |
| 3. Add a small part | the tree's answer, times a small number, is added to the model | every round | `F = F + ν × tree(X)` |
| 4. Repeat | steps 1 to 3 again, `M` times. To predict, add the start and all the trees | `predict` | one sum |

```text
F_m(x) = F_(m−1)(x) + ν · h_m(x)
```

`F_m` is the model after `m` trees. `h_m` is the `m`-th tree. `ν` (the Greek letter nu, scikit-learn: `learning_rate`) is a number from 0 to 1, often 0.01 to 0.3: the **part of each tree that we keep**. A small `ν` means small steps.

| | Random forest (Day 29) | AdaBoost (Day 30) | Gradient boosting (today) |
|---|---|---|---|
| order | all trees independent | one after another | one after another |
| what the next tree learns | nothing from the others | the same target, with **row weights** raised on mistakes | the **residuals** (the mistakes) |
| tree size | deep | stumps (one question) | shallow: depth 3 is common |
| how they are combined | average | weighted vote | **sum** |

**When it is a good choice:** a table with many rows and non-linear patterns. **A bad choice:** very noisy labels, because later trees try to learn the noise as if it were a mistake of the model (section 6).

**Quick check:** after 5 rounds, the model has added 5 trees to the start. What does each new tree try to predict?

**Interview answer:**
> "Gradient boosting builds a sum of small trees one after another. Each new tree is trained on the residuals, the errors of the model so far, and a small part of its output, the learning rate, is added to the model."

---

## 2. By hand: six rows, one question per tree

These are **tiny practice numbers**: six students, the hours they studied, and a test score.

| Student | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| hours (x) | 1 | 2 | 3 | 4 | 5 | 6 |
| score (y) | 2 | 4 | 5 | 9 | 10 | 6 |

We use `ν = 0.5` and **stumps**: trees with one question. A stump picks the cut of `x` that leaves the smallest **squared error** (the sum of the squared distances to the mean of each side, as in Day 27), and answers the **mean residual** of each side.

**Round 0 (start).** `F0` = mean of y = 36 ÷ 6 = **6**. The residuals `y − 6` are **−4, −2, −1, 3, 4, 0**.

**Round 1.** There are five possible cuts. The squared error of each, for the residuals above:

| Cut | hours ≤ 1.5 | ≤ 2.5 | ≤ 3.5 | ≤ 4.5 | ≤ 5.5 |
|---|---|---|---|---|---|
| squared error | 26.8 | 19.0 | **13.33** | 34.0 | 46.0 |

The cut at 3.5 wins. Left side (hours 1, 2, 3): mean residual (−4 − 2 − 1) ÷ 3 = **−2.333**. Right side (hours 4, 5, 6): (3 + 4 + 0) ÷ 3 = **+2.333**. We add `ν = 0.5` times these: **−1.167** and **+1.167**. So `F1` = 6 − 1.167 = **4.833** for students 1 to 3 and 6 + 1.167 = **7.167** for students 4 to 6.

**Round 2.** The residuals are now `y − F1`: 2 − 4.833 = −2.833, 4 − 4.833 = −0.833, 5 − 4.833 = 0.167, 9 − 7.167 = 1.833, 10 − 7.167 = 2.833, 6 − 7.167 = −1.167. These are **new** numbers: the tree must learn what is still missing. The code does the same steps and prints three rounds:

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

hours = np.array([1, 2, 3, 4, 5, 6.0]).reshape(-1, 1)
score = np.array([2, 4, 5, 9, 10, 6.0])
nu = 0.5
F = np.full(6, score.mean())
print("start: F =", F[0], "| RMSE", round(np.sqrt(np.mean((score - F) ** 2)), 3))
for m in (1, 2, 3):
    residual = score - F
    stump = DecisionTreeRegressor(max_depth=1).fit(hours, residual)
    cut = stump.tree_.threshold[0]
    left, right = stump.tree_.value[1, 0, 0], stump.tree_.value[2, 0, 0]
    F = F + nu * stump.predict(hours)
    print(f"round {m}: residuals {residual.round(3).tolist()}")
    print(f"         question hours <= {cut}: left {left:.3f}, right {right:.3f}")
    print(f"         F = {F.round(3).tolist()} | RMSE {np.sqrt(np.mean((score - F) ** 2)):.3f}")
```
```output
start: F = 6.0 | RMSE 2.769
round 1: residuals [-4.0, -2.0, -1.0, 3.0, 4.0, 0.0]
         question hours <= 3.5: left -2.333, right 2.333
         F = [4.833, 4.833, 4.833, 7.167, 7.167, 7.167] | RMSE 1.893
round 2: residuals [-2.833, -0.833, 0.167, 1.833, 2.833, -1.167]
         question hours <= 2.5: left -1.833, right 0.917
         F = [3.917, 3.917, 5.292, 7.625, 7.625, 7.625] | RMSE 1.524
round 3: residuals [-1.917, 0.083, -0.292, 1.375, 2.375, -1.625]
         question hours <= 1.5: left -1.917, right 0.383
         F = [2.958, 4.108, 5.483, 7.817, 7.817, 7.817] | RMSE 1.331
```

The **RMSE** (Day 12: the typical size of an error) falls with every round: 2.769, 1.893, 1.524, 1.331. In round 2 the tree cuts at 2.5, in round 3 at 1.5: **a different question each time**, because each round looks at different residuals. After three rounds, the model answers 4 different numbers (the last three students share one), and it is a **staircase** with 4 steps.

**When it is a bad idea:** nothing here is a rule that always holds. With `ν = 0.5` the first round already moves half of the way. A very large `ν` makes each tree decide too much (section 5).

**Quick check:** in round 2 the tree learns the numbers −2.833, −0.833, ... and not the first residuals −4, −2, .... Why?

**Interview answer:**
> "Each round I subtract the current prediction from the truth. A small tree is fitted to that difference, and I add a fraction of its prediction, so the next residuals are smaller."

---

## 3. Why "gradient"? The residual is a slope

**New maths today: the slope of the loss.** From Day 5 you know the **derivative**: how fast a number changes when another number changes a little. A **loss** `L(y, F)` says how bad the answer `F` is for the true value `y`. Its derivative with respect to `F` tells **which way to move `F`** to lower the loss.

For squared error, `L = ½ (y − F)²` (the ½ only makes the result tidy). Its slope is:

```text
dL/dF = −(y − F)        so      −dL/dF = y − F = the residual
```

On Day 6 gradient descent moved **weights** against the slope of the loss. Here the "weights" are the **answers `F(xᵢ)`** for every training row. Moving each answer against the slope means adding the residual. But a new row has no residual, so we cannot just edit its answer. We **fit a tree** to the negative slopes, and the tree carries the correction to new rows. That is why boosting is called **gradient descent in function space**: each step moves a function, not a list of weights.

This works for **any loss that has a slope**. Only the numbers that the tree learns change:

| Loss | `L(y, F)` | the tree learns `−dL/dF` | Remark |
|---|---|---|---|
| squared error | `½(y − F)²` | `y − F` | the usual choice; big errors count a lot |
| absolute error | `|y − F|` | `+1` or `−1` (the sign of `y − F`) | robust to outliers |
| log loss, two classes (Day 18) | `−[y ln p + (1−y) ln(1−p)]`, `p = 1 ÷ (1 + e^(−F))` | `y − p` | for classification; `F` is a log-odds score |

We can check each slope with a number. The **central difference** `(L(F+ε) − L(F−ε)) ÷ 2ε` is a very small step on both sides of `F`.

```python
import numpy as np

def slope(loss, F, eps=1e-6):
    return (loss(F + eps) - loss(F - eps)) / (2 * eps)

y, F = 7.0, 4.0
print("squared error:  minus the slope", round(-slope(lambda f: 0.5 * (y - f) ** 2, F), 4), "| formula y - F =", y - F)
print("absolute error: minus the slope", round(-slope(lambda f: abs(y - f), F), 4), "| formula sign(y - F) =", np.sign(y - F))

y, F = 1.0, 0.5                                   # a spam e-mail, current log-odds 0.5
p = 1 / (1 + np.exp(-F))
log_loss = lambda f: -(y * np.log(1 / (1 + np.exp(-f))) + (1 - y) * np.log(1 - 1 / (1 + np.exp(-f))))
print("log loss:       minus the slope", round(-slope(log_loss, F), 4), "| formula y - p =", round(y - p, 4))
```
```output
squared error:  minus the slope 3.0 | formula y - F = 3.0
absolute error: minus the slope 1.0 | formula sign(y - F) = 1.0
log loss:       minus the slope 0.3775 | formula y - p = 0.3775
```

**Quick check:** a spam e-mail (`y = 1`) has the log-odds score `F = 0`, so `p = 0.5`. What does the next tree try to learn for this row?

**Interview answer:**
> "It is gradient descent in function space. For squared error, the negative gradient of the loss with respect to the prediction is the residual, so a tree fitted to the residuals moves the predictions downhill. Other losses give other targets."

---

## 4. From scratch, then scikit-learn

The whole algorithm is a loop. The weak learner is `DecisionTreeRegressor(max_depth=3)` (you built a tree yourself on Day 28):

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor


class MyGradientBoosting:
    """Gradient boosting for the squared error: every tree fits the residuals of the sum so far."""

    def __init__(self, n_trees=100, learning_rate=0.1, max_depth=3, seed=0):
        self.n_trees, self.learning_rate, self.max_depth, self.seed = n_trees, learning_rate, max_depth, seed

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)            # ONE random stream for all trees (it breaks ties)
        self.start = y.mean()                             # F0: the best single number for squared error
        F = np.full(len(y), self.start)
        self.trees = []
        for _ in range(self.n_trees):
            residual = y - F                              # the negative gradient (section 3)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, random_state=rng).fit(X, residual)
            F = F + self.learning_rate * tree.predict(X)
            self.trees.append(tree)
        return self

    def staged_predict(self, X):
        """Yield the prediction after 1 tree, after 2 trees, and so on."""
        F = np.full(len(X), self.start)
        for tree in self.trees:
            F = F + self.learning_rate * tree.predict(X)
            yield F.copy()

    def predict(self, X):
        F = np.full(len(X), self.start)
        for tree in self.trees:
            F = F + self.learning_rate * tree.predict(X)
        return F
```

Fitting is **ten lines**. The first trick is `staged_predict`: it gives the answer after every tree, so one fit shows the whole curve of section 5. The second is `random_state=rng`: when two questions give the **same** gain, a tree chooses with a random order of the columns. scikit-learn gives all trees of one boosting model **one shared random stream**. We copy this, so that the two programs make the same choices. The code is saved in `boost_tools.py`.

Now we compare. The data: 442 diabetes patients, 10 numbers each (age, body mass `bmi`, blood pressure `bp`, six blood tests `s1` to `s6`, `sex`), and the target: how much the illness has progressed after a year. We predict this number. The split is the Day 1 split (309 training rows).

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from boost_tools import MyGradientBoosting, diabetes_split, rmse

X, y, X_val, y_val, _ = diabetes_split()
print(f"{len(y)} training rows, {len(y_val)} validation rows, {X.shape[1]} columns")
print(f"always the mean of the training rows: validation RMSE {rmse(y_val, np.full(len(y_val), y.mean())):.2f}")
print("trees  rate | mine: train, validation | sklearn: train, validation | same answers")
for n_trees, rate in [(10, 0.1), (100, 0.1), (300, 0.1), (100, 1.0)]:
    mine = MyGradientBoosting(n_trees, rate, max_depth=3).fit(X, y)
    theirs = GradientBoostingRegressor(n_estimators=n_trees, learning_rate=rate, max_depth=3,
                                       criterion="squared_error", random_state=0).fit(X, y)
    same = np.allclose(mine.predict(X_val), theirs.predict(X_val), atol=1e-8)
    print(f"{n_trees:5d} {rate:5.1f} | {rmse(y, mine.predict(X)):6.2f}, {rmse(y_val, mine.predict(X_val)):6.2f} | "
          f"{rmse(y, theirs.predict(X)):8.2f}, {rmse(y_val, theirs.predict(X_val)):6.2f} | {same}")
spread = [rmse(y_val, GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, criterion="squared_error",
                                                random_state=seed).fit(X, y).predict(X_val)) for seed in range(5)]
print(f"scikit-learn, 100 trees, random_state 0 to 4: validation RMSE from {min(spread):.2f} to {max(spread):.2f}")
```
```output
309 training rows, 66 validation rows, 10 columns
always the mean of the training rows: validation RMSE 75.30
trees  rate | mine: train, validation | sklearn: train, validation | same answers
   10   0.1 |  55.06,  56.14 |    55.06,  56.14 | True
  100   0.1 |  29.94,  51.83 |    29.94,  51.83 | True
  300   0.1 |  13.01,  54.39 |    13.01,  54.39 | True
  100   1.0 |   0.58,  69.52 |     0.58,  69.52 | True
scikit-learn, 100 trees, random_state 0 to 4: validation RMSE from 51.43 to 51.97
```

My model and scikit-learn's model give **the same answers** (to 8 decimals). The map for today asks for "RMSE within 3%": we are much closer than that. (`criterion="squared_error"` is a choice for this check: the scikit-learn default, `friedman_mse`, scores the cuts a little differently.) The last line shows that even scikit-learn does not give one fixed number: only the tie-breaking changes, and the RMSE moves by a fraction of a point.

**Look at the rows of the table.** With `ν = 0.1` the training error keeps falling (55 → 30 → 13), but the validation error falls and then **rises**: 56.1, 51.8, 54.4. With `ν = 1` and 100 trees, the training RMSE is 0.58, **almost zero**, and the validation RMSE is 69.5, close to the 75.3 of "always the mean". That is overfitting: the model has learned the training rows by heart.

**Quick check:** which line of `fit` is "the negative gradient", and which line is "take a small step"?

**Interview answer:**
> "I start from the mean. In a loop I compute the residuals, fit a depth-3 tree to them, and add the tree times the learning rate to the running prediction. My version gives the same answers as scikit-learn's GradientBoostingRegressor."

---

## 5. Measure: the error against the number of trees

How many trees? We use **5-fold cross-validation (CV)** on the training rows (Day 26) and `staged_predict`, so one fit of each fold gives the error after 1, 2, 3, ... trees. We try four learning rates.

```python
import numpy as np
from sklearn.model_selection import KFold
from boost_tools import MyGradientBoosting, diabetes_split, rmse

X, y, X_val, y_val, _ = diabetes_split()
cv = KFold(5, shuffle=True, random_state=42)
print("rate  trees allowed | best number of trees | CV RMSE there | CV RMSE at the end | validation RMSE there")
for rate, allowed in [(1.0, 200), (0.3, 200), (0.1, 300), (0.03, 600)]:
    folds = []
    for fit_rows, score_rows in cv.split(X):
        model = MyGradientBoosting(allowed, rate).fit(X[fit_rows], y[fit_rows])
        folds.append([rmse(y[score_rows], p) for p in model.staged_predict(X[score_rows])])
    curve = np.mean(folds, axis=0)                          # the CV RMSE after 1, 2, 3, ... trees
    best = int(np.argmin(curve))
    val = [rmse(y_val, p) for p in MyGradientBoosting(allowed, rate).fit(X, y).staged_predict(X_val)]
    print(f"{rate:4.2f}  {allowed:10d}   {best + 1:15d}   {curve[best]:12.2f}  {curve[-1]:17.2f}   {val[best]:19.2f}")
```
```output
rate  trees allowed | best number of trees | CV RMSE there | CV RMSE at the end | validation RMSE there
1.00         200                 1          64.73              79.49                 52.65
0.30         200                 8          58.44              67.42                 49.70
0.10         300                30          58.20              65.44                 52.58
0.03         600                90          58.17              62.89                 51.51
```

![CV error against the number of trees for four learning rates](plots/cv_curves.png)

| What the table and picture show | |
|---|---|
| the curves **fall, then rise** (for `ν = 1` only the rise is left, see the next row) | the first trees learn the real pattern. The later trees only learn noise. That is the overfit point the map asks about |
| `ν = 1` is best after **one** tree | one depth-3 tree, equal to the single tree. Every tree after it makes the model worse |
| a smaller `ν` needs **more trees** | the best number is 8, 30 and 90 for `ν` = 0.3, 0.1 and 0.03. The product `ν × trees` stays between 2.4 and 3 |
| a smaller `ν` gives a **flatter, safer bottom** | at the end of its run, the `ν = 0.03` model is at 62.9, the `ν = 0.1` model at 65.4, the `ν = 1` model at 79.5 |
| the best CV scores are alike | 58.4, 58.2 and 58.2 for `ν` ≤ 0.3. A small `ν` does not make the best score better, it makes it **easier to find** |

**Shrinkage** is the name of this idea: a small `ν` shrinks each tree's contribution, so no single tree decides much, and many small steps are more careful than a few big ones. The price is **time**: more trees to fit and to keep.

**A fair warning:** the CV score at the best number of trees is a little **too hopeful**, because we picked the number by looking at the same folds (Day 26). The validation rows give a second look. Here they are lower than the CV scores (about 50 to 53 against about 58), so this set of 66 rows is an easier draw. Even "always the mean" and linear regression score about 1 to 8 points lower on them than in CV (section 7). With only 66 rows, one row changes the RMSE by a lot, so they are rough.

### On a curve you can see it
Here is the same effect on data where we **know the truth**. These 60 points are **made for practice**: a sine curve plus random noise (standard deviation 0.25). The code fits boosting with `ν = 0.3` and depth-2 trees, and measures the RMSE to the 60 noisy points and to the true curve.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 2 * np.pi, 60)).reshape(-1, 1)
y = np.sin(x[:, 0]) + rng.normal(0, 0.25, 60)             # a sine curve plus noise of std 0.25 (made for practice)
grid = np.linspace(0, 2 * np.pi, 400).reshape(-1, 1)       # where we know the true curve
print("trees | RMSE to the 60 noisy points | RMSE to the true curve")
for n in [0, 1, 3, 10, 50, 200, 1000]:
    if n == 0:
        at_points, on_grid = np.full(60, y.mean()), np.full(400, y.mean())
    else:
        m = GradientBoostingRegressor(n_estimators=n, learning_rate=0.3, max_depth=2, criterion="squared_error",
                                      random_state=0).fit(x, y)
        at_points, on_grid = m.predict(x), m.predict(grid)
    print(f"{n:5d} | {np.sqrt(np.mean((y - at_points) ** 2)):27.3f} | {np.sqrt(np.mean((np.sin(grid[:, 0]) - on_grid) ** 2)):.3f}")
```
```output
trees | RMSE to the 60 noisy points | RMSE to the true curve
    0 |                       0.777 | 0.708
    1 |                       0.593 | 0.514
    3 |                       0.383 | 0.302
   10 |                       0.202 | 0.130
   50 |                       0.095 | 0.189
  200 |                       0.008 | 0.246
 1000 |                       0.000 | 0.251
```

![Boosting on a noisy sine curve after 1, 3, 10 and 200 trees](plots/rounds.png)

The error to the noisy points keeps falling, to **almost zero** (0.008 after 200 trees, much less than the noise of 0.25). The error to the **true curve** is lowest after about 10 trees (0.130) and then rises to 0.246, which is about the size of the noise: the model has learned the noise. The picture shows a staircase after 1 and 3 trees, a good curve after 10, and a wiggly line through every dot after 200.

**Quick check:** you lower `ν` from 0.1 to 0.01 and keep 30 trees. Will the model be better or worse? Why?

**Interview answer:**
> "The learning rate and the number of trees work together: a smaller rate needs more trees. I use a small rate, plot the validation error against the number of trees, and stop where it is lowest. Too many trees overfit."

---

## 6. Early stopping, and a random part of the rows

### Early stopping
Choosing the number of trees by hand is slow. **Early stopping** does it while fitting: keep a part of the training rows aside, and **stop when their error has not improved for a number of rounds** (the **patience**). In scikit-learn this is `n_iter_no_change` (the patience) and `validation_fraction` (the part kept aside, taken from the **training** rows).

```python
from sklearn.ensemble import GradientBoostingRegressor
from boost_tools import diabetes_split, rmse

X, y, X_val, y_val, _ = diabetes_split()
print("random_state | trees used (of 1000 allowed) | validation RMSE")
for seed in range(5):
    model = GradientBoostingRegressor(n_estimators=1000, learning_rate=0.1, max_depth=3, criterion="squared_error",
                                      n_iter_no_change=10, validation_fraction=0.2, random_state=seed).fit(X, y)
    print(f"{seed:12d} | {model.n_estimators_:28d} | {rmse(y_val, model.predict(X_val)):.2f}")
```
```output
random_state | trees used (of 1000 allowed) | validation RMSE
           0 |                           44 | 51.28
           1 |                           22 | 53.80
           2 |                           31 | 51.07
           3 |                           31 | 50.40
           4 |                           38 | 52.06
```

The model stops **long before** 1000 trees. But the number it picks **changes with the random choice** of the rows kept aside. With 309 rows, the part kept aside has only 62 rows, so its error is noisy, and so is the stopping point. Early stopping is more stable with more data. You write the stopping rule yourself in `practice.py`. XGBoost and LightGBM have the same idea (Day 32).

### Subsample: a random part of the rows for each tree
**Stochastic gradient boosting** trains each tree on a **random part of the rows**, for example 80% (`subsample=0.8`), **drawn without replacement** (a forest uses a bootstrap with replacement). Why: the trees become a little different from each other, and each tree is faster. It is a mild form of the forest's idea inside boosting.

**Noisy labels.** Because every tree tries to explain the residuals, noise in `y` is learned if the trees are too many or too deep. Subsampling, a small `ν`, shallow trees and early stopping all reduce this. The `dataset_practice.md` file tests it with noise that we add.

**Quick check:** early stopping uses a part of the training rows kept aside. Why not use the test rows?

**Interview answer:**
> "Early stopping watches the error on rows kept out of fitting and stops when it has not improved for a number of rounds. Subsampling gives each tree a random part of the rows, which makes the trees less alike and reduces overfitting."

---

## 7. The improve ladder

The five-fold CV score is the rule for choosing. The validation rows are the second look. All rows use the same folds (`KFold(5, shuffle=True, random_state=42)`).

```python
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.tree import DecisionTreeRegressor
from boost_tools import diabetes_split, rmse

X, y, X_val, y_val, _ = diabetes_split()
cv = KFold(5, shuffle=True, random_state=42)


def boost(**options):
    return GradientBoostingRegressor(criterion="squared_error", random_state=0, **options)


ladder = [
    ("V1 always the mean", DummyRegressor()),
    ("V2 one tree, depth 3", DecisionTreeRegressor(max_depth=3, random_state=0)),
    ("V3 boosting, rate 1, 100 trees", boost(learning_rate=1.0, n_estimators=100)),
    ("V4 rate 0.1, 100 trees", boost(learning_rate=0.1, n_estimators=100)),
    ("V5 rate 0.1, 30 trees (best of section 5)", boost(learning_rate=0.1, n_estimators=30)),
    ("V6 + subsample 0.8", boost(learning_rate=0.1, n_estimators=30, subsample=0.8)),
    ("V7 early stopping, subsample 0.8", boost(learning_rate=0.1, n_estimators=1000, subsample=0.8,
                                              n_iter_no_change=10, validation_fraction=0.2)),
    ("for comparison: linear regression", LinearRegression()),
    ("for comparison: depth-1 trees, 120 trees", boost(learning_rate=0.1, n_estimators=120, max_depth=1)),
]
print("version                                       CV RMSE (5 folds)   validation RMSE")
for name, model in ladder:
    scores = -cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    model.fit(X, y)
    print(f"{name:44s}  {scores.mean():6.2f} ± {scores.std():4.2f}      {rmse(y_val, model.predict(X_val)):6.2f}")
```
```output
version                                       CV RMSE (5 folds)   validation RMSE
V1 always the mean                             76.44 ± 4.28       75.30
V2 one tree, depth 3                           64.73 ± 5.34       52.65
V3 boosting, rate 1, 100 trees                 79.47 ± 6.29       69.52
V4 rate 0.1, 100 trees                         61.26 ± 5.05       51.83
V5 rate 0.1, 30 trees (best of section 5)      58.20 ± 5.74       52.58
V6 + subsample 0.8                             58.02 ± 5.17       51.19
V7 early stopping, subsample 0.8               59.65 ± 4.90       49.80
for comparison: linear regression              56.23 ± 6.30       48.53
for comparison: depth-1 trees, 120 trees       56.71 ± 6.65       49.35
```

What the ladder says, with the numbers above:
- **V3 is worse than V1**: a boosting model with a large rate and 100 trees memorises the training rows, and its CV error is **worse than always predicting the mean**.
- **V4 and V5**: the small rate with the right number of trees gives the first good model. Going from 100 to 30 trees lowers the CV RMSE from 61.3 to 58.2, as the curve of section 5 predicted.
- **V6**: subsample 0.8 changes the CV RMSE by less than 0.2 points, far inside the spread between folds (about 5 points). On this small data, **we cannot say** that it helps.
- **V7**: early stopping gives a CV score a little worse than V5, but V5's number is "hopeful" (section 5: we chose 30 trees by looking at these folds), while V7 lets the procedure choose inside each fold. So V7 is the **fairer** number.
- **The honest result:** a plain **linear regression** does as well as the best boosting model, or a little better (CV 56.2 against 58.0 for V6; the gap is inside the fold spread), and the depth-1 trees, which can only add up one-column effects, come close to it (56.7). On this small, noisy table the pattern seems to be mostly a sum of one-column effects, so there is little for deep trees to find. **Boosting is not better everywhere**. You see a table where it wins in section 8 and in `dataset_practice.md`.

**Quick check:** V3 has a lower training error than V5, and a worse CV error. What is this called?

**Interview answer:**
> "I start with a baseline, then a simple linear model, then boosting with a small learning rate. I choose the number of trees with cross-validation or early stopping, and I compare with the baseline and the linear model, because boosting does not always win."

---

## 8. Classification: the same loop with the log loss

For two classes, the model adds up a **log-odds score** `F` (Day 17), and `p = 1 ÷ (1 + e^(−F))` is the probability of class 1 (**spam = 1**, the positive class). The loop is the same as before, with two changes.

1. **The start** is the log-odds of the class share: if 40% of the rows are spam, `F0 = ln(0.4 ÷ 0.6) = −0.405`.
2. **The residual** is `y − p` (section 3). A spam e-mail with `p = 0.4` has residual +0.6, and a real one has −0.4.

There is a third change, and it matters. The **tree** answers with the **mean residual** in each leaf. But the residual is on the probability scale, while `F` is on the **log-odds** scale, so the step is too small. The better step divides the slope by the **curvature** of the loss. The curvature is the **second derivative**: how fast the slope itself changes. For the log loss it is `p(1 − p)`. A step like this is called a **Newton step**. Day 32 teaches the second derivative (the Hessian) in full, and XGBoost uses it. Here is a tiny check with made-up numbers: one leaf holds 3 e-mails, 2 spam and 1 real, and all three have `p = 0.4`.

```text
sum of residuals     = 0.6 + 0.6 − 0.4        = 0.8
mean residual        = 0.8 ÷ 3                = 0.267      (first-order step)
sum of p(1 − p)      = 3 × 0.4 × 0.6          = 0.72
Newton step          = 0.8 ÷ 0.72             = 1.111
the exact answer     : this leaf is 2/3 spam, so its best log-odds is ln(2/3 ÷ 1/3) = 0.693.
                       Now it is −0.405, so the best shift is 0.693 + 0.405 = 1.099.
```

The Newton step (1.111) is close to the best shift (1.099). The mean residual (0.267) is **four times too small**. We test the two on the spam data (the same rows and split as Day 26) and compare with scikit-learn:

```python
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import log_loss
from boost_tools import boost_classifier, spam_split

X, y, X_val, y_val, _ = spam_split()
print(f"{len(y)} training rows, {len(y_val)} validation rows | always 'not spam': accuracy {(y_val == 0).mean():.4f}")
print("version                        trees  accuracy  log loss")
for name, newton, n_trees in [("mine, leaf = mean residual", False, 100), ("mine, leaf = mean residual", False, 1000),
                              ("mine, Newton leaf", True, 100), ("mine, Newton leaf", True, 300),
                              ("mine, Newton leaf", True, 1000)]:
    p = boost_classifier(X, y, n_trees, newton=newton)(X_val)
    print(f"{name:29s} {n_trees:5d}   {((p > 0.5) == y_val).mean():.4f}   {log_loss(y_val, p):.4f}")
sk = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, criterion="squared_error",
                                random_state=0).fit(X, y)
p = sk.predict_proba(X_val)[:, 1]
print(f"{'scikit-learn':29s} {100:5d}   {((p > 0.5) == y_val).mean():.4f}   {log_loss(y_val, p):.4f}")
```
```output
2947 training rows, 631 validation rows | always 'not spam': accuracy 0.5943
version                        trees  accuracy  log loss
mine, leaf = mean residual      100   0.9192   0.2711
mine, leaf = mean residual     1000   0.9429   0.1449
mine, Newton leaf               100   0.9477   0.1403
mine, Newton leaf               300   0.9525   0.1194
mine, Newton leaf              1000   0.9572   0.1368
scikit-learn                    100   0.9477   0.1403
```

- With the plain mean-residual leaf, the model learns **slowly**: after 100 trees it is at accuracy 0.9192 and log loss 0.2711, and it needs about 1000 trees to reach what the Newton leaf has after 100.
- The Newton version matches scikit-learn (0.9477 and 0.1403 with 100 trees). The two programs give the same trees for the first 22 trees. In tree 23, two different columns cut the rows in exactly the same way (a tie). Each program picks another column, so a few probabilities of new rows differ a little afterwards, but the scores are the same.
- With 300 trees the log loss is best of the three (0.1194). With 1000 trees the accuracy is still rising (0.9572) but the **log loss rises** (0.1368): the model becomes **over-confident** on its wrong answers. Accuracy does not see this, and log loss does. So choose the number of trees with the metric you care about (Day 20).
- For comparison (Day 26): logistic regression on log-and-scaled data had a validation accuracy of 0.9477. Boosting with 300 trees has 0.9525, which is 3 rows more of 631. That is a small gain, and the 300 was chosen on these same rows, so it is a little hopeful.

**Quick check:** why is the log loss, and not the accuracy, a better curve to watch for over-confidence?

**Interview answer:**
> "For classification the model sums log-odds scores. Each tree is fitted to y minus the predicted probability, and each leaf value is rescaled by the second derivative, p times 1 minus p. That Newton step makes boosting learn much faster, and XGBoost builds on it."

---

## 9. Error analysis, and boosting against a forest

We take V5 (rate 0.1, 30 trees) and look at the validation rows.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from boost_tools import diabetes_split, rmse

X, y, X_val, y_val, names = diabetes_split()
model = GradientBoostingRegressor(n_estimators=30, learning_rate=0.1, max_depth=3, criterion="squared_error",
                                  random_state=0).fit(X, y)
answer = model.predict(X_val)
error = y_val - answer
worst = np.argsort(-np.abs(error))[:3]
print("three biggest mistakes (true, predicted):", [(int(y_val[i]), int(answer[i])) for i in worst])
low, high = y_val < np.percentile(y_val, 33), y_val > np.percentile(y_val, 67)
print(f"mean error on the lowest third of the true values: {error[low].mean():+.1f}, on the highest third: {error[high].mean():+.1f}")
top = sorted(zip(model.feature_importances_, names), reverse=True)[:3]
print("columns with the most impurity drop:", [(name, round(float(share), 3)) for share, name in top])
forest = RandomForestRegressor(n_estimators=200, random_state=0).fit(X, y)
print(f"validation RMSE: boosting {rmse(y_val, answer):.2f}, random forest {rmse(y_val, forest.predict(X_val)):.2f}")
```
```output
three biggest mistakes (true, predicted): [(84, 214), (85, 196), (252, 147)]
mean error on the lowest third of the true values: -49.3, on the highest third: +45.2
columns with the most impurity drop: [('s5', 0.438), ('bmi', 0.263), ('bp', 0.1)]
validation RMSE: boosting 52.58, random forest 51.32
```

- Two of the **three biggest mistakes** are patients with a low true value (84 and 85) that the model puts high (214 and 196). The third goes the other way (252 true, 147 predicted). The model finds nothing in the 10 columns that tells these patients apart from the others.
- **Shrinkage toward the middle:** the errors on the lowest third are negative (the model guesses too high) and on the highest third positive (too low). Every model that fits noisy data pulls its answers toward the mean, and a boosting model with few trees does it even more.
- `s5` and `bmi` hold most of the impurity drop (they also have the highest correlation with the target, Day 3). Remember Day 29: this importance is only a hint.
- **Boosting against a forest:** on this table, 52.6 against 51.3: the difference is 1.3 points on 66 rows. We cannot call a winner.

| | Random forest | Gradient boosting |
|---|---|---|
| main idea | average many different deep trees: lower the **variance** | add small trees that fix the mistakes: lower the **bias** |
| trees can be built | in parallel | only one after another (the libraries of Day 32 speed this up) |
| settings that matter | few; works with the defaults | more: rate, trees, depth, subsample |
| risk | too few trees (a small risk) | too many trees, or noisy labels: **overfit** |
| often best when | you want a robust model fast | you can tune, and the table is big |

**Quick check:** the model guesses too high for low true values and too low for high ones. Name one thing that increases this effect.

**Interview answer:**
> "A forest averages deep trees to cut the variance and is hard to break. Boosting adds shallow trees that fix the bias. It often wins on tables, but it has more settings and can overfit when I give it too many trees or noisy labels."

---

## 10. Libraries and day summary

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `GradientBoostingRegressor` / `Classifier` | gradient boosting with trees | a first boosting model on a small or medium table | slow for large data (Day 32 has faster libraries); use `criterion="squared_error"` only if you want to match a from-scratch version |
| `learning_rate`, `n_estimators` | the step size, and how many trees | always set both together | a small rate needs more trees |
| `max_depth` | depth of each tree | start with 3; try 1 to 5 | deeper trees fit interactions, and overfit sooner |
| `subsample`, `max_features` | a random part of the rows, and of the columns, for each tree | the trees look too alike, or the data is noisy | 0.5 to 0.9 is usual |
| `n_iter_no_change`, `validation_fraction` | early stopping | to find the number of trees | the stopping point is noisy on small data |
| `loss` | `squared_error`, `absolute_error`, `huber`, `quantile` (regression); log loss (classification) | outliers: try `huber` or `absolute_error` | |
| `staged_predict` | the answer after each tree | to draw the curve of error against trees | |

**Remember:** start with the mean · each tree fits the residuals · the residual is the negative gradient of the squared error · small `ν`, many trees · choose the number of trees with CV or early stopping · log loss uses `y − p` and a Newton leaf · boosting is not always better than a simple model.

**Done when:** your from-scratch model gives the same RMSE as scikit-learn's (section 4; the map asks for 3%), you can compute a round of boosting by hand on six rows (section 2), and you can say aloud why it is called *gradient* boosting.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
