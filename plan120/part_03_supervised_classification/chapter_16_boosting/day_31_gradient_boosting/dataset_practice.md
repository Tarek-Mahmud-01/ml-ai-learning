# Day 31 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The code imports [boost_tools.py](boost_tools.py).

| Data | One row is... | From |
|---|---|---|
| the six students (lesson 1) | one student | **made up for practice** |
| `make_friedman1` (lesson 2) | one made-up row | a **simulation** in scikit-learn: we know the true formula |
| diabetes (lessons 3 and 4) | one patient | built into scikit-learn; Day 1 split (309 training, 66 validation rows) |
| `datasets/spambase.csv` (lesson 5) | one e-mail | UCI Spambase, CC BY 4.0; 391 duplicate rows removed; Day 1 split |
| breast cancer (lesson 6) | one tumour sample | built into scikit-learn (UCI, CC BY 4.0) |

The **test rows are not used** in any lesson.

---

## Lesson 1 — The learning rate on the six students
**Predict:** in the lesson, with `ν = 0.5` and stumps, the RMSE after 3 rounds was 1.331. After how many rounds is the training RMSE below 0.5 with `ν = 1`? With `ν = 0.5`? Will either reach exactly 0?

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

hours = np.array([1, 2, 3, 4, 5, 6.0]).reshape(-1, 1)
score = np.array([2, 4, 5, 9, 10, 6.0])
for nu in (1.0, 0.5):
    F = np.full(6, score.mean())
    first_below = None
    for m in range(1, 41):
        stump = DecisionTreeRegressor(max_depth=1).fit(hours, score - F)
        F = F + nu * stump.predict(hours)
        error = np.sqrt(np.mean((score - F) ** 2))
        if first_below is None and error < 0.5:
            first_below = m
    print(f"rate {nu}: RMSE below 0.5 after {first_below} rounds | RMSE after 40 rounds {error:.4f}")
```

<details><summary>Check after you try</summary>

With `ν = 1` the training RMSE is below 0.5 after **3 rounds**, with `ν = 0.5` after **11 rounds**. After 40 rounds the RMSE is 0.0098 and 0.0742: neither is exactly 0, because a stump changes only two steps at a time, so the model comes closer in many moves. A larger rate fits the training rows faster. But fitting the training rows fast is not the aim (lesson section 5): a model that fits them perfectly has memorised them.
</details>

---

## Lesson 2 — Where boosting wins: data with a curve and an interaction
**Predict:** on diabetes, a straight-line model did as well as boosting. `make_friedman1` makes a table of 10 columns where the target is `10·sin(π·x1·x2) + 20·(x3 − 0.5)² + 10·x4 + 5·x5` plus noise. Only 5 columns matter. Who wins now: linear regression or boosting?

```python
import numpy as np
from sklearn.datasets import make_friedman1
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from boost_tools import rmse, split_rows

X, y = make_friedman1(n_samples=1000, n_features=10, noise=1.0, random_state=0)   # made for practice
train, val, _ = split_rows(len(y))
models = [("always the mean", DummyRegressor()),
          ("linear regression", LinearRegression()),
          ("one tree, depth 3", DecisionTreeRegressor(max_depth=3, random_state=0)),
          ("boosting, rate 0.1, 300 trees", GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=3, random_state=0))]
print(f"{len(train)} training rows, {len(val)} validation rows. The noise alone gives an RMSE of 1.0.")
for name, model in models:
    model.fit(X[train], y[train])
    print(f"{name:30s} validation RMSE {rmse(y[val], model.predict(X[val])):.2f}")
curve = [rmse(y[val], p) for p in models[3][1].staged_predict(X[val])]
print("boosting, validation RMSE after 10, 50, 100, 300 trees:", [round(curve[n - 1], 2) for n in (10, 50, 100, 300)])
```

<details><summary>Check after you try</summary>

Boosting wins by a wide margin: validation RMSE **1.45**, against **2.64** for linear regression and **3.53** for one depth-3 tree (always the mean: 5.05). The noise alone limits every model to about 1.0, so boosting is close to the limit. The target has a sine of `x1·x2` (an interaction) and a square of `x3`, which a straight line cannot follow. After 10, 50, 100 and 300 trees the validation RMSE is 3.33, 1.83, 1.54 and 1.45: it is **still falling** at 300 trees, unlike diabetes, where it turned up after about 30. This table has 700 training rows and a strong non-linear signal, so more trees help for longer. Boosting wins when the table has non-linear patterns and enough rows.
</details>

---

## Lesson 3 — The grid of learning rate and number of trees (diabetes)
**Predict:** which cell of a table with `ν` = 0.3, 0.1, 0.03 and 10, 30, 100, 300 trees has the lowest CV error? Will the best cell be on the diagonal (more trees for a smaller rate)?

```python
import numpy as np
from sklearn.model_selection import KFold
from boost_tools import MyGradientBoosting, diabetes_split, rmse

X, y, X_val, y_val, _ = diabetes_split()
cv = KFold(5, shuffle=True, random_state=42)
counts = [10, 30, 100, 300]
print("CV RMSE            " + "".join(f"{n:>9d} trees" for n in counts))
for rate in (0.3, 0.1, 0.03):
    folds = []
    for fit_rows, score_rows in cv.split(X):
        model = MyGradientBoosting(max(counts), rate).fit(X[fit_rows], y[fit_rows])
        folds.append([rmse(y[score_rows], p) for p in model.staged_predict(X[score_rows])])
    curve = np.mean(folds, axis=0)
    print(f"rate {rate:4.2f}         " + "".join(f"{curve[n - 1]:15.2f}" for n in counts))
```

<details><summary>Check after you try</summary>

The lowest cells are **58.20**, for `ν = 0.1` with 30 trees and for `ν = 0.03` with 100 trees (a tie). Yes, the good cells run along a **diagonal**: a smaller rate needs about three times more trees (`ν × trees` is about 3). With `ν = 0.3` the best of the four counts is 10 trees (58.90; the curve of lesson section 5 has its minimum, 58.44, at 8 trees). Too few trees at a small rate **underfit** (69.33 for `ν = 0.03` and 10 trees). Too many trees at a big rate **overfit** (67.54 for `ν = 0.3` and 300 trees). A smaller rate is also safer when you have too many trees: at 300 trees, `ν = 0.03` has 60.10 and `ν = 0.1` has 65.44.
</details>

---

## Lesson 4 — Outliers and the loss (diabetes with 10 wrong targets)
**Predict:** we add 300 to the target of 10 training rows (3% of them). This is **noise made by us**, with a fixed seed. The validation rows stay clean. Which loss is hurt least: `squared_error`, `absolute_error` or `huber`?

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from boost_tools import diabetes_split, rmse

X, y, X_val, y_val, _ = diabetes_split()
bad = np.random.default_rng(0).choice(len(y), 10, replace=False)
dirty = y.copy()
dirty[bad] += 300                                       # 10 targets are now far too high (made for practice)
print("loss             trained on clean targets | trained on dirty targets   (validation RMSE, clean rows)")
for loss in ("squared_error", "absolute_error", "huber"):
    scores = []
    for target in (y, dirty):
        model = GradientBoostingRegressor(loss=loss, n_estimators=50, learning_rate=0.1, max_depth=3, random_state=0)
        scores.append(rmse(y_val, model.fit(X, target).predict(X_val)))
    print(f"{loss:15s} {scores[0]:18.2f} {scores[1]:27.2f}")
```

<details><summary>Check after you try</summary>

The squared-error model is hurt most: from 52.31 to **60.15**, which is 7.8 points worse. `absolute_error` is **not hurt**: 52.31 to 51.24 (the one-point gain is noise: there are only 66 validation rows). Its trees learn only the sign of the error, so a target that is 300 too high pulls no more than one that is 1 too high. `huber` is in between (51.57 to 55.98): it acts like squared error for small errors and like absolute error for big ones. Use a robust loss when the target has outliers that you cannot remove. The price: `absolute_error` aims at the median, not the mean, and it can be slower to train.
</details>

---

## Lesson 5 — Depth and subsample on the spam e-mails
**Predict:** with 100 trees and `ν = 0.1`, will deeper trees (depth 1, 2, 3, 5) help? Does `subsample=0.5` change the CV accuracy by more than 0.5 points?

```python
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from boost_tools import spam_split

X, y, X_val, y_val, _ = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("settings (100 trees, rate 0.1)   CV accuracy (5 folds)    validation")
for depth, sub in [(1, 1.0), (2, 1.0), (3, 1.0), (5, 1.0), (3, 0.8), (3, 0.5)]:
    model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=depth, subsample=sub, random_state=0)
    scores = cross_val_score(model, X, y, cv=cv)
    print(f"depth {depth}, subsample {sub}            {scores.mean():.4f} ± {scores.std():.4f}         {model.fit(X, y).score(X_val, y_val):.4f}")
```

<details><summary>Check after you try</summary>

More depth helps, up to a point: CV accuracy is 0.9287 (depth 1), 0.9345 (depth 2), 0.9396 (depth 3) and 0.9413 (depth 5). The step from depth 3 to 5 is 0.17 points, much smaller than the spread between folds (0.8 to 1.4 points), so we cannot call depth 5 better. Stumps (depth 1) lose about 1 point: the spam signs work together. `subsample` hardly matters here: 0.9396 (1.0), 0.9399 (0.8), 0.9386 (0.5), all within 0.2 points. The validation accuracy moves between 0.9414 and 0.9493, which is 5 rows of 631, so those rows cannot rank these settings.
</details>

---

## Lesson 6 — Your classifier on the breast-cancer data
**Predict:** in scikit-learn the number 0 means malignant. We turn the labels round, so **1 = malignant** is the positive class. With the Newton leaf and `ν = 0.1`, at how many trees is the validation log loss lowest? (The validation set has only 85 rows.)

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import log_loss
from boost_tools import boost_classifier, split_rows

data = load_breast_cancer()
print("scikit-learn: 0 =", data.target_names[0], "| 1 =", data.target_names[1])
y_all = (data.target == 0).astype(int)                  # 1 = malignant
train, val, _ = split_rows(len(y_all))
X, y, X_val, y_val = data.data[train], y_all[train], data.data[val], y_all[val]
print(f"{len(y)} training rows ({y.mean():.1%} malignant), {len(y_val)} validation rows")
print("trees  accuracy  log loss")
for n_trees in (1, 5, 10, 30, 100, 300):
    p = boost_classifier(X, y, n_trees)(X_val)
    print(f"{n_trees:5d}   {((p > 0.5) == y_val).mean():.4f}   {log_loss(y_val, p):.4f}")
```

<details><summary>Check after you try</summary>

The labels are turned round, so 38.2% of the 398 training rows are malignant (1 = malignant). The validation log loss is 0.5796 (1 tree), 0.4058 (5), 0.3005 (10), 0.1789 (30), **0.1643 (100)** and 0.2404 (300). So 100 trees is the best of those tried. At 300 trees the accuracy is the highest (0.9647) but the log loss is 46% higher: the model is over-confident on its mistakes. With 85 rows, one row is 1.2 points of accuracy, so in a real project choose the number of trees with CV or early stopping.
</details>

---

## Final task — advice to a manager
A manager says: **"Boosting is the best model. Use learning rate 1 and 1000 trees: more trees can only help."**

Write 4 sentences:
1. What happens to the training error and to the validation error as the trees grow?
2. What would you do instead? (rate, number of trees, how you choose it)
3. What would you compare it with, before you say it is the best?
4. What would you look at after the scores?

Put your answer in [results_log.md](results_log.md).
