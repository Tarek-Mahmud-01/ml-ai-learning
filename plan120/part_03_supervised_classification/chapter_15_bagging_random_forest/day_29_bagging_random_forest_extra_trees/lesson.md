# Day 29 — Bagging, Random Forest and Extra Trees: many trees vote

[← Day page](README.md)

On Day 28 you saw the main weakness of one tree: it is **unstable**. Two halves of the same data gave two different trees. Today we turn this weakness into a strength: we grow **many** trees and let them **vote**.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. The tree of Day 28 and the forest code are saved in [forest_tools.py](forest_tools.py). Some blocks take about half a minute: the forest from scratch is slow on purpose, so that you can read it.
**Your class notes** list Random Forest, row sampling (bootstrap), features, a linear model as a baseline, grid search and random search. All are here.

**The data** is the spam table of Days 26 and 28 (**spam = 1 is the positive class**): 57 numbers for each e-mail, the 391 exact duplicates removed first, then the Day 1 split (seed 42): 2,947 training rows, 631 validation rows. We choose with **5-fold stratified CV on the training rows**. The test rows are **not used** today.

---

## 1. The idea: many trees vote

**A story.** At a fair, 100 people each guess the number of sweets in a jar. Most guesses are far from the truth: some too high, some too low. But the **average** of all guesses is often very close. The mistakes of different people go in different directions, so they cancel.

**Definitions.**
- An **ensemble** is a group of models whose answers are combined.
- **Bagging** (**b**ootstrap **agg**regat**ing**) trains each model on a different random sample of the rows (a **bootstrap sample**, section 3) and combines the answers: a vote for a class, or an average for a number.
- A **random forest** is bagging of decision trees, with one more trick: at each question, a tree may look at only a **random part of the columns** (section 5).
- **Extra Trees** (extremely randomised trees) go one step further: the cut of each question is also random (section 9).

A single deep tree has **low bias** (it can fit anything) but **high variance** (it changes a lot when the rows change). Averaging many such trees keeps the low bias and cuts the variance.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print(f"{len(y)} training rows, {len(y_val)} validation rows, {X.shape[1]} columns; spam is {y.mean():.1%} of the training rows")
for name, model in [("one full tree", DecisionTreeClassifier(random_state=0)),
                    ("random forest, 200 trees", RandomForestClassifier(200, random_state=0, n_jobs=-1))]:
    folds = cross_val_score(model, X, y, cv=cv)
    print(f"{name:25s} CV {folds.mean():.4f} ± {folds.std():.4f} | validation {model.fit(X, y).score(X_val, y_val):.4f}")
```
```output
2947 training rows, 631 validation rows, 57 columns; spam is 40.0% of the training rows
one full tree             CV 0.8938 ± 0.0040 | validation 0.8954
random forest, 200 trees  CV 0.9426 ± 0.0108 | validation 0.9477
```

The forest is about **5 points** better than one tree, with **no tuning at all**. The rest of the day explains why, and how to use it well.

**Quick check:** why does the average of 100 guesses beat most single guesses? What must be true for this to work?

**Interview answer:**
> "An ensemble combines many models. In bagging, each tree is trained on a bootstrap sample, and the trees vote. Trees have low bias and high variance, and averaging many of them cuts the variance, so the forest beats a single tree."

---

## 2. New maths: the variance of an average

**Variance** (Day 2) measures how much a number changes from one sample to another. We have `B` trees. The prediction of tree `i` is `Xᵢ`. Each `Xᵢ` has variance `σ²`. Any two trees have **correlation** `ρ` (rho, from 0 to 1): `ρ = 0` means they are independent, `ρ = 1` means they are the same tree.

The prediction of the forest is the **average** of the trees. Its variance is:

```text
Var(average) = ρ · σ²  +  (1 − ρ) · σ² ÷ B
```

### By hand, for two trees (B = 2)
```text
Var((X₁ + X₂) ÷ 2) = ¼ × (Var X₁ + Var X₂ + 2 × Cov(X₁, X₂))
                   = ¼ × (σ² + σ² + 2ρσ²) = σ² × (1 + ρ) ÷ 2
formula:  ρσ² + (1 − ρ)σ² ÷ 2 = σ² × (2ρ + 1 − ρ) ÷ 2 = σ² × (1 + ρ) ÷ 2     ← the same
```
For `B` trees, there are `B` variance terms and `B(B − 1)` covariance terms, so `Var = (Bσ² + B(B − 1)ρσ²) ÷ B² = σ² ÷ B + (B − 1)ρσ² ÷ B`, which is the same formula.

### What the formula says
- Independent trees (`ρ = 0`): the variance is `σ² ÷ B`. With 100 trees, it is **100 times smaller**.
- Identical trees (`ρ = 1`): the variance stays `σ²`. A forest of copies is no better than one tree.
- In between: the **second** term goes to 0 when `B` is large. The **first** term, `ρσ²`, **never goes away**. So **more trees cannot beat the floor `ρσ²`** (the lowest variance that the forest can reach). To go lower, we must make the trees **less correlated**.

We check the formula with random numbers (made up for the check): correlated draws with `σ² = 1`.

```python
import numpy as np

rng = np.random.default_rng(0)
print("rho  B   formula  simulated")
for rho in [0.0, 0.3, 0.6]:
    for B in [2, 10, 100]:
        shared = rng.normal(size=(200000, 1))            # the part that all trees share
        own = rng.normal(size=(200000, B))               # the part of each tree
        draws = np.sqrt(rho) * shared + np.sqrt(1 - rho) * own         # variance 1, correlation rho
        print(f"{rho}  {B:<4d} {rho + (1 - rho) / B:7.3f} {draws.mean(axis=1).var():9.3f}")
```
```output
rho  B   formula  simulated
0.0  2      0.500     0.500
0.0  10     0.100     0.100
0.0  100    0.010     0.010
0.3  2      0.650     0.650
0.3  10     0.370     0.370
0.3  100    0.307     0.307
0.6  2      0.800     0.800
0.6  10     0.640     0.638
0.6  100    0.604     0.606
```

The simulation matches the formula (to about 0.01). With `ρ = 0.6`, even 100 trees leave a variance of **0.60**: the floor is set by `ρ`. This is the idea behind the whole day: **a forest needs trees that are good AND different from each other**.

**Quick check:** `σ² = 4`, `ρ = 0.5`, `B = 4`. What is the variance of the average?

**Interview answer:**
> "If B trees each have variance σ² and correlation ρ, the average has variance ρσ² plus (1 − ρ)σ² over B. More trees remove the second term, but the first one stays. So the correlation between trees limits the gain, and a forest tries to make the trees different."

---

## 3. The bootstrap: row sampling

**Definition:** a **bootstrap sample** of `n` rows is made by drawing **one row at a time, `n` times, with replacement**: a row that was drawn goes back and can be drawn again. This is also called **row sampling** in your class notes.

**Tiny example.** Five rows A, B, C, D, E. One bootstrap sample could be: C, A, C, E, E. Rows C and E appear twice. Rows B and D are **not in** the sample. They are the **out-of-bag** (OOB) rows of this tree.

### By hand: how many rows are left out?
One draw misses row A with probability `1 − 1/n`. All `n` draws miss it with probability `(1 − 1/n)ⁿ`.

```text
n = 5:     (1 − 1/5)⁵     = 0.8⁵    = 0.3277
n = 10:    0.9¹⁰                    = 0.3487
n = 100:   0.99¹⁰⁰                  = 0.3660
n → ∞:     (1 − 1/n)ⁿ → e⁻¹        = 0.3679
```

So a bootstrap sample holds about **1 − 0.368 = 63.2% different rows**, and **36.8%** of the rows are left out. We check with the spam rows:

```python
import numpy as np
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
n, rng = len(y), np.random.default_rng(0)
unique, times = [], []
for _ in range(200):
    rows = rng.integers(0, n, n)                          # one bootstrap sample: n draws with replacement
    times.append(np.bincount(rows, minlength=n))          # how many times each row was drawn
    unique.append((times[-1] > 0).mean())
times = np.concatenate(times)
print(f"(1 - 1/n)^n for n = {n}: {(1 - 1 / n) ** n:.4f}")
print(f"different rows in a sample: {np.mean(unique):.4f} | out-of-bag rows: {1 - np.mean(unique):.4f}")
print("a row is drawn 0, 1, 2, 3 times:", [round(float((times == k).mean()), 3) for k in range(4)], "| 4 or more:", round(float((times >= 4).mean()), 3))
```
```output
(1 - 1/n)^n for n = 2947: 0.3678
different rows in a sample: 0.6317 | out-of-bag rows: 0.3683
a row is drawn 0, 1, 2, 3 times: [0.368, 0.368, 0.184, 0.061] | 4 or more: 0.019
```

Each tree sees **a different version** of the data: some rows twice, some never. This is the first source of difference between the trees.

**Quick check:** a bootstrap sample of 1,000 rows. About how many different rows does it have, and how many rows are out-of-bag?

**Interview answer:**
> "A bootstrap sample draws n rows with replacement, so it holds about 63.2% different rows. The other 36.8% are out-of-bag. Each tree sees a slightly different data set, which makes the trees different."

---

## 4. Bagging from scratch

| Step | What happens | Who | How |
|---|---|---|---|
| 1 | draw a bootstrap sample of the training rows | your code | `rng.integers(0, n, n)` |
| 2 | grow one **full** tree on it (no pruning) | your code | the tree of Day 28 |
| 3 | repeat `B` times | your code | a loop |
| 4 | to predict, every tree gives the share of spam in its leaf; the forest takes the **mean** | your code | `np.mean` |
| 5 | call it spam when the mean is **above** 0.5 | your code | a tie goes to "not spam" |

We keep every tree and **its rows**, because section 6 needs them. The tree is slow (about a second for each tree on 57 columns), so we use `B = 25`.

```python
import numpy as np
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from forest_tools import grow, spam_split, tree_proba


def fit_forest(X, y, n_trees, max_features=None, seed=0):
    """Bagging of full trees. max_features = m: each question may look at m random columns only (section 5)."""
    rng = np.random.default_rng(seed)
    forest = []
    for _ in range(n_trees):
        rows = rng.integers(0, len(y), len(y))                       # step 1: a bootstrap sample
        forest.append((grow(X[rows], y[rows], 2, max_features=max_features, rng=rng), rows))   # step 2
    return forest


def vote_share(forest, X):
    return np.mean([tree_proba(tree, X) for tree, _ in forest], axis=0)                       # step 4


X, y, X_val, y_val, names = spam_split()
bagging = fit_forest(X, y, 25)
forest = fit_forest(X, y, 25, max_features=7)
single = grow(X, y, 2)
members = [((tree_proba(tree, X_val) > 0.5) == y_val).mean() for tree, _ in bagging]
theirs = {"BaggingClassifier": BaggingClassifier(DecisionTreeClassifier(), n_estimators=25, random_state=0).fit(X, y),
          "RandomForestClassifier": RandomForestClassifier(25, max_features=7, random_state=0).fit(X, y)}
print(f"one full tree (mine)           validation accuracy {((tree_proba(single, X_val) > 0.5) == y_val).mean():.4f}")
print(f"the 25 trees of my bagging     mean {np.mean(members):.4f}, from {min(members):.4f} to {max(members):.4f}")
print(f"my bagging, 25 trees           {((vote_share(bagging, X_val) > 0.5) == y_val).mean():.4f}")
print(f"my forest, 25 trees, m = 7     {((vote_share(forest, X_val) > 0.5) == y_val).mean():.4f}")
for name, model in theirs.items():
    print(f"scikit-learn {name:23s} {model.score(X_val, y_val):.4f}")
```
```output
one full tree (mine)           validation accuracy 0.9017
the 25 trees of my bagging     mean 0.8953, from 0.8780 to 0.9160
my bagging, 25 trees           0.9350
my forest, 25 trees, m = 7     0.9429
scikit-learn BaggingClassifier       0.9398
scikit-learn RandomForestClassifier  0.9382
```

The 25 single trees of my bagging have a mean accuracy of **0.895**, a little under the 0.902 of one tree. Together, they reach **0.935**. My bagging (0.935) and forest (0.943) are within **1 point** of scikit-learn's (0.940 and 0.938): the small gaps come from different random draws and different tie-breaks, and 631 rows are not enough to see a gap of 1 point. So my from-scratch forest is about equal to the library.

**When bagging helps:** when the base model has **high variance** (deep trees, 1-nearest-neighbour). **When not:** a stable model, such as logistic regression, hardly changes with the bootstrap, so its predictions are all alike (`ρ` near 1) and there is nothing to average (`dataset_practice.md` tests this).

**Quick check:** why do we grow each tree **without** pruning in bagging?

**Interview answer:**
> "Bagging trains each model on a bootstrap sample and averages the results. It helps most with unstable, low-bias, high-variance models like deep trees. I do not prune the trees, because averaging takes care of the variance."

---

## 5. Random forest: random columns at each question

Bagging trees are still **alike**. If a few columns are very strong, **every** tree uses one of them for its first question, and the rest of every tree follows. The trees are correlated, `ρ` is large, and the floor `ρσ²` is high. We look at the first question of 100 bagged trees:

```python
import collections
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
bagging = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0).fit(X, y)
first_questions = [names[tree.tree_.feature[0]] for tree in bagging.estimators_]          # the column of the root question of each tree
print(collections.Counter(first_questions).most_common())
```
```output
[('char_freq_dollar', 86), ('char_freq_exclamation', 10), ('word_freq_remove', 4)]
```

All 100 trees start with one of **three** columns, and 86 start with the same one. They are not independent.

**The trick of Random Forest:** at **each question**, the tree may look at only `m` columns, chosen **at random** (a new choice at every question), and it picks the best question among them. The usual default for classification is `m ≈ √p`, with `p` the number of columns. Here `p = 57`, so `m = 7`.

| `m` | Each single tree | The trees |
|---|---|---|
| small | **weaker** (fewer choices, higher bias) | **more different** (low `ρ`) |
| large (all columns) | stronger | more alike (high `ρ`), which is plain bagging |

So `m` trades bias against correlation. We measure it. `ρ` here is a **practical substitute** that we can compute: the average correlation, over pairs of trees, of the 0/1 indicator "this tree is wrong on this validation row". The `ρ` of the formula is defined over new training samples, which we cannot repeat cheaply.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("m   one tree  forest CV  forest validation   rho (errors)")
for m in [1, 2, 4, 7, 14, 28, 57]:
    forest = RandomForestClassifier(100, max_features=m, random_state=0, n_jobs=-1).fit(X, y)
    wrong = np.array([tree.predict(X_val.astype(np.float32)) != y_val for tree in forest.estimators_], dtype=float)
    corr = np.corrcoef(wrong)
    rho = corr[np.triu_indices_from(corr, k=1)].mean()
    cv_score = cross_val_score(RandomForestClassifier(100, max_features=m, random_state=0, n_jobs=-1), X, y, cv=cv).mean()
    print(f"{m:<3d} {1 - wrong.mean():8.4f} {cv_score:10.4f} {forest.score(X_val, y_val):17.4f} {rho:12.3f}")
```
```output
m   one tree  forest CV  forest validation   rho (errors)
1     0.8616     0.9450            0.9509        0.232
2     0.8698     0.9447            0.9477        0.243
4     0.8781     0.9464            0.9477        0.262
7     0.8844     0.9426            0.9445        0.285
14    0.8873     0.9382            0.9382        0.325
28    0.8890     0.9311            0.9398        0.345
57    0.8920     0.9325            0.9319        0.392
```

![Correlation between trees and accuracy of the forest, for each m](plots/max_features.png)

Read the table:
- **ρ rises with `m`**, from 0.232 (m = 1) to 0.392 (m = 57, which is bagging).
- **One tree gets stronger with `m`**: 0.862 at `m = 1` to 0.892 at `m = 57`.
- **The forest is best at small `m`** (0.945 to 0.946 in CV for `m` from 1 to 4), and it falls to 0.9325 with all 57 columns. Lower `ρ` wins over the loss of strength. The CV scores for `m` = 1, 2, 4 and 7 are within 0.4 points (one standard error is about 0.5 points), so they are **ties**. The default `√p = 7` is a good place to start, and a smaller `m` is worth a try.

**Quick check:** with `m = 57` (all columns), what is a random forest called?

**Interview answer:**
> "A random forest is bagging plus random column choice at every split: each split sees only about the square root of p columns. This makes the trees less correlated, which lowers the floor rho sigma squared of the variance. The price is that each tree is a little weaker."

---

## 6. The OOB score: a free test set

**Definition:** the **out-of-bag (OOB) score** scores every training row with **only the trees that did not see that row** (the row was not in their bootstrap sample). About 36.8% of the trees, or 9 of 25, qualify for each row.

**Why it works:** for each row, those trees are a small forest that never trained on the row, so its vote is an honest guess. We need **no** separate validation rows and no folds.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from forest_tools import fit_forest, forest_proba, oob_proba, spam_split

X, y, X_val, y_val, names = spam_split()
forest = fit_forest(X, y, 25, max_features=7)
oob = oob_proba(forest, X)                         # for each row: the mean of the trees that did not see it
print(f"rows with no out-of-bag tree: {int(np.isnan(oob).sum())}")
print(f"my forest (25 trees): training accuracy {((forest_proba(forest, X) > 0.5) == y).mean():.4f} | OOB accuracy {((oob > 0.5) == y).mean():.4f}")

theirs = RandomForestClassifier(200, oob_score=True, random_state=0, n_jobs=-1).fit(X, y)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print(f"scikit-learn, 200 trees: OOB {theirs.oob_score_:.4f} | 5-fold CV {cross_val_score(RandomForestClassifier(200, random_state=0, n_jobs=-1), X, y, cv=cv).mean():.4f} | validation {theirs.score(X_val, y_val):.4f}")
```
```output
rows with no out-of-bag tree: 0
my forest (25 trees): training accuracy 0.9959 | OOB accuracy 0.9348
scikit-learn, 200 trees: OOB 0.9447 | 5-fold CV 0.9426 | validation 0.9477
```

- The **training accuracy** (0.996) is a **lie**: each tree has seen about 63% of the rows. The **OOB accuracy** (0.935 for 25 trees) is honest.
- For 200 trees, OOB is **0.9447**, CV is **0.9426** and the validation rows say **0.9477**. The three agree within about 0.5 points. This is the "OOB ≈ CV" of the map.
- OOB is the **cheapest** way to check a forest: no extra fitting. **Careful:** it works with a bootstrap only, so it is not defined for a forest trained on all rows (`bootstrap=False`), and with few trees some rows have no OOB tree.

**Quick check:** in a forest of 100 trees, about how many trees can vote for the OOB score of one row?

**Interview answer:**
> "A bootstrap sample leaves out about 36.8% of the rows. For each row, I average only the trees that did not train on it. That is the OOB score: an honest estimate with no extra fitting, and it is close to cross-validation."

---

## 7. How many trees?

More trees reduce the second term of the variance formula, and then they do nothing: the curve reaches a **plateau** (a flat part). More trees cost time and memory, but they **do not overfit** (the OOB score does not turn down).

```python
from sklearn.ensemble import RandomForestClassifier
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
print("trees   OOB accuracy   validation accuracy")
for trees in [10, 25, 50, 100, 200, 500, 1000]:
    forest = RandomForestClassifier(trees, oob_score=True, random_state=0, n_jobs=-1).fit(X, y)
    print(f"{trees:5d}   {forest.oob_score_:12.4f}   {forest.score(X_val, y_val):19.4f}")
```
```output
trees   OOB accuracy   validation accuracy
   10         0.9043                0.9398
   25         0.9321                0.9382
   50         0.9386                0.9414
  100         0.9420                0.9445
  200         0.9447                0.9477
  500         0.9464                0.9461
 1000         0.9457                0.9461
```

![OOB and validation accuracy against the number of trees](plots/trees_curve.png)

Most of the gain comes before **50 to 100 trees**. From 200 to 1,000 the OOB score stays between 0.9447 and 0.9464, differences of a few rows. A good habit is **100 to 500 trees**, and a plot like this one, because the plateau starts earlier or later for each data set. (The validation curve is noisier: one row is 0.16 points. It is already at 0.940 with 10 trees, while the OOB score is 0.904. OOB is **pessimistic for a small forest**: each row is voted only by the trees that did not see it, about 4 of the 10.) Too few trees is a **common mistake** from your map: a vote of 10 trees is shaky, and 100 trees cost little.

**Quick check:** the OOB score is 0.944 with 200 trees and 0.946 with 1,000. Do you use 1,000?

**Interview answer:**
> "More trees lower the variance until the curve reaches a plateau, and they do not cause overfitting. I use a few hundred and look at the OOB curve. Beyond the plateau, more trees only cost time."

---

## 8. Feature importance: impurity or permutation?

A forest can say which columns matter. There are two common ways.

| | **Impurity importance** (`feature_importances_`) | **Permutation importance** |
|---|---|---|
| How | add the **impurity drop** (Day 27) of every question that uses the column, over all trees | **shuffle** one column of the validation rows, and measure how much the **score falls** |
| Computed on | the **training** rows, while the trees grow | **held-out** rows, after training |
| Cost | free | one prediction for each column and each repeat |
| Problem | **biased** towards columns with many different values, and it can give importance to useless columns | slower, and correlated columns share the credit |

**Why is impurity importance biased?** A column with many different values (a continuous number) offers many possible cuts, so by chance some cut fits the **training** rows a little. Trees use it and the impurity drops, even when the column means nothing. Permutation importance asks a better question: "does the model get **worse on new rows** when this column is destroyed?"

To see it, we add two **made-up noise columns**: `random_number` (a random number from 0 to 1) and `random_yes_no` (a coin flip). They carry no information.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
rng = np.random.default_rng(0)
A = np.c_[X, rng.random(len(y)), rng.random(len(y)) > 0.5]
A_val = np.c_[X_val, rng.random(len(y_val)), rng.random(len(y_val)) > 0.5]
columns = names + ["random_number", "random_yes_no"]
forest = RandomForestClassifier(300, random_state=0, n_jobs=-1).fit(A, y)
impurity = forest.feature_importances_
permutation = permutation_importance(forest, A_val, y_val, n_repeats=10, random_state=0, n_jobs=-1)
rank_impurity = (-impurity).argsort().argsort() + 1
rank_permutation = (-permutation.importances_mean).argsort().argsort() + 1
print("top 4 by impurity:   ", [(columns[i], round(float(impurity[i]), 3)) for i in np.argsort(-impurity)[:4]])
print("top 4 by permutation:", [(columns[i], round(float(permutation.importances_mean[i]), 3)) for i in np.argsort(-permutation.importances_mean)[:4]])
print("noise column        impurity (rank of 59)   permutation drop of accuracy (rank)")
for j in [len(columns) - 2, len(columns) - 1]:
    print(f"{columns[j]:18s} {impurity[j]:10.4f} ({rank_impurity[j]:2d})       {permutation.importances_mean[j]:+.4f} ± {permutation.importances_std[j]:.4f} ({rank_permutation[j]:2d})")
```
```output
top 4 by impurity:    [('char_freq_exclamation', 0.118), ('word_freq_remove', 0.092), ('char_freq_dollar', 0.091), ('capital_run_length_average', 0.068)]
top 4 by permutation: [('word_freq_remove', 0.027), ('char_freq_exclamation', 0.009), ('char_freq_dollar', 0.007), ('word_freq_george', 0.004)]
noise column        impurity (rank of 59)   permutation drop of accuracy (rank)
random_number          0.0185 (16)       -0.0033 ± 0.0015 (57)
random_yes_no          0.0037 (37)       -0.0019 ± 0.0010 (54)
```

The random number gets an impurity importance of **0.0185, rank 16 of 59**: higher than 42 real columns. Its permutation importance is **−0.0033 ± 0.0015**: shuffling it does not hurt the score (by luck it even helps a little, by 2 rows). The column is useless, and only the permutation importance says so. The yes/no noise column has a small impurity importance (0.0037, rank 37) because it offers only one cut. Also, the two lists of the top columns differ: impurity puts `char_freq_exclamation` first, permutation puts `word_freq_remove` first (0.027). Note `word_freq_george` in the top 4 for permutation: the non-spam mail of this data comes from one person's mailbox, so a first name is a sign of non-spam here. This is a pattern of this data, and not a rule for all mail (Day 26).

**Rule:** use **permutation importance on held-out rows** for explaining a model. Use impurity importance only for a first look. (SHAP values, a third way, come later: Day 41.)

**Quick check:** two columns are copies of each other. What does permutation importance show for each?

**Interview answer:**
> "Impurity importance is computed on training rows and is biased towards columns with many values, so a random number can get a high score. Permutation importance shuffles a column on held-out rows and measures the score drop, so useless columns get about zero. I prefer permutation for explaining a model."

---

## 9. Extra Trees: random cuts

**Idea.** A random forest tests **every** possible cut of each of its `m` columns, and takes the best. Extra Trees test **one random cut** for each column, and take the best of these. They also use **all rows** (no bootstrap) by default.

**By hand.** One column with the values 1, 2, 3, 4, 10 and the classes 0, 0, 1, 1, 1. The parent Gini is `1 − (0.4² + 0.6²) = 0.48`.

```text
Random forest: try the cuts 1.5, 2.5, 3.5 and 7. The cut 2.5 gives [0, 0] and [1, 1, 1]: both pure.
               gain = 0.48 − 0 = 0.48
Extra Trees:   draw ONE cut between the smallest value (1) and the largest (10), for example 5.2.
               left: 1, 2, 3, 4 → classes [0, 0, 1, 1], Gini 0.5. right: 10 → [1], Gini 0.
               gain = 0.48 − (4/5 × 0.5 + 1/5 × 0) = 0.48 − 0.40 = 0.08
```

The random cut is worse here. But it is **fast** (no sorting, no scan of all cuts), and the many random trees are **very different** from each other, so their average has a low variance. The loss in bias is paid back by a lower `ρ`. We compare the two on the spam rows with CV:

```python
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("model          m    CV accuracy   validation   leaves per tree   rho (errors)")
for name, make in [("random forest", RandomForestClassifier), ("extra trees", ExtraTreesClassifier)]:
    for m in ["sqrt", 57]:
        folds = cross_val_score(make(300, max_features=m, random_state=0, n_jobs=-1), X, y, cv=cv)
        forest = make(300, max_features=m, random_state=0, n_jobs=-1).fit(X, y)
        wrong = np.array([tree.predict(X_val.astype(np.float32)) != y_val for tree in forest.estimators_[:100]], dtype=float)
        corr = np.corrcoef(wrong)
        leaves = np.mean([tree.get_n_leaves() for tree in forest.estimators_])
        print(f"{name:14s} {str(m):5s} {folds.mean():9.4f} {forest.score(X_val, y_val):12.4f} {leaves:12.0f} {corr[np.triu_indices_from(corr, k=1)].mean():16.3f}")
```
```output
model          m    CV accuracy   validation   leaves per tree   rho (errors)
random forest  sqrt     0.9426       0.9461          260            0.285
random forest  57       0.9308       0.9382          151            0.392
extra trees    sqrt     0.9477       0.9493          702            0.271
extra trees    57       0.9430       0.9461          358            0.340
```

Extra Trees are at least as good as the random forest here: 0.9477 against 0.9426 in CV with `√p` (a tie, 0.5 points) and 0.9430 against 0.9308 with all 57 columns (1.2 points). Their trees are **more than twice as big** (about 700 leaves against 260), and their `ρ` is lower (0.271 against 0.285, and 0.340 against 0.392). In **speed**: `time_models.py` measures it on your computer (the times change on every run, so they are not printed here). In three timing runs on the author's computer, with 300 trees and `m = √p`, the fit times were **close**: Extra Trees were between 0.9 and 1.4 times as fast as the random forest (in one run they were slower). With **all 57 columns**, Extra Trees fit about **2 to 2.6 times** faster, because a random forest then scans every cut of every column. Predicting is **slower** for Extra Trees (about 1.5 to 2 times), because their trees are bigger.

**When Extra Trees are best:** many columns, noisy data, or when speed matters. **When not:** when there are few useful columns among many noisy ones, because random cuts waste many tries. In practice, try both: it costs one line.

**Quick check:** why is a single Extra Tree usually worse than a single tree, and the forest of them still good?

**Interview answer:**
> "Extra Trees pick a random cut for each column instead of the best cut, and use all rows. Each tree is a little weaker, but the trees are much more different, so the average has low variance. They usually fit faster than a random forest, because they do not search for the best cut."

---

## 10. The improve ladder: one tree → bagging → forest → tuned

Every version is scored by 5-fold CV on the training rows (the choice rule), and once on the validation rows (the check). V0 is the **linear baseline** from your class notes.

```python
from sklearn.ensemble import BaggingClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
grid = GridSearchCV(RandomForestClassifier(200, random_state=0, n_jobs=-1),
                    {"max_features": [2, 4, 7, 14], "min_samples_leaf": [1, 2, 4, 8]}, cv=cv).fit(X, y)
rows = [("V0 logistic regression (scaled)", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
        ("V1 one full tree", DecisionTreeClassifier(random_state=0)),
        ("V2 bagging, 200 trees", BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=0, n_jobs=-1)),
        ("V3 random forest, 200 trees", RandomForestClassifier(200, random_state=0, n_jobs=-1)),
        ("V4 forest, tuned by grid search", grid.best_estimator_),
        ("V5 extra trees, 200 trees", ExtraTreesClassifier(200, random_state=0, n_jobs=-1))]
print("version                            CV accuracy     validation")
for name, model in rows:
    folds = cross_val_score(model, X, y, cv=cv)
    print(f"{name:33s} {folds.mean():.4f} ± {folds.std():.4f}   {model.fit(X, y).score(X_val, y_val):.4f}")
print("best settings:", grid.best_params_)
```
```output
version                            CV accuracy     validation
V0 logistic regression (scaled)   0.9203 ± 0.0109   0.9271
V1 one full tree                  0.8938 ± 0.0040   0.8954
V2 bagging, 200 trees             0.9315 ± 0.0083   0.9366
V3 random forest, 200 trees       0.9426 ± 0.0108   0.9477
V4 forest, tuned by grid search   0.9467 ± 0.0110   0.9525
V5 extra trees, 200 trees         0.9464 ± 0.0095   0.9477
best settings: {'max_features': 2, 'min_samples_leaf': 1}
```

**Read it honestly.**
- **V1 to V3** is a real climb: 0.894 (one tree), 0.932 (bagging), 0.943 (forest). Bagging alone gives most of the gain. The random columns add 1 more point. The linear baseline V0 (0.920) is better than one tree and worse than all the forests.
- **V4 (tuned)** gains only **0.4 points** in CV over V3 (0.9467 against 0.9426), which is inside the noise (the standard error of one CV score is about 0.5 points). The grid found `max_features = 2` and the default leaf size 1. The grid result is **a little optimistic**, because we picked the best of 16 (Day 26).
- **V5, Extra Trees** with default settings is as good as V4, with no tuning.
- On the validation rows the forests are between 0.937 and 0.953, which is a spread of 10 rows. We **cannot say** which of V3, V4 and V5 is best. Bagging against the forest (0.937 against 0.948) is the clearest gap.

### Grid search and random search (from your class notes)
**Grid search** tests **every** combination: 4 × 4 = 16 combinations, 80 fits. **Random search** tests a **random sample** of combinations: 8 draws, 40 fits. It wins when there are many settings and only a few matter, because a grid wastes time on useless values.

```python
from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
space = {"max_features": randint(1, 15), "min_samples_leaf": randint(1, 9)}             # the same ranges as the grid
for seed in [0, 1, 2]:
    search = RandomizedSearchCV(RandomForestClassifier(200, random_state=0, n_jobs=-1), space, n_iter=8, cv=cv, random_state=seed).fit(X, y)
    print(f"draw {seed}: best {search.best_params_} CV {search.best_score_:.4f}")
```
```output
draw 0: best {'max_features': 6, 'min_samples_leaf': 1} CV 0.9450
draw 1: best {'max_features': 1, 'min_samples_leaf': 1} CV 0.9457
draw 2: best {'max_features': 3, 'min_samples_leaf': 2} CV 0.9410
```

With the same ranges, random search found **0.9410 to 0.9457** with half the fits, against **0.9467** for the grid. That is close, so it is a good deal when each fit is slow. The result depends on the draw (seed 2 was the weakest). With only two settings the grid is easy; with ten settings it is not.

**Quick check:** the grid search says the best `max_features` is 2. Is "2" the truth for all spam data?

**Interview answer:**
> "I climb a ladder: one tree, bagging, a random forest, then tuning the main settings, which are max_features and min_samples_leaf. I compare with CV and a linear baseline. The tuned gain is often small, inside the noise, so I do not over-tune."

---

## 11. Error analysis: where do the trees disagree?

A forest gives more than a class: the **vote share** says how many trees say "spam". We group the validation rows by the vote share.

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
forest = RandomForestClassifier(200, random_state=0, n_jobs=-1).fit(X, y)
share = forest.predict_proba(X_val)[:, 1]
pred = (share >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
print(f"real mail passed {tn}, false alarms {fp}, spam missed {fn}, spam caught {tp}   (Day 28, pruned tree: 353, 22, 28, 228)")
table = pd.DataFrame({"vote share": pd.cut(share, [-0.001, 0.1, 0.3, 0.7, 0.9, 1.0]), "wrong": pred != y_val}).groupby("vote share", observed=True)["wrong"].agg(["size", "sum"])
table["error rate"] = (table["sum"] / table["size"]).round(3)
print(table.rename(columns={"size": "rows", "sum": "wrong"}).to_string())
dataset, look = pd.DataFrame(X_val, columns=names), ["char_freq_exclamation", "capital_run_length_average"]
print("means of", look, "| false alarms:", dataset.loc[(pred == 1) & (y_val == 0), look].mean().round(2).tolist(),
      "| real mail passed:", dataset.loc[(pred == 0) & (y_val == 0), look].mean().round(2).tolist())
```
```output
real mail passed 364, false alarms 11, spam missed 22, spam caught 234   (Day 28, pruned tree: 353, 22, 28, 228)
               rows  wrong  error rate
vote share
(-0.001, 0.1]   258      2       0.008
(0.1, 0.3]       99      8       0.081
(0.3, 0.7]       54     19       0.352
(0.7, 0.9]       46      3       0.065
(0.9, 1.0]      174      1       0.006
means of ['char_freq_exclamation', 'capital_run_length_average'] | false alarms: [0.27, 5.7] | real mail passed: [0.09, 2.98]
```

- The forest has **11 false alarms and 22 missed spam**, against 22 and 28 for the pruned tree of Day 28 (the rows are the same validation rows).
- When the trees nearly all agree (share below 0.1 or above 0.9), the error rate is **under 1%**. In the middle band (0.3 to 0.7), the error rate is **35%**: 54 rows hold 19 of the 33 mistakes. So the **vote share is a useful confidence**. A mail system could send the middle band to a person. (Is the share a **calibrated** probability? Not necessarily. See Day 22.)
- The 11 false alarms are real e-mails with spam-like numbers (more `!` and capital letters). That is mostly a limit of the data, not of the forest.

**Quick check:** 40 trees of 100 say "spam". Is the mail spam? Would you trust the answer?

**Interview answer:**
> "I look at the vote share of the forest. Rows where almost all trees agree are almost always right, and rows with a split vote hold most of the errors. I can send those uncertain rows to a human, or calibrate the shares into probabilities."

---

## 12. Libraries, summary and the map of the day

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `RandomForestClassifier` | bagging + random columns at each split | a strong default for tables | `n_estimators` 100 to 500; `max_features="sqrt"`; set `random_state` |
| `ExtraTreesClassifier` | random cuts, all rows | many columns, speed | `bootstrap=False` by default, so no OOB score unless you set `bootstrap=True` |
| `BaggingClassifier` | bagging of **any** model | to bag a non-tree model | a stable model gains nothing |
| `oob_score=True`, `oob_score_` | the OOB accuracy | a quick check, no CV | needs `bootstrap=True`; few trees leave rows without OOB votes |
| `feature_importances_` | impurity importance | a first look | biased towards columns with many values |
| `permutation_importance` | the score drop when a column is shuffled | explaining a model | use held-out rows; correlated columns share the credit |
| `GridSearchCV`, `RandomizedSearchCV` | choose settings by CV | always for tuning | the best CV score is a little optimistic |
| `class_weight`, `min_samples_leaf`, `max_depth` | control tree size and class balance | noisy labels, rare classes (Day 21) | a forest with full trees needs no pruning |

```text
Many deep trees → each on a bootstrap sample → random columns at each question → average the votes
variance of the average = rho * sigma^2 + (1 - rho) * sigma^2 / B       (rho: how alike the trees are)
```

| Idea | One line |
|---|---|
| Bootstrap | n draws with replacement: 63.2% different rows, 36.8% out-of-bag |
| Variance of an average | `ρσ² + (1 − ρ)σ²/B`: more trees cannot go under `ρσ²` |
| Random columns | `m ≈ √p` per question: lower `ρ`, a little weaker trees |
| OOB | vote of the trees that did not see the row: close to CV |
| Number of trees | plateau after about 100 to 500; no overfitting from more trees |
| Importance | impurity is biased; permutation on held-out rows is better |
| Extra Trees | random cuts: faster, more different trees |
| Limits | big, slower than one tree, less readable than one tree |

**Done when:** you can explain `ρ` (the correlation between trees) and why choosing a random part of the columns at each split lowers it, using the table of section 5; and your forest from scratch is about as good as the library's (section 4).

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
