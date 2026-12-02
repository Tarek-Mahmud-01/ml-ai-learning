# Day 28 — A tree from scratch: overfitting and pruning

[← Day page](README.md)

On Day 27 you learned how one question is chosen. Today we **grow the whole tree** with that rule, see why a tree that is allowed to grow without limit **memorises**, and learn two ways to stop it: **limit it while it grows** (pre-pruning) or **cut it back afterwards** (post-pruning).

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [tree_tools.py](tree_tools.py): it holds the spam data split and the same tree code that you read in section 2.
**Your class notes** list the causes of overfitting, pre- and post-pruning, and the kinds of cross-validation. All are here (Day 26 teaches stratified cross-validation).

---

## 1. The idea: a full tree memorises

**A story.** One student learns the answers of 200 old exam questions **by heart**. Another student learns the **ideas**. On the old questions, the first scores 100%. On a new exam, the first one fails when a question changes a little.

**Definition:** **overfitting** means the model fits the **training rows** very well, including their noise, but is worse on **new rows**. **Underfitting** is the opposite: the model is too simple even for the training rows (Day 13).

A decision tree that may grow without limit keeps asking questions until every leaf is **pure**. It can do this unless two rows have exactly the same numbers but different classes, so it usually reaches almost 100% on the training rows. We use the spam e-mails (Day 26): 57 numbers for each e-mail, **spam = 1 is the positive class**. We remove the exact duplicate e-mails first, then split like Day 1. The test rows are not used.

```python
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from tree_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print(f"{len(y)} training rows, {len(y_val)} validation rows, {X.shape[1]} columns")
models = [("always 'not spam'", DummyClassifier(strategy="most_frequent")),
          ("full tree", DecisionTreeClassifier(random_state=0)),
          ("depth 6", DecisionTreeClassifier(max_depth=6, random_state=0))]
for name, model in models:
    folds = cross_val_score(model, X, y, cv=cv)
    model.fit(X, y)
    leaves = model.get_n_leaves() if hasattr(model, "get_n_leaves") else 1
    print(f"{name:17s} leaves {leaves:3d} | train {model.score(X, y):.4f} | CV {folds.mean():.4f} | validation {model.score(X_val, y_val):.4f}")
```
```output
2947 training rows, 631 validation rows, 57 columns
always 'not spam' leaves   1 | train 0.5996 | CV 0.5996 | validation 0.5943
full tree         leaves 208 | train 0.9990 | CV 0.8938 | validation 0.8954
depth 6           leaves  31 | train 0.9338 | CV 0.9084 | validation 0.9081
```

The full tree gets **almost every training row right**, and about **10 points less** on rows it has not seen. A small tree of depth 6 has a lower training score but a **higher** validation score. That gap between the training score and the new-row score is the sign of overfitting.

**What causes it** (from your class notes, and we test some of them later):

| Cause | Why it hurts |
|---|---|
| a tree that is too deep, with too many branches | the last questions fit single rows |
| a small training set | a few odd rows decide the questions |
| noisy labels or measurements | the tree learns the noise as if it were a rule |
| many useless columns | by luck, some of them separate a few rows |

**Quick check:** a tree gets 100% on the training rows and 82% on the validation rows. Is this overfitting? What would you try?

**Interview answer:**
> "A tree that is allowed to grow until every leaf is pure memorises the training data, so its training score is very high and its score on new rows is much lower. I limit its size or prune it, and I choose the size with cross-validation."

---

## 2. The tree from scratch

### The recursion
A tree is built by a **recursive** rule: a rule that uses itself on smaller pieces.

| Step | What happens |
|---|---|
| 1 | Count the classes of the rows in this node. |
| 2 | **Stop** and make a **leaf** if the node is pure, or a stop rule says halt. |
| 3 | Otherwise, find the best question (Day 27: the highest gain, over all columns and cuts). |
| 4 | Send the rows to a left and a right child, and do steps 1 to 4 for each child. |
| 5 | To predict, send a row down the questions, and take the biggest class of the leaf. |

**Stop rules** (see section 4): `max_depth` (how many questions in a row), `min_samples_leaf` (every leaf needs at least this many rows).

### By hand (made-up numbers)
Eight students: hours 1 to 8, and passed = 0, 0, 0, 1, 0, 1, 1, 1 (the student with 5 hours failed: noise).

| Node | Rows (hours) | [fail, pass] | Best question | Result |
|---|---|---|---|---|
| root | 1 to 8 | [4, 4] | hours ≤ 3.5 (gain 0.3; hours ≤ 5.5 ties, the first wins) | two children |
| left | 1, 2, 3 | [3, 0] | none: pure | **leaf** |
| right | 4 to 8 | [1, 4] | hours ≤ 5.5 (gain 0.12) | two children |
| right-left | 4, 5 | [1, 1] | hours ≤ 4.5 (gain 0.5) | two pure **leaves** |
| right-right | 6, 7, 8 | [0, 3] | none: pure | **leaf** |

The tree needs **two extra questions** only to put the one odd student (5 hours, failed) into its own leaf. That is memorising. With `min_samples_leaf = 2`, the node "4, 5" cannot be cut into leaves of one row, so it stays a leaf [1, 1].

### The code (about 50 lines)
```python
import numpy as np


def gini_from_counts(counts):
    n = counts.sum(axis=-1)
    p = counts / np.maximum(n, 1)[..., None]
    return 1 - np.sum(p ** 2, axis=-1)


def best_split(X, y, n_classes, min_leaf=1):
    """Best question over all columns: (column, cut, gain), or None."""
    n = len(y)
    onehot = np.eye(n_classes)[y]
    total = onehot.sum(axis=0)
    parent = gini_from_counts(total)
    n_left = np.arange(1, n)
    best = None
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs = X[order, j]
        left = np.cumsum(onehot[order], axis=0)[:-1]            # class counts left of each cut position
        weighted = (n_left * gini_from_counts(left) + (n - n_left) * gini_from_counts(total - left)) / n
        allowed = (xs[1:] != xs[:-1]) & (n_left >= min_leaf) & (n - n_left >= min_leaf)
        if allowed.any():
            gains = np.where(allowed, np.round(parent - weighted, 12), -1.0)    # rounding keeps ties as ties
            i = int(np.argmax(gains))                           # the first best cut of this column
            if gains[i] > 1e-12 and (best is None or gains[i] > best[2] + 1e-12):
                best = (j, (xs[i] + xs[i + 1]) / 2, float(gains[i]))
    return best


def grow(X, y, n_classes, max_depth=None, min_leaf=1, depth=0):
    node = {"counts": np.bincount(y, minlength=n_classes)}
    pure = node["counts"].max() == len(y)
    if not pure and (max_depth is None or depth < max_depth):
        split = best_split(X, y, n_classes, min_leaf)
        if split is not None:
            j, cut, _ = split
            left = X[:, j] <= cut
            node.update(feature=j, cut=cut,
                        left=grow(X[left], y[left], n_classes, max_depth, min_leaf, depth + 1),
                        right=grow(X[~left], y[~left], n_classes, max_depth, min_leaf, depth + 1))
    return node


def predict(tree, X):
    answers = []
    for row in X:
        node = tree
        while "feature" in node:
            node = node["left"] if row[node["feature"]] <= node["cut"] else node["right"]
        answers.append(int(np.argmax(node["counts"])))
    return np.array(answers)


def show(node, depth=0, side=""):
    pad = "    " * depth
    if "feature" not in node:
        print(f"{pad}{side}leaf [fail, pass] = {node['counts'].tolist()}")
    else:
        print(f"{pad}{side}hours <= {node['cut']}?")
        show(node["left"], depth + 1, "yes: ")
        show(node["right"], depth + 1, "no:  ")


hours = np.arange(1, 9, dtype=float).reshape(-1, 1)
passed = np.array([0, 0, 0, 1, 0, 1, 1, 1])
show(grow(hours, passed, 2))
print("with min_leaf = 2:")
small = grow(hours, passed, 2, min_leaf=2)
show(small)
print("answers:", predict(small, hours).tolist(), "| truth:", passed.tolist())
```
```output
hours <= 3.5?
    yes: leaf [fail, pass] = [3, 0]
    no:  hours <= 5.5?
        yes: hours <= 4.5?
            yes: leaf [fail, pass] = [0, 1]
            no:  leaf [fail, pass] = [1, 0]
        no:  leaf [fail, pass] = [0, 3]
with min_leaf = 2:
hours <= 3.5?
    yes: leaf [fail, pass] = [3, 0]
    no:  hours <= 5.5?
        yes: leaf [fail, pass] = [1, 1]
        no:  leaf [fail, pass] = [0, 3]
answers: [0, 0, 0, 0, 0, 1, 1, 1] | truth: [0, 0, 0, 1, 0, 1, 1, 1]
```

The first trick of the code is `np.cumsum`: after sorting a column, the class counts left of every possible cut come from **one** running sum, so all cuts of a column are scored at once. The tree is a nested dictionary: a leaf only has `counts`; a question also has `feature`, `cut`, `left` and `right`. These functions are saved in `tree_tools.py`.

### Compare with scikit-learn
```python
from sklearn.tree import DecisionTreeClassifier
from tree_tools import count_leaves, grow, predict, spam_split

X, y, X_val, y_val, _ = spam_split()
print("settings               | mine: leaves, validation | sklearn: leaves, validation | same answers")
for max_depth, min_leaf in [(6, 1), (8, 5), (None, 10), (None, 1)]:
    mine = grow(X, y, 2, max_depth, min_leaf)
    theirs = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf, random_state=0).fit(X, y)
    a, b = predict(mine, X_val), theirs.predict(X_val)
    print(f"depth {str(max_depth):4s} min_leaf {min_leaf:2d} | {count_leaves(mine):10d}, {(a == y_val).mean():.4f} | {theirs.get_n_leaves():12d}, {(b == y_val).mean():.4f} | {(a == b).mean():.4f}")
```
```output
settings               | mine: leaves, validation | sklearn: leaves, validation | same answers
depth 6    min_leaf  1 |         31, 0.9081 |           31, 0.9081 | 1.0000
depth 8    min_leaf  5 |         59, 0.9081 |           59, 0.9081 | 1.0000
depth None min_leaf 10 |         92, 0.9081 |           92, 0.9081 | 1.0000
depth None min_leaf  1 |        208, 0.9017 |          208, 0.8954 | 0.9746
```

With limits, my tree and scikit-learn's tree are **the same** (same leaves, same answers). Without limits (the last row), the two trees differ a little: when two questions have the **same** gain, they break the tie in a different way, and the scikit-learn cuts are stored as 32-bit numbers. The validation accuracy differs by less than 1 point, well inside the **2 points** that we asked for. (The map for today says: within 2%.) A check of the tie explanation: scikit-learn's own full tree, fitted with `random_state` 0 to 7, gets between 0.8859 and 0.9017 on these validation rows, so a gap of 0.6 points is inside its own spread.

**Quick check:** in the hand tree, which node makes the tree memorise, and what does `min_leaf = 2` do to it?

**Interview answer:**
> "A tree is built recursively: if the node is pure or a stop rule applies, make a leaf; otherwise pick the question with the best gain and build the same tree in each child. A leaf predicts its biggest class."

---

## 3. Measure: training and validation as the depth grows

We grow trees with `max_depth` = 1, 2, 3, and so on. For each, we look at three scores: the **training** rows, **5-fold cross-validation (CV)** on the training rows, and the **validation** rows. We choose by **CV**, because one validation set of 631 rows is noisy (one row is 0.16 points).

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from tree_tools import spam_split

X, y, X_val, y_val, _ = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("max_depth  leaves   train   CV (5 folds)    validation")
for depth in [1, 2, 3, 4, 6, 8, 10, 12, 15, 20, None]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y)
    folds = cross_val_score(DecisionTreeClassifier(max_depth=depth, random_state=0), X, y, cv=cv)
    print(f"{str(depth):9s}  {tree.get_n_leaves():5d}   {tree.score(X, y):.4f}  {folds.mean():.4f} ± {folds.std():.4f}   {tree.score(X_val, y_val):.4f}")
```
```output
max_depth  leaves   train   CV (5 folds)    validation
1              2   0.7910  0.7899 ± 0.0180   0.7845
2              4   0.8704  0.8690 ± 0.0137   0.8590
3              8   0.8972  0.8873 ± 0.0126   0.8811
4             13   0.9125  0.8985 ± 0.0133   0.8954
6             31   0.9338  0.9084 ± 0.0120   0.9081
8             61   0.9528  0.9084 ± 0.0125   0.9128
10            92   0.9657  0.9043 ± 0.0135   0.9128
12           128   0.9776  0.9050 ± 0.0084   0.9223
15           156   0.9881  0.8972 ± 0.0110   0.9113
20           182   0.9942  0.8958 ± 0.0118   0.9081
None         208   0.9990  0.8938 ± 0.0040   0.8954
```

![Accuracy against the depth of the tree](plots/depth_curve.png)

- The **training** accuracy rises at every step, up to 0.999.
- The **CV** accuracy rises until depth 6 (and about 8) and then **falls**. Deeper trees fit the training rows better and new rows worse. That is overfitting.
- The **validation** accuracy follows the CV curve, but it is noisy. Its highest value is at depth 12 (0.9223). If we chose the depth by looking at it, we would follow the noise: that is a mild form of leakage. We keep the validation rows for **checking** the choice that CV made.

**The kinds of cross-validation in your notes.** *K-fold*: K parts, each used once as the test part. *Stratified K-fold*: every part keeps the class shares (we use it, Day 26). *Leave-one-out*: K = the number of rows, so n fits (slow). *Repeated K-fold*: K-fold again with new random parts. *Time-series CV*: always train on the past and test on the future.

**When it is a bad choice:** a depth chosen only by the training score would be (almost) the biggest one. You must score on rows the tree has not seen.

**Quick check:** why do we choose the depth with CV and not with the training score?

**Interview answer:**
> "I plot the training score and the cross-validated score against the tree depth. The training score keeps rising, but the CV score peaks and then falls. I choose the depth near the peak."

---

## 4. Pre-pruning: stop the tree early

**Definition:** **pre-pruning** limits the tree **while it grows**, with stop rules.

| Setting | What it does | Careful |
|---|---|---|
| `max_depth` | no more than this many questions in a row | too small: underfits |
| `min_samples_leaf` | every leaf keeps at least this many training rows | a small leaf is a weak guess; a big one blurs a rare class |
| `min_samples_split` | a node with fewer rows is not cut | similar to the rule above |
| `min_impurity_decrease` | a question must gain at least this much | the scale depends on the impurity |
| `max_leaf_nodes` | grow only to this many leaves | |

**Good:** simple, fast, and the tree is small from the start. **Bad:** it can stop **too early**. A question that gains nothing now may be followed by a question that gains a lot (the "horizon" problem). We search two settings together with `GridSearchCV` (Day 26), with the same folds as before.

```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from tree_tools import spam_split

X, y, X_val, y_val, _ = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
grid = {"max_depth": [3, 5, 6, 8, 12, None], "min_samples_leaf": [1, 3, 5, 10, 20, 40]}
search = GridSearchCV(DecisionTreeClassifier(random_state=0), grid, cv=cv).fit(X, y)
table = sorted(zip(search.cv_results_["mean_test_score"], search.cv_results_["params"]), key=lambda pair: -pair[0])
print(f"best 5 of {len(table)} settings (CV accuracy on the training rows)")
for score, params in table[:5]:
    print(f"  {score:.4f}  {params}")
print("best settings:", search.best_params_, "| validation accuracy", round(search.score(X_val, y_val), 4))
```
```output
best 5 of 36 settings (CV accuracy on the training rows)
  0.9084  {'max_depth': 6, 'min_samples_leaf': 1}
  0.9084  {'max_depth': 8, 'min_samples_leaf': 1}
  0.9050  {'max_depth': 12, 'min_samples_leaf': 1}
  0.9046  {'max_depth': 6, 'min_samples_leaf': 3}
  0.9026  {'max_depth': 8, 'min_samples_leaf': 3}
best settings: {'max_depth': 6, 'min_samples_leaf': 1} | validation accuracy 0.9081
```

On this data, a bigger `min_samples_leaf` did **not** help: the best settings use `min_samples_leaf = 1`, and depth 6 and depth 8 are tied. The depth alone does the job. A leaf-size rule helps more when the labels are noisy; you test it in `dataset_practice.md`.

**Quick check:** a tree with `min_samples_leaf = 50` has a leaf with 60 spam and 3 not-spam rows. Could it have a leaf with 5 rows?

**Interview answer:**
> "Pre-pruning stops the tree while it grows, with limits such as max depth or minimum samples per leaf. It is simple and fast, but it can stop too early. I choose the limits with cross-validation."

---

## 5. Post-pruning: grow big, then cut back

**Definition:** **post-pruning** first grows the **full** tree, then removes the branches that are not worth their size. The best-known method is **cost-complexity pruning** (from CART, short for "Classification And Regression Trees"). It is the "post-pruning" of your class notes.

```text
R_α(T) = R(T) + α · |T|
```

`T` is a tree. `|T|` is its **number of leaves**. `R(T)` is the **error** of the tree on the training rows: in scikit-learn, the total impurity of the leaves, each weighted by its share of the rows. `α` (alpha, `ccp_alpha`) is the **price of one leaf**, a number you choose. The tree with the smallest `R_α` wins.

- `α = 0`: leaves are free, so the full tree wins.
- Very large `α`: every leaf is expensive, so a single leaf wins.
- In between: a leaf must reduce the error by more than `α` to stay.

### How the cutting works (weakest link)
For each inner node `t`, a subtree `T_t` hangs below it. If we replace the subtree by one leaf, the error rises from `R(T_t)` to `R(t)`, and we save `|T_t| − 1` leaves. The **cost for each saved leaf** is

```text
α(t) = ( R(t) − R(T_t) ) ÷ ( |T_t| − 1 )
```

We cut the node with the **smallest** `α(t)` first (the weakest link), then repeat. This gives a **path** of smaller and smaller trees.

### By hand: the eight students
The full tree has 4 leaves, all pure, so `R(T) = 0`. We weight by the share of the rows: `R(t) = (rows in t ÷ 8) × Gini(t)`.

| Node | R(t) | R(T_t) | Leaves of T_t | α(t) |
|---|---|---|---|---|
| "hours 4, 5" (2 rows, Gini 0.5) | 2/8 × 0.5 = 0.125 | 0 | 2 | 0.125 ÷ 1 = **0.125** |
| "hours 4 to 8" (5 rows, Gini 0.32) | 5/8 × 0.32 = 0.2 | 0 | 3 | 0.2 ÷ 2 = **0.1** |
| root (8 rows, Gini 0.5) | 0.5 | 0 | 4 | 0.5 ÷ 3 = **0.1667** |

The smallest is **0.1**, at the node "hours 4 to 8": it is cut first, and the odd student disappears with it. The tree now has 2 leaves, and `R = 5/8 × 0.32 = 0.2`. For the root: `α = (0.5 − 0.2) ÷ (2 − 1) = 0.3`. So the path is α = 0.1 and 0.3. Now `R_α` for the three trees:

| Tree | R(T) | α = 0.05 | α = 0.2 | α = 0.4 |
|---|---|---|---|---|
| full, 4 leaves | 0 | 0 + 4 × 0.05 = **0.2** | 0.8 | 1.6 |
| 2 leaves | 0.2 | 0.3 | 0.2 + 0.4 = **0.6** | 1.0 |
| 1 leaf | 0.5 | 0.55 | 0.7 | 0.5 + 0.4 = **0.9** |

The winner (bold) moves from 4 leaves to 2 leaves to 1 leaf as α grows. scikit-learn should agree:

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

hours = np.arange(1, 9).reshape(-1, 1)
passed = np.array([0, 0, 0, 1, 0, 1, 1, 1])
full = DecisionTreeClassifier(random_state=0).fit(hours, passed)
print("alphas where the tree gets smaller:", full.cost_complexity_pruning_path(hours, passed).ccp_alphas.round(4).tolist())
for alpha in [0.05, 0.2, 0.4]:
    tree = DecisionTreeClassifier(ccp_alpha=alpha, random_state=0).fit(hours, passed)
    print(f"alpha {alpha}: number of leaves = {tree.get_n_leaves()}")
```
```output
alphas where the tree gets smaller: [0.0, 0.1, 0.3]
alpha 0.05: number of leaves = 4
alpha 0.2: number of leaves = 2
alpha 0.4: number of leaves = 1
```

### On the spam data: choose α with CV
The full spam tree has a path of 110 alphas. For each one (except the last, which leaves a single leaf) we measure the 5-fold CV score. We take two choices: the **best** CV score, and the **simplest tree** whose CV score is within one standard error of the best (the rule of Day 26).

```python
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from tree_tools import spam_split

X, y, X_val, y_val, _ = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
alphas = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X, y).ccp_alphas[:-1]
means, ses = [], []
for alpha in alphas:
    s = cross_val_score(DecisionTreeClassifier(ccp_alpha=alpha, random_state=0), X, y, cv=cv)
    means.append(s.mean())
    ses.append(s.std(ddof=1) / np.sqrt(len(s)))
best = int(np.argmax(means))
line = means[best] - ses[best]
simplest = max(i for i in range(len(alphas)) if means[i] >= line)       # the biggest alpha above the line
print(f"{len(alphas)} alphas; the one-standard-error line is {line:.4f}")
print("choice               alpha       leaves  train   CV      validation")
for name, i in [("no pruning", 0), ("best CV", best), ("simplest above line", simplest)]:
    tree = DecisionTreeClassifier(ccp_alpha=alphas[i], random_state=0).fit(X, y)
    print(f"{name:20s} {alphas[i]:.8f}  {tree.get_n_leaves():5d}  {tree.score(X, y):.4f}  {means[i]:.4f}  {tree.score(X_val, y_val):.4f}")
```
```output
109 alphas; the one-standard-error line is 0.9044
choice               alpha       leaves  train   CV      validation
no pruning           0.00000000    208  0.9990  0.8938  0.8954
best CV              0.00080990     64  0.9650  0.9108  0.9208
simplest above line  0.00150688     29  0.9342  0.9067  0.9113
```

![Accuracy against the number of leaves after pruning](plots/prune_path.png)

The CV curve is **flat** from about 30 to 120 leaves (always between 0.900 and 0.911), so the exact α is not critical. (In the picture, the CV trees use the same α, so their sizes differ a little from the sizes on the x axis.) Pruning from 208 to 64 leaves lifted the CV score by about 1.7 points and the validation score by about 2.5 points. That is a real gain, but not a huge one.

**Pre or post?** Pre-pruning is faster and simpler. Post-pruning looks at the **whole** tree before it decides, so it can keep a weak question that leads to a strong one. It costs more time (you grow the full tree first). Both need a number chosen by CV.

**Quick check:** α is raised from 0.001 to 0.01. Does the pruned tree get more or fewer leaves?

**Interview answer:**
> "Cost-complexity pruning grows the full tree, then minimises error plus alpha times the number of leaves. A larger alpha gives a smaller tree. I choose alpha with cross-validation, and sometimes the simplest tree within one standard error of the best."

---

## 6. The improve ladder

CV is the choice rule; validation is the check. Every number comes from the outputs above (V1 to V3: section 1; V4 and V5: section 5).

| Version | What changed | Leaves | CV | Validation |
|---|---|---|---|---|
| V1 | always "not spam" | 1 | 0.5996 | 0.5943 |
| V2 | full tree | 208 | 0.8938 | 0.8954 |
| V3 | depth limited to 6 (pre-pruning) | 31 | 0.9084 | 0.9081 |
| V4 | pruned, best CV alpha (post-pruning) | 64 | 0.9108 | 0.9208 |
| V5 | pruned, simplest tree within one SE | 29 | 0.9067 | 0.9113 |

Both kinds of pruning beat the full tree by 1.3 to 2.5 points on the validation rows. V4 and V3 differ by only 0.24 points in CV (the standard error of one CV score is about 0.6 points), and 8 rows in the validation rows. So **we cannot say that post-pruning is better than a depth limit here**. V5 is the smallest tree, almost as good as the others, and the easiest to read.

---

## 7. Error analysis and the instability of trees

We take the pruned tree of V4 (we write α as 0.00081, which gives the same 64 leaves).

```python
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from tree_tools import spam_split

X, y, X_val, y_val, names = spam_split()
tree = DecisionTreeClassifier(ccp_alpha=0.00081, random_state=0).fit(X, y)
tn, fp, fn, tp = confusion_matrix(y_val, tree.predict(X_val)).ravel()
print(f"{tree.get_n_leaves()} leaves | real mail passed {tn}, false alarms {fp}, spam missed {fn}, spam caught {tp}")
node = tree.tree_


def question(i):
    return f"{names[node.feature[i]]} <= {node.threshold[i]:.2f}"


print("first question:", question(0), "| then, if yes:", question(node.children_left[0]), "| if no:", question(node.children_right[0]))
top = sorted(zip(tree.feature_importances_, names), reverse=True)[:3]
print("columns with the largest share of the impurity drop:", [(name, round(float(share), 3)) for share, name in top])
```
```output
64 leaves | real mail passed 353, false alarms 22, spam missed 28, spam caught 228
first question: char_freq_dollar <= 0.06 | then, if yes: word_freq_remove <= 0.06 | if no: word_freq_hp <= 0.40
columns with the largest share of the impurity drop: [('char_freq_dollar', 0.373), ('word_freq_remove', 0.204), ('char_freq_exclamation', 0.088)]
```

- **22 false alarms** (a real e-mail marked as spam) and **28 missed spam**. A false alarm usually costs more in a real mail system, so Day 22's threshold idea applies.
- The first questions are about `$` signs and the word "remove". These are plausible spam signs, but remember Day 26: this data comes from one company's mail, so the questions may not fit other mail.

**Draw the tree.** `plot_tree(tree, max_depth=2, feature_names=names, class_names=["not spam", "spam"], filled=True)` draws a tree (`make_plots.py` makes the picture). A tree with 64 leaves does not fit on a page, so `max_depth=2` draws only the first three levels, and `(...)` marks a branch that is not drawn. Each box shows the question, the number of training rows (`samples`), the rows of each class (`value = [not spam, spam]`) and the biggest class. The colour is deeper when one class is clearer.

![The top of the pruned spam tree](plots/pruned_tree_top.png)

**Trees are unstable.** Take a random half of the training rows, and the other half, and fit one tree on each. Do the two trees agree on the validation rows?

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from tree_tools import spam_split

X, y, X_val, y_val, names = spam_split()
order = np.random.default_rng(0).permutation(len(y))
halves = [order[:len(y) // 2], order[len(y) // 2:]]
settings = [("full tree", {}), ("depth 6", {"max_depth": 6}), ("pruned (alpha 0.00081)", {"ccp_alpha": 0.00081})]
print("model                  same answer on validation rows | first question of each tree")
for name, options in settings:
    a, b = [DecisionTreeClassifier(random_state=0, **options).fit(X[h], y[h]) for h in halves]
    agree = (a.predict(X_val) == b.predict(X_val)).mean()
    print(f"{name:22s} {agree:20.4f}           | {names[a.tree_.feature[0]]} / {names[b.tree_.feature[0]]}")
```
```output
model                  same answer on validation rows | first question of each tree
full tree                            0.8637           | word_freq_remove / char_freq_dollar
depth 6                              0.9445           | word_freq_remove / char_freq_dollar
pruned (alpha 0.00081)               0.8954           | word_freq_remove / char_freq_dollar
```

Two trees from two halves of the same data **disagree on about 6 to 14 rows out of 100**, and even the **first question** is different. The depth-limited tree is the most stable of the three. This **high variance** is the main weakness of a single tree, and the reason for Random Forest (Day 29): average many trees to cancel the noise.

**Quick check:** the two trees from the two halves have a different first question. Does this mean that one of them is wrong?

**Interview answer:**
> "A single tree has high variance: a small change in the training rows can change even the first question. Pruning reduces it, and ensembles such as Random Forest reduce it much more."

---

## 8. Pros and cons of decision trees

| Pros | Cons |
|---|---|
| easy to read and to explain (a flowchart) | overfits when it is allowed to grow (this day) |
| no scaling needed (Day 27) | unstable: high variance (section 7) |
| mixes numbers and (encoded) categories | boundaries are **rectangles** parallel to the axes: a diagonal line needs many questions |
| finds curves and interactions without help | a regression tree gives **steps**, and cannot predict outside the range it has seen |
| fast to predict | greedy: the best question now, not the best tree |
| few settings | impurity importance can mislead (Day 27) |

**When to choose a tree:** when you need a model that a person can read, or as the **building block** of forests and boosting (Days 29 to 33). **When not:** when you need the best accuracy alone and have no ensemble, or the true boundary is a smooth diagonal line (a model such as logistic regression, Days 17 to 19, may fit it with far fewer numbers).

**Quick check:** a regression tree is trained on flats that cost 50,000 to 500,000. What is the highest price it can predict for a new, much bigger flat?

**Interview answer:**
> "Trees are easy to read, need no scaling and handle non-linear patterns, but a single tree overfits and is unstable. I prune it, and I use ensembles when accuracy matters more than readability."

---

## 9. Libraries and day summary

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `max_depth`, `min_samples_leaf`, `max_leaf_nodes` | pre-pruning | always set at least one | choose by CV, not by the training score |
| `ccp_alpha` | post-pruning (cost-complexity) | you want a pruned tree | alpha is on the scale of the impurity; the path depends on the training rows |
| `cost_complexity_pruning_path` | the alphas of the path | before choosing alpha | the last alpha gives a single leaf |
| `GridSearchCV`, `cross_val_score` | choose settings | always | the best CV score is a little optimistic (Day 26) |
| `get_n_leaves`, `get_depth` | the size of the tree | to report the size | |

**Remember:** a full tree memorises · choose the size by CV · pre-pruning stops early, post-pruning cuts later · a larger alpha gives a smaller tree · one tree is unstable.

**Done when:** your tree gets within 2 points of scikit-learn's tree (section 2), you can compute the α(t) of a small tree by hand, and you can explain the training, CV and validation curves aloud.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
