# Day 33 — Stacking, voting and blending (Checkpoint B3: the tabular benchmark)

[← Day page](README.md)

In Part 3 you built one model at a time. Today you **combine** models, and then you put **all of them** into one fair contest. This is the end of Part 3, so the day has two halves: sections 1 to 6 teach three ways to combine models, and sections 7 and 8 are **Checkpoint B3**: a benchmark table with every classifier of Days 4 to 33, and an API that serves the one we choose.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [ens_tools.py](ens_tools.py): it holds the data split, the folds and the list of models. Sections 3, 6 and 7 take a few minutes.
**Data:** the spam e-mails of Days 26 and 28 (57 numbers for each e-mail, **spam = 1 is the positive class**), with the Day 1 split after the exact duplicates are removed: 2,947 training and 631 validation rows. **The test rows are not used today.**

---

## 1. The idea: a team of different models

**A story.** Three doctors look at the same X-ray. Each is right 70 times in 100. If they make **different** mistakes, the majority of the three is right more often than any one. If they were trained in the same school and make the **same** mistakes, the majority is no better.

**Definition:** an **ensemble** combines the answers of several models. Three ways:

| Way | How the answers are combined | Who learns the weights |
|---|---|---|
| **Voting** | each model votes for a class (**hard**), or the probabilities are averaged (**soft**) | nobody: all votes count the same, or you choose the weights |
| **Blending** | `ŷ = Σ wₘ · ŷₘ`: a weighted sum of the answers | a small model, on a **hold-out part** of the training rows |
| **Stacking** | a **meta-learner** takes the answers of the models as its inputs | the meta-learner, on **out-of-fold** answers (section 4) |

```text
voting:    ŷ = argmax over classes c of  Σ wₘ · 1[ŷₘ = c]        (1[...] is 1 if the model m says c, else 0)
blending:  ŷ = Σ wₘ · ŷₘ                                          (ŷₘ = the probability from model m)
```

**By hand: why it can work.** Three voters, each right with chance 0.7, **and independent**. The majority is right if 2 or 3 are right:

```text
P = 3 × 0.7² × 0.3  +  0.7³  =  0.441 + 0.343  =  0.784
```

```python
from math import comb


def majority_right(p, n):
    """Chance that more than half of n voters are right, if each is right with chance p and the errors are independent."""
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n // 2 + 1, n + 1))


for p, n in [(0.7, 3), (0.7, 5), (0.7, 11), (0.6, 5), (0.5, 11)]:
    print(f"each voter right {p:.0%}, {n:2d} voters: the majority is right {majority_right(p, n):.4f}")
```
```output
each voter right 70%,  3 voters: the majority is right 0.7840
each voter right 70%,  5 voters: the majority is right 0.8369
each voter right 70%, 11 voters: the majority is right 0.9218
each voter right 60%,  5 voters: the majority is right 0.6826
each voter right 50%, 11 voters: the majority is right 0.5000
```

Three voters give 0.784, five 0.837, eleven 0.922. Voters who are right only 50% of the time give nothing, however many. And the whole calculation needs **independent errors**. If all voters make the same mistakes, the majority is right 70% of the time: no gain. Section 3 measures how independent real models are: far less than we would like.

**When it is a good choice:** you have several models that are about equally good and make different mistakes, and you can pay for several models at run time. **A bad choice:** one model is far better than the rest, or the models are close copies of each other.

**Quick check:** five independent voters are each right 60% of the time. Is the majority right more or less than 60%? Calculate it (the block above gives the answer).

**Interview answer:**
> "An ensemble combines several models. If their errors are different, the combined answer is better than each one, as in a majority vote of independent voters. If they make the same mistakes, there is no gain."

---

## 2. Voting: hard and soft

**Definition:** in a **hard** vote, each model says a class and the class with most votes wins. In a **soft** vote, we average the **probabilities** and take the class with the biggest average. A soft vote uses more information: a model that says 0.51 counts less than one that says 0.99.

**By hand,** one e-mail, three models say P(spam) = 0.90, 0.40 and 0.45:
- hard: spam, not spam, not spam → **not spam** (1 vote of 3).
- soft: (0.90 + 0.40 + 0.45) ÷ 3 = 0.5833 → **spam**.

The two can disagree. With three members we chose **one model from each family**, by family and not by a search over scores (a search over all combinations always finds some that look better on these folds, and part of that gain is luck). We did look at the scores of some other combinations while we explored, so even this choice is not completely clean: an RBF **SVM** (Day 25, on log-and-scaled numbers as in Day 26), **extra trees** (Day 29) and **LightGBM** (Day 32).

```python
import numpy as np
from sklearn.ensemble import VotingClassifier
from ens_tools import base_models, spam_split

p = np.array([0.90, 0.40, 0.45])                       # one e-mail: the three models say P(spam) = 0.90, 0.40, 0.45
print("by hand: hard vote", int((p > 0.5).sum() >= 2), "| soft vote: mean", round(p.mean(), 4), "->", int(p.mean() > 0.5), "(1 = spam)")

X, y, X_val, y_val, _ = spam_split()
members = [model.fit(X, y) for _, model in base_models()]
hard = (np.column_stack([m.predict(X_val) for m in members]).sum(axis=1) >= 2).astype(int)
soft = (np.column_stack([m.predict_proba(X_val)[:, 1] for m in members]).mean(axis=1) > 0.5).astype(int)
for (name, _), m in zip(base_models(), members):
    print(f"member {name:12s} validation accuracy {(m.predict(X_val) == y_val).mean():.4f}")
for how, mine in [("hard", hard), ("soft", soft)]:
    library = VotingClassifier(base_models(), voting=how).fit(X, y).predict(X_val)
    print(f"{how} vote: validation accuracy {(mine == y_val).mean():.4f} | same answers as VotingClassifier: {np.array_equal(mine, library)}")
```
```output
by hand: hard vote 0 | soft vote: mean 0.5833 -> 1 (1 = spam)
member svm          validation accuracy 0.9429
member extra trees  validation accuracy 0.9493
member lightgbm     validation accuracy 0.9556
hard vote: validation accuracy 0.9509 | same answers as VotingClassifier: True
soft vote: validation accuracy 0.9540 | same answers as VotingClassifier: True
```

My own votes, written with NumPy, give the **same answers** as `VotingClassifier`. Both votes are about the level of the best member (LightGBM, 0.9556). With 631 rows, one row is 0.16 points: all these differences are 1 to 8 rows.

**When to use which:** hard when the models give only classes. Soft when they give good probabilities (Day 22): it is usually better, but a model with bad probabilities can spoil the average. `weights=[...]` lets you trust a model more.

**Quick check:** the three models say 0.55, 0.55 and 0.10. What do the hard vote and the soft vote say?

**Interview answer:**
> "In hard voting each model votes for a class and the majority wins. In soft voting I average the probabilities and take the largest. Soft voting uses the confidence of each model, so it is usually better, if the probabilities are reasonable."

---

## 3. Measure: how different are the mistakes, and what is the gain?

**Error correlation.** For each model and row, write 1 if the model is **wrong** and 0 if it is right. The Pearson correlation (Day 3) of these two lists, for two models, is their **error correlation**: 1 means "wrong on exactly the same rows", 0 means "unrelated mistakes". We use **out-of-fold** predictions (`cross_val_predict`): each row is predicted by a model that did not train on it. We compare two teams: our three **different families**, and **three kinds of trees** (Day 29, 29 and 31).

```python
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import cross_val_predict
from ens_tools import base_models, folds, spam_split

X, y, _, _, _ = spam_split()
teams = {"different families": base_models(),
         "three kinds of trees": [("forest", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=4)),
                                  ("extra trees", ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=4)),
                                  ("gradient boosting", GradientBoostingClassifier(random_state=0))]}
for team, members in teams.items():
    oof = {name: cross_val_predict(m, X, y, cv=folds(), method="predict_proba")[:, 1] for name, m in members}   # out-of-fold P(spam)
    wrong = {name: (p > 0.5) != y for name, p in oof.items()}
    names = list(oof)
    print(team)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            print(f"   error correlation {a} / {b}: {np.corrcoef(wrong[a], wrong[b])[0, 1]:.2f}")
    for name, p in [*oof.items(), ("soft vote of the three", np.mean(list(oof.values()), axis=0))]:
        print(f"   {name:24s} accuracy {accuracy_score(y, p > 0.5):.4f}, log loss {log_loss(y, p):.4f}")
```
```output
different families
   error correlation svm / extra trees: 0.66
   error correlation svm / lightgbm: 0.61
   error correlation extra trees / lightgbm: 0.71
   svm                      accuracy 0.9386, log loss 0.1753
   extra trees              accuracy 0.9477, log loss 0.2471
   lightgbm                 accuracy 0.9437, log loss 0.1710
   soft vote of the three   accuracy 0.9494, log loss 0.1546
three kinds of trees
   error correlation forest / extra trees: 0.77
   error correlation forest / gradient boosting: 0.78
   error correlation extra trees / gradient boosting: 0.66
   forest                   accuracy 0.9427, log loss 0.2176
   extra trees              accuracy 0.9477, log loss 0.2471
   gradient boosting        accuracy 0.9396, log loss 0.1716
   soft vote of the three   accuracy 0.9467, log loss 0.1727
```

- The error correlation is **0.61 to 0.71** between the families, and **0.66 to 0.78** among the trees. These are **high**. Even an SVM and a tree model are wrong on many of the **same e-mails**: the hard ones (an odd real e-mail, a quiet spam). So we are far from the independent voters of section 1.
- The trees are a little **more alike** (up to 0.78), so a team of trees gains less. The vote of the three trees does **not** beat extra trees alone in accuracy (0.9467 against 0.9477). The vote of the three different families does (0.9494), but only by 0.17 points: 5 rows of 2,947.
- The gain is clearer in the **log loss** (Day 20): 0.1546 for the vote against 0.1710 for the best member by that measure, LightGBM. An average of probabilities is **smoother**: a confident mistake of one member is softened by the other two.

**The gain of an ensemble** = the ensemble's score minus the score of the **best member**. Always compute it. Many ensembles are slower, bigger and harder to explain, and the gain may be tiny.

**Quick check:** two models are wrong on the same 40 rows, and each is right on all the others. What is their error correlation? Would you combine them?

**Interview answer:**
> "I measure the correlation of the errors of the members, from out-of-fold predictions. If it is high, voting gives little. The gain over the best single model is the number that decides if the ensemble is worth its cost."

---

## 4. Stacking, and why the predictions must be out-of-fold

**Definition:** in **stacking**, the answers of the members become the **inputs** of a second model, the **meta-learner**, which learns how much to trust each member (and when). **Steps:**

| Step | What happens | Who | How |
|---|---|---|---|
| 1 | each member predicts every training row **out of fold**: the row is predicted by a copy of the member that did not train on it | `cross_val_predict` | 5 folds: 5 copies, one per fold |
| 2 | the meta-learner learns from these honest predictions: inputs = one column for each member, target = the true class | `LogisticRegression` | `fit(oof, y)` |
| 3 | the members are refitted on **all** training rows | `fit` | for new rows |
| 4 | for a new row: the members predict, and the meta-learner combines | `predict` | |

```python
import numpy as np
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from ens_tools import base_models, folds, spam_split

X, y, X_val, y_val, _ = spam_split()
members = base_models()
# Step 1: out-of-fold predictions. Every training row is predicted by a model that did NOT see it.
oof = np.column_stack([cross_val_predict(m, X, y, cv=folds(), method="predict_proba")[:, 1] for _, m in members])
# Step 2: the meta-learner learns how much to trust each member, from these honest predictions.
meta = LogisticRegression().fit(oof, y)
# Step 3: the members are refitted on ALL training rows. For new rows: members first, then the meta-learner.
fitted = [m.fit(X, y) for _, m in members]
mine = meta.predict_proba(np.column_stack([m.predict_proba(X_val)[:, 1] for m in fitted]))[:, 1]

library = StackingClassifier(base_models(), final_estimator=LogisticRegression(), cv=folds(), stack_method="predict_proba").fit(X, y)
print("weights of the meta-learner (svm, extra trees, lightgbm):", meta.coef_.round(2).tolist()[0])
print("my stack and StackingClassifier give the same probabilities:", np.allclose(mine, library.predict_proba(X_val)[:, 1], atol=1e-6))
print(f"validation accuracy {((mine > 0.5) == y_val).mean():.4f}")
```
```output
weights of the meta-learner (svm, extra trees, lightgbm): [2.05, 4.2, 2.06]
my stack and StackingClassifier give the same probabilities: True
validation accuracy 0.9556
```

My three-step stack gives **the same probabilities** as `StackingClassifier`. The meta-learner's weights (2.05, 4.20, 2.06) are the coefficients of a logistic regression on the three probabilities. They are **not** shares that add up to 1, and they are not a plain "trust" score. Extra trees gets the biggest weight because its probabilities are the least extreme (fewer of them are close to 0 or 1), so it needs a bigger weight for the same push. The two-member blend of section 5, whose weights stay between 0 and 1, gives extra trees only 0.1.

**Why out-of-fold?** A member that has already **seen** a row predicts it too well (a deep tree remembers it). If the meta-learner learns from such predictions, it trusts the memorising member too much. We test it with a calm member (logistic regression) and a member that memorises (a tree without a depth limit):

```python
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from ens_tools import folds, scaled, spam_split

X, y, X_val, y_val, _ = spam_split()
pair = [scaled(LogisticRegression(max_iter=5000)), DecisionTreeClassifier(random_state=0)]       # a calm model and a model that memorises
fitted = [clone(m).fit(X, y) for m in pair]
val = np.column_stack([m.predict_proba(X_val)[:, 1] for m in fitted])
inside = np.column_stack([m.predict_proba(X)[:, 1] for m in fitted])                               # WRONG: rows that the models have already seen
outside = np.column_stack([cross_val_predict(m, X, y, cv=folds(), method="predict_proba")[:, 1] for m in pair])
print("accuracy on the rows the members were trained on:", [round(float((m.predict(X) == y).mean()), 4) for m in fitted],
      "| out-of-fold:", [round(float(((outside[:, j] > 0.5) == y).mean()), 4) for j in range(2)])
for name, Z in [("out-of-fold predictions", outside), ("in-sample predictions", inside)]:
    meta = LogisticRegression().fit(Z, y)
    p = meta.predict_proba(val)[:, 1]
    print(f"{name:24s} weights (logistic, tree) {meta.coef_.round(2).tolist()[0]} | validation accuracy {((p > 0.5) == y_val).mean():.4f}, log loss {log_loss(y_val, p):.4f}")
```
```output
accuracy on the rows the members were trained on: [0.9389, 0.999] | out-of-fold: [0.9359, 0.8938]
out-of-fold predictions  weights (logistic, tree) [5.73, 1.54] | validation accuracy 0.9493, log loss 0.1577
in-sample predictions    weights (logistic, tree) [2.81, 8.49] | validation accuracy 0.8970, log loss 0.3931
```

- A full tree has **0.999** accuracy on its own training rows but only **0.894** on rows it has not seen. In-sample predictions hide this.
- With in-sample predictions the meta-learner gives the tree the **biggest** weight (8.49 against 2.81). On new rows its accuracy falls to **0.897**, the tree's own level, and the log loss more than doubles (0.393 against 0.158).
- With out-of-fold predictions the weights are 5.73 for logistic regression and 1.54 for the tree, and the validation accuracy is **0.9493**.
- This is **leakage** (Day 21): the meta-learner learned from answers that were too good. Remember it for any "second-level" model.

**When to use stacking:** you have a few strong, different members and enough rows. **A bad choice:** tiny data, or a meta-learner that is too flexible. Keep it simple (a logistic regression), because the meta-learner has few rows of few columns to learn from.

**Quick check:** why do we refit the members on all training rows in step 3, when the meta-learner learned from out-of-fold copies?

**Interview answer:**
> "In stacking, a meta-learner takes the members' predictions as input. Those predictions must be out-of-fold, so that each row is predicted by a model that did not see it. Otherwise the meta-learner trusts members that memorise the training rows, and that is leakage."

---

## 5. Blending: the simpler cousin

**Definition:** **blending** is stacking with **one hold-out part** instead of folds. You fit the members on part A of the training rows, predict part B, and learn the weights on part B. **Steps:** split → fit members on A → predict B → learn weights on B → predict new rows. It is simple, and part B is never seen by the members. The price: the members and the weights each use **only part** of the rows.

**By hand** (two members, one weight): `blended = w × (extra trees) + (1 − w) × (LightGBM)`. Try `w` = 0, 0.1, ..., 1 and keep the `w` with the lowest log loss on part B. Here 70% of the training rows are part A and 30% are part B.

```python
import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from ens_tools import base_models, spam_split

X, y, X_val, y_val, _ = spam_split()
order = np.random.default_rng(0).permutation(len(y))
part_a, part_b = order[:int(0.7 * len(y))], order[int(0.7 * len(y)):]                  # 70% to fit the members, 30% to learn the weights
members = [clone(m).fit(X[part_a], y[part_a]) for _, m in base_models()]
on_b = np.column_stack([m.predict_proba(X[part_b])[:, 1] for m in members])
on_val = np.column_stack([m.predict_proba(X_val)[:, 1] for m in members])

# two members, one weight: blended = w * extra trees + (1 - w) * lightgbm. Try 0, 0.1, ..., 1 on part B.
losses = {round(w, 1): log_loss(y[part_b], w * on_b[:, 1] + (1 - w) * on_b[:, 2]) for w in np.linspace(0, 1, 11)}
best = min(losses, key=losses.get)
print(f"two members: the best weight of extra trees on part B is {best} (log loss {losses[best]:.4f}; with weight 0.5: {losses[0.5]:.4f})")
blend = LogisticRegression().fit(on_b, y[part_b])                                       # three members: a small logistic model learns the weights
for name, p in [("average of the members", on_val.mean(axis=1)), ("blend with learned weights", blend.predict_proba(on_val)[:, 1])]:
    print(f"{name:28s} validation accuracy {((p > 0.5) == y_val).mean():.4f}, log loss {log_loss(y_val, p):.4f}")
print("learned weights (svm, extra trees, lightgbm):", blend.coef_.round(2).tolist()[0])
```
```output
two members: the best weight of extra trees on part B is 0.1 (log loss 0.1166; with weight 0.5: 0.1286)
average of the members       validation accuracy 0.9572, log loss 0.1462
blend with learned weights   validation accuracy 0.9588, log loss 0.1347
learned weights (svm, extra trees, lightgbm): [2.73, 2.96, 2.78]
```

The best weight for extra trees is 0.1: it has the worst probabilities, so it gets little weight (log loss 0.1166 on part B; with equal weights 0.1286). The learned three-member blend has a validation accuracy of **0.9588** and a log loss of **0.1347**, against 0.9572 and 0.1462 for the plain average.

| | Voting | Blending | Stacking |
|---|---|---|---|
| weights | equal (or chosen by hand) | learned on one hold-out part | learned on all rows, out-of-fold |
| members fit on | all rows | **part** of the rows | all rows (and the folds) |
| cost | small | small | members × folds |
| risk | none | a small part B gives noisy weights | complexity |

**Quick check:** blending uses 30% of the rows to learn the weights. What is the price?

**Interview answer:**
> "Blending learns the weights on one hold-out part and is simple and safe, but the members and the weights use only part of the data. Stacking uses all rows with out-of-fold predictions, which is more efficient but more complex."

---

## 6. The improve ladder, and when an ensemble does not help

CV is the rule, the validation rows are the second look. The scores come from the models of `ens_tools.py`.

```python
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_validate
from sklearn.metrics import log_loss
from ens_tools import benchmark_models, folds, spam_split

X, y, X_val, y_val, _ = spam_split()
models = {name: model for name, _, model in benchmark_models()}
ladder = [("V1 always 'not spam'", "always 'not spam'"), ("V2 best member alone: extra trees", "extra trees"),
          ("V3 hard vote of the three", "hard voting: SVM + extra trees + LightGBM"),
          ("V4 soft vote of the three", "soft voting: SVM + extra trees + LightGBM"),
          ("V5 stack with a logistic meta-learner", "stacking: the same three + logistic")]
print("version                                  CV accuracy         CV log loss   validation accuracy")
for label, key in ladder:
    model = models[key]
    metrics = ["accuracy"] + (["neg_log_loss"] if hasattr(model, "predict_proba") else [])
    result = cross_validate(model, X, y, cv=folds(), scoring=metrics)
    loss = f"{-result['test_neg_log_loss'].mean():.4f}" if "test_neg_log_loss" in result else "   n/a"
    accuracy = (clone(model).fit(X, y).predict(X_val) == y_val).mean()
    print(f"{label:40s} {result['test_accuracy'].mean():.4f} ± {result['test_accuracy'].std():.4f}   {loss:>10s}   {accuracy:19.4f}")

```
```output
version                                  CV accuracy         CV log loss   validation accuracy
V1 always 'not spam'                     0.5996 ± 0.0003      14.4321                0.5943
V2 best member alone: extra trees        0.9477 ± 0.0100       0.2471                0.9493
V3 hard vote of the three                0.9515 ± 0.0090          n/a                0.9509
V4 soft vote of the three                0.9494 ± 0.0121       0.1546                0.9540
V5 stack with a logistic meta-learner    0.9488 ± 0.0112       0.1502                0.9556
```

- **V3 (hard vote) has the best CV accuracy**, 0.9515, **0.38 points above** V2 (the best member, extra trees). V4 and V5 gain 0.17 and 0.11 points. The spread between folds is 0.009 to 0.012, so **these gains are inside the noise**: 0.38 points is 11 rows of 2,947. The validation rows put the order the other way (V5 first). With 631 rows we cannot rank V3, V4 and V5.
- The **log loss** shows a clearer gain: from 0.2471 (extra trees alone) to 0.1546 (soft vote) and 0.1502 (stack). LightGBM alone has 0.1710.
- The honest reading: **voting and stacking give a small gain in accuracy and a clearer gain in the quality of the probabilities.** Whether it pays depends on the cost of running three models.

**Error analysis.** Where does the stack still fail? We count the validation rows by the number of members that are wrong:

```python
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from ens_tools import base_models, folds, spam_split

X, y, X_val, y_val, _ = spam_split()
members = [m.fit(X, y) for _, m in base_models()]
member_wrong = np.column_stack([m.predict(X_val) != y_val for m in members])
stack = StackingClassifier(base_models(), final_estimator=LogisticRegression(), cv=folds(), stack_method="predict_proba").fit(X, y)
stack_wrong = stack.predict(X_val) != y_val
print("validation rows | wrong for 0, 1, 2 or 3 of the 3 members | the stack is wrong on")
for k in range(4):
    rows = member_wrong.sum(axis=1) == k
    print(f"{k} members wrong: {rows.sum():4d} rows | the stack is wrong on {stack_wrong[rows].sum():3d} of them")
print(f"wrong for the best member (lightgbm): {member_wrong[:, 2].sum()} rows | wrong for the stack: {stack_wrong.sum()} rows")
```
```output
validation rows | wrong for 0, 1, 2 or 3 of the 3 members | the stack is wrong on
0 members wrong:  583 rows | the stack is wrong on   0 of them
1 members wrong:   17 rows | the stack is wrong on   0 of them
2 members wrong:   14 rows | the stack is wrong on  11 of them
3 members wrong:   17 rows | the stack is wrong on  17 of them
wrong for the best member (lightgbm): 28 rows | wrong for the stack: 28 rows
```

- When only one member is wrong (17 rows), the stack fixes **all** of them: the other two outvote it. When two are wrong (14 rows), the stack is wrong on 11. When all three are wrong (17 rows), it is wrong on **all** 17: **an ensemble cannot fix a mistake that every member makes.**
- Its total (28 wrong rows) equals that of its best member, LightGBM (28).

**When an ensemble does not help:**
1. the members make the **same mistakes** (high error correlation, section 3);
2. one member is **much better** than the rest (the others only add noise);
3. the **data is small** (the meta-learner and the weights are noisy);
4. the errors come from **noisy labels or missing information**, which no model can fix;
5. you need a **fast, small or explainable** model.

**Quick check:** your ensemble of 5 models has 0.9% better accuracy than the best member, and it is 20 times slower. What do you ask before you ship it?

**Interview answer:**
> "I compare the ensemble with the best single model on the same folds. Gains are often small when the members make the same mistakes. I weigh the gain against the cost: time, size and the loss of explainability."

---

## 7. Checkpoint B3, part 1: the tabular benchmark

One table, **every classifier of Days 4 to 33**, the same rows, the same 5 folds, the same preparation as on Day 26 (log, then scaling) for the models that need it. Spam is the positive class. All models use their **default settings**, except: the RBF SVM (C = 10, gamma = 0.01: the choice of Day 26), the depth of the single tree (6: Day 28), 300 trees for the forests, 200 for AdaBoost, and QDA (see below).

```python
import numpy as np
from ens_tools import SIMPLE_FIRST, benchmark_models, score_model, spam_split

X, y, _, _, _ = spam_split()
rows = {}
print("model                                      Day    CV accuracy        F1      AUC   log loss")
for name, day, model in benchmark_models():
    r = score_model(model, X, y)
    rows[name] = r["test_accuracy"]
    auc = f"{r['test_roc_auc'].mean():.4f}" if "test_roc_auc" in r else "   n/a"
    loss = f"{-r['test_neg_log_loss'].mean():.4f}" if "test_neg_log_loss" in r else "   n/a"
    print(f"{name:42s} {day:5s} {r['test_accuracy'].mean():.4f} ± {r['test_accuracy'].std():.4f}  {r['test_f1'].mean():.4f}  {auc:>7s}  {loss:>8s}")

best = max(rows, key=lambda n: rows[n].mean())
line = rows[best].mean() - rows[best].std(ddof=1) / np.sqrt(5)
chosen = next(name for name in SIMPLE_FIRST if rows[name].mean() >= line)
print(f"\nbest mean: {best} ({rows[best].mean():.4f}); the one-standard-error line is {line:.4f}")
print("above the line:", [n for n in SIMPLE_FIRST if rows[n].mean() >= line])
print("the simplest model above the line:", chosen)
```
```output
model                                      Day    CV accuracy        F1      AUC   log loss
always 'not spam'                          26    0.5996 ± 0.0003  0.0000   0.5000   14.4321
linear regression, cut at 0.5              4-8   0.9226 ± 0.0074  0.8992      n/a       n/a
logistic regression, L2                    17-19 0.9359 ± 0.0109  0.9194   0.9772    0.1895
logistic regression, L1                    14, 17 0.9365 ± 0.0099  0.9201   0.9774    0.1884
LDA                                        24    0.9226 ± 0.0074  0.8992   0.9725    0.2185
QDA (reg_param 0.9)                        24    0.9264 ± 0.0120  0.9073   0.9693    0.3040
Gaussian naive Bayes                       24    0.8293 ± 0.0185  0.8165   0.9419    4.2072
KNN, k = 5                                 23    0.9264 ± 0.0129  0.9066   0.9629    0.7731
SVM, linear                                25    0.9365 ± 0.0117  0.9202   0.9762    0.1966
SVM, RBF (C 10, gamma 0.01)                25    0.9393 ± 0.0105  0.9234   0.9786    0.1753
decision tree, depth 6                     27-28 0.9084 ± 0.0120  0.8825   0.9181    0.5814
random forest                              29    0.9426 ± 0.0109  0.9273   0.9783    0.2176
extra trees                                29    0.9477 ± 0.0100  0.9342   0.9793    0.2471
AdaBoost                                   30    0.9328 ± 0.0122  0.9147   0.9785    0.5496
gradient boosting (scikit-learn)           31    0.9396 ± 0.0122  0.9236   0.9806    0.1716
HistGradientBoosting                       32    0.9427 ± 0.0109  0.9282   0.9834    0.1707
XGBoost                                    32    0.9433 ± 0.0137  0.9290   0.9818    0.1777
LightGBM                                   32    0.9437 ± 0.0131  0.9295   0.9831    0.1710
CatBoost                                   32    0.9474 ± 0.0114  0.9341   0.9845    0.1502
hard voting: SVM + extra trees + LightGBM  33    0.9515 ± 0.0090  0.9390      n/a       n/a
soft voting: SVM + extra trees + LightGBM  33    0.9494 ± 0.0121  0.9365   0.9826    0.1546
stacking: the same three + logistic        33    0.9488 ± 0.0112  0.9358   0.9822    0.1502

best mean: hard voting: SVM + extra trees + LightGBM (0.9515); the one-standard-error line is 0.9470
above the line: ['extra trees', 'CatBoost', 'hard voting: SVM + extra trees + LightGBM', 'soft voting: SVM + extra trees + LightGBM', 'stacking: the same three + logistic']
the simplest model above the line: extra trees
```

**What is not in the table.** The models of Days 4 to 15 are **regression** models: they predict a number. Ridge, lasso, elastic net and polynomial regression cannot name a class. Their **ideas** are in the table in another form: the penalties of Day 14 are the `L1` and `L2` penalties of the two logistic regressions (the `C` setting), and **linear regression on the 0 and 1 labels, cut at 0.5**, is the row `linear regression, cut at 0.5` (Day 17 explained why this is a poor idea: it has no probabilities, so its AUC and log loss are `n/a`). Multinomial Naive Bayes and the regression versions of trees, forests and SVM are also not listed. Two more notes: the **QDA** of Day 24 with its default settings **fails** in 2 of the 5 folds (`LinAlgError: The covariance matrix of class 1 is not full rank`: in each of these folds, one column, `word_freq_857` or `word_freq_cs`, is 0 in every spam e-mail of the training part), so the row uses `reg_param=0.9`, a value that we picked by a quick CV on the training rows (0, 0.1, 0.5 and 0.9 gave NaN, 0.847, 0.895 and 0.926). Hard voting has no probabilities, so its AUC and log loss are `n/a`.

**Times.** One run of [benchmark.py](benchmark.py) on the author's computer. Compare the **order**, not the digits:

```text
model                                      Day     CV accuracy   fit one fold (s)   predict one fold (s)
always 'not spam'                          26           0.5996               0.00                  0.004
linear regression, cut at 0.5              4-8          0.9226               0.01                  0.003
logistic regression, L2                    17-19        0.9359               0.01                  0.006
logistic regression, L1                    14, 17       0.9365               0.02                  0.006
LDA                                        24           0.9226               0.02                  0.007
QDA (reg_param 0.9)                        24           0.9264               0.01                  0.007
Gaussian naive Bayes                       24           0.8293               0.01                  0.005
KNN, k = 5                                 23           0.9264               0.01                  0.324
SVM, linear                                25           0.9365               0.53                  0.019
SVM, RBF (C 10, gamma 0.01)                25           0.9393               0.38                  0.070
decision tree, depth 6                     27-28        0.9084               0.02                  0.004
random forest                              29           0.9426               0.47                  0.179
extra trees                                29           0.9477               0.35                  0.109
AdaBoost                                   30           0.9328               0.75                  0.067
gradient boosting (scikit-learn)           31           0.9396               0.69                  0.006
HistGradientBoosting                       32           0.9427               0.30                  0.013
XGBoost                                    32           0.9433               0.20                  0.007
LightGBM                                   32           0.9437               0.08                  0.011
CatBoost                                   32           0.9474               4.72                  0.010
hard voting: SVM + extra trees + LightGBM  33           0.9515               0.78                  0.085
soft voting: SVM + extra trees + LightGBM  33           0.9494               0.75                  0.153
stacking: the same three + logistic        33           0.9488               4.13                  0.232
```

![CV accuracy of every model of the benchmark](plots/benchmark.png)

**How to read the table.**
- **Everything real beats the baseline** (0.5996, off the scale of the picture). Even a straight line with a cut at 0.5 gets 0.9226. (LDA has exactly the same score: the two models gave the same answer on all 2,947 rows. For two classes they find the same direction, and here their cuts agree on every row.)
- **The families:** linear models and the RBF SVM at 0.923 to 0.939; KNN and QDA at 0.926; naive Bayes far behind at 0.829 (Day 24: its independence assumption is wrong for these columns); one tree at 0.908; **forests and boosting at 0.933 to 0.948**; the ensembles of today at 0.949 to 0.952.
- **The best mean** is hard voting (0.9515), but the **top group** is crowded: five models are within one standard error of it. The spread between folds is about 0.01, so the order inside the group is not reliable.
- **Cost:** the top group predicts a fold in 0.01 to 0.23 s. CatBoost and the stack are the slowest to **fit** (4 to 5 s a fold). KNN is the slowest to predict among the simple models (0.32 s).
- The **log loss** column separates the models that give good probabilities (CatBoost 0.1502, the stack 0.1502, the soft vote 0.1546, the boosting models near 0.171) from those that do not (naive Bayes 4.21, KNN 0.77, one tree 0.58, AdaBoost 0.55).

**The choice.** We use the one-standard-error rule of Day 26, with an order of "simple" that follows the **complexity** of a model, not its score (`SIMPLE_FIRST` in `ens_tools.py`: linear models first, then naive Bayes and nearest neighbours, one tree, SVM, forests, boosting, and the combinations last). In your own project, write this order **before** you look at the table. We wrote ours after we had seen some scores, so our choice shows how the rule works, but it is not a clean test of it. The line is the best mean minus its standard error, and the winner is the **first model of that order above the line**: **extra trees**. We look at the validation rows **once**, for this model only:

```python
from sklearn.metrics import f1_score, log_loss
from ens_tools import benchmark_models, spam_split

X, y, X_val, y_val, _ = spam_split()
model = {name: m for name, _, m in benchmark_models()}["extra trees"].fit(X, y)
p = model.predict_proba(X_val)[:, 1]
print(f"validation rows ({len(y_val)}): accuracy {((p > 0.5) == y_val).mean():.4f} (always 'not spam': {(y_val == 0).mean():.4f}), "
      f"F1 of spam {f1_score(y_val, p > 0.5):.4f}, log loss {log_loss(y_val, p):.4f}")
```
```output
validation rows (631): accuracy 0.9493 (always 'not spam': 0.5943), F1 of spam 0.9363, log loss 0.1602
```

The validation accuracy (0.9493) agrees with the CV score (0.9477). The F1 of spam is 0.9363. A real project with a rule of cost for each mistake would also set the threshold (Day 22), and would test **once** on the test rows. The map for today asks for no final test, so they stay locked.

**Quick check:** a manager says "stacking is at the bottom of the list of what you tried, so you wasted time on it". What would you answer with the table?

**Interview answer:**
> "I ran every classifier on the same rows, folds and metric, with preparation inside the pipeline, and wrote the order of simplicity before looking. Many models were within noise of the best, so I took the simplest one above the one-standard-error line."

---

## 8. Checkpoint B3, part 2: serve the chosen model

[app.py](app.py) holds a FastAPI app with two routes: `GET /health` (which model, how many columns, its CV score) and `POST /predict` (rows in, probabilities and labels out). It **checks every row** before the model sees it: the columns must be exactly the 57 spam columns, and the numbers must be finite and 0 or more. [check_api.py](check_api.py) holds three tests. They use `TestClient`, which calls the app inside Python, so no server is needed.

```python
from check_api import make_client, test_health, test_predict_matches_model, test_refuses_bad_input

setup = make_client()                              # the chosen model, fitted on the training rows, inside the API
client, model, columns, X_val = setup
for test in (test_health, test_predict_matches_model, test_refuses_bad_input):
    test(setup)
    print(test.__name__, "passed")
print(client.get("/health").json())
one = {column: float(value) for column, value in zip(columns, X_val[0])}
print(client.post("/predict", json={"rows": [one]}).json())
print(client.post("/predict", json={"rows": [{**one, "word_freq_free": -1.0}]}).json())
```
```output
test_health passed
test_predict_matches_model passed
test_refuses_bad_input passed
{'model': 'extra trees', 'columns': 57, 'cv_accuracy': 0.9477}
{'spam_probability': [0.1], 'label': ['not spam']}
{'detail': 'row 0: every value must be a finite number that is 0 or more'}
```

The three tests pass: the API gives the same probabilities as the model, and it refuses a missing column, an unknown column, text, a negative number, `null` and an empty list. A bad row gets an error with the **number of the row**. (If the importing prints a deprecation warning about `httpx`, the tests still work.)

**Run it as a real server** (terminal commands from the day folder; the checker does not run them, and I did **not** start a real server while writing this day):
```text
..\..\..\..\venv\Scripts\python.exe train_model.py
..\..\..\..\venv\Scripts\python.exe -m uvicorn app:server --factory     (then open http://127.0.0.1:8000/docs)
```

**Security:** loading a joblib file **can run code**: load only files that you made. This is a **learning** server: a real one also needs login, limits, logging and monitoring (Day 26 shows a stricter check of the input).

**Quick check:** why does `/predict` refuse a row with an extra column, and not just ignore it?

**Interview answer:**
> "I serve the whole fitted model behind an API that validates every row, and I test that the API gives exactly the model's probabilities and refuses bad input. The model is saved with its column names, so the order cannot be mixed up."

---

## 9. Libraries, and the end of Part 3

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `VotingClassifier` | hard or soft vote of several models | members of different families, similar scores | soft voting needs `predict_proba` (`SVC(probability=True)` is slower) |
| `StackingClassifier` | out-of-fold stacking with a meta-learner | a few strong, different members | `cv=` gives the folds; the final model is cheap, the members are not |
| `cross_val_predict` | out-of-fold predictions for every row | you build the second level by hand | use `method="predict_proba"`; never use these predictions to score the same model fairly twice |
| `cross_validate` | scores and times of each fold | benchmarks | the times change at every run |
| `FastAPI`, `TestClient` | serve and test a model | the checkpoint | validate every row |

**Part 3 in one line:** logistic regression for a clean baseline and good probabilities; KNN, SVM and naive Bayes for small or special cases; trees for a model that a person can read; forests and boosting for the best score on a table; ensembles for the last small gain; **and a fair table of all of them, before you choose.**

**Remember:** an ensemble helps only if the members make different mistakes · compute the gain over the best member · out-of-fold predictions for the meta-learner · blending uses a hold-out part · a benchmark needs the same rows, folds and metric for everyone · choose the simplest model within one standard error · the API checks every row.

**Checkpoint tasks:** (1) your benchmark table in [results_log.md](results_log.md) and your choice; (2) your API passes `check_api.py`; (3) answer the **20 questions** of [interview_notes.md](interview_notes.md) (Days 27 to 33) in your own words, and save them in a new file, `plan120/interview_classification_27_33.md`.

**Done when:** your out-of-fold function and your vote functions pass their tests, you can explain why a stack needs out-of-fold predictions, and your benchmark table and your one-paragraph choice are in the results log.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
