# Day 22 — Thresholds and calibration (checkpoint: a churn classifier)

[← Day page](README.md)

Day 20 judged a model at one threshold and over all thresholds. Today you **choose** the threshold from the cost of each mistake, and you check if the probabilities can be **trusted**. At the end you build the mini-project of Days 16 to 22: a churn classifier with a small web API.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

**The data.** `churn.csv`: one phone customer per row, 13 numbers from the first 9 months. The **positive** class (label 1) is: the customer **left** (15.7% of 3,150 customers). The split is the Day 1 split (seed 42): 2,205 train, 472 validation, 473 test rows. We choose with the validation rows. The test rows are used **once**, in section 9.

**The costs** (made up for practice; a real company gives you these numbers):

| Mistake | What happens | Cost |
|---|---|---|
| **FP** false alarm | we send a retention offer to a customer who would have stayed | **C_FP = 20** |
| **FN** miss | a customer leaves, and we sent no offer | **C_FN = 200** |
| TP, TN | right answer | 0 (a simple model: we ignore the price of an offer to a real churner) |

---

## 1. The idea: 0.5 is not magic

**A story.** A model says: "this customer leaves with probability 0.3". Do we send the offer? With threshold 0.5 we do **not**. But if we do nothing, there is a 30% chance to lose 200. If we send the offer, there is a 70% chance to waste 20. Sending the offer is the better bet.

**Definition:** The **expected cost** of a list of decisions is the sum of the costs of the mistakes:

```text
cost = C_FP × (number of FP) + C_FN × (number of FN)
```

### By hand: 10 made-up customers
| # | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| model probability p | 0.1 | 0.1 | 0.2 | 0.2 | 0.3 | 0.7 | 0.8 | 0.8 | 0.9 | 0.9 |
| truth (1 = left) | 0 | 0 | 0 | 1 | 0 | 1 | 1 | 0 | 1 | 1 |

Five customers really leave (numbers 4, 6, 7, 9, 10). For each threshold, count the mistakes among the customers with p ≥ threshold ("called positive").

| Threshold | Called positive | FP | FN | Cost = 20·FP + 200·FN |
|---|---|---|---|---|
| nobody | none | 0 | 5 | 0 + 1,000 = **1,000** |
| 0.5 | 6 to 10 | 1 (#8) | 1 (#4) | 20 + 200 = **220** |
| 0.25 | 5 to 10 | 2 (#5, #8) | 1 (#4) | 40 + 200 = **240** |
| 0.2 | 3 to 10 | 3 (#3, #5, #8) | 0 | 60 + 0 = **60** |
| 0.1 | 1 to 10 | 5 | 0 | 100 + 0 = **100** |

The best threshold here is **0.2**: its cost 60 is less than a third of the cost at 0.5 (220). A miss costs ten false alarms, so it is worth taking some extra false alarms to catch the churner.

**Quick check 1:** In this table, what is the cost at threshold 0.9?

**Interview answer:**
> "A threshold of 0.5 is only a default. I choose it from the cost of each kind of mistake: the expected cost is C_FP times the false positives plus C_FN times the false negatives."

---

## 2. New maths: the threshold that follows from the costs

For **one** customer with a **true** churn probability `p`, compare the two actions.

| Action | Expected cost |
|---|---|
| send the offer | the customer stays with probability (1 − p), and the offer is wasted: **(1 − p) · C_FP** |
| do nothing | the customer leaves with probability p, and we lose: **p · C_FN** |

Send the offer when it is cheaper:

```text
(1 − p) · C_FP  <  p · C_FN
C_FP  <  p · (C_FN + C_FP)
p  >  C_FP ÷ (C_FP + C_FN)          = the threshold t*
```

With our costs: t* = 20 ÷ (20 + 200) = 20 ÷ 220 = **0.0909**. In the 10-customer table, 0.0909 means "everyone is called positive": cost 100. The best threshold there was 0.2 (cost 60), because ten customers are very few rows. On real data the formula is a good **first guess**.

| C_FN ÷ C_FP | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| threshold t* | 0.50 | 0.33 | 0.17 | 0.09 | 0.05 |

So **0.5 is correct only when both mistakes cost the same.** The more a miss costs, the lower the threshold.

**The catch:** the formula says "if the probability is **true**". A model whose 0.3 really means 0.15 or 0.6 gives wrong decisions. This is why calibration (sections 5 and 6) matters.

**Quick check 2:** A false alarm costs 5 and a miss costs 1. What is the threshold, and what does it mean?

**Interview answer:**
> "If the probabilities are calibrated, I predict positive when p is above C_FP divided by C_FP plus C_FN. With equal costs that is 0.5. When a miss costs ten times more, it is about 0.09."

---

## 3. The threshold sweep

**Steps.** (1) the model gives scores for the validation rows, (2) try every distinct score as a threshold, (3) count FP and FN for each, (4) keep the threshold with the lowest cost. We use a random forest (300 trees) trained on the training rows.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
forest = RandomForestClassifier(300, random_state=0).fit(X.iloc[train], y[train])
scores, truth = forest.predict_proba(X.iloc[val])[:, 1], y[val]
C_FP, C_FN = 20, 200

def counts(t):
    called = scores >= t
    return int((called & (truth == 0)).sum()), int((~called & (truth == 1)).sum())      # FP, FN

candidates = np.unique(np.r_[scores, np.inf])                      # inf means: nobody is positive
costs = np.array([C_FP * counts(t)[0] + C_FN * counts(t)[1] for t in candidates])
best = candidates[np.flatnonzero(costs == costs.min())[-1]]       # on a tie, the highest threshold

print("threshold          FP  FN   cost")
for name, t in [("nobody", np.inf), ("0.5", 0.5), ("formula 0.0909", C_FP / (C_FP + C_FN)), (f"best {best:.3f}", best)]:
    fp, fn = counts(t)
    print(f"{name:<16}{fp:>5}{fn:>4}{C_FP * fp + C_FN * fn:>7}")
```
```output
threshold          FP  FN   cost
nobody              0  77  15400
0.5                 7  15   3140
formula 0.0909     54   1   1280
best 0.104         46   1   1120
```

![The cost of the forest at every threshold, with three marks](plots/cost_curve.png)

**Read it:**
- "Nobody leaves" costs **15,400** (77 misses × 200). The default 0.5 costs **3,140** (15 misses). The best threshold costs **1,120**, a fall of **64%** from 0.5.
- The best threshold (0.104) is **close to the formula** (0.0909), and the formula's cost (1,280) is not far from the best. Here the formula alone already gets most of the gain.
- The cost curve is **jagged**: one missed churner is 200, as much as ten false alarms. So do not trust the exact best number, and look at the **flat region** around it.
- We chose on **validation** rows. The cost of the best threshold is a minimum over many tries on the same rows, so it is **a little optimistic**. The honest number comes from rows we did not use (section 9).

### When the costs change
The formula says the threshold depends on the **ratio** of the two costs. We keep C_FP = 20 and make a miss more and more expensive.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
forest = RandomForestClassifier(300, random_state=0).fit(X.iloc[train], y[train])
scores, truth = forest.predict_proba(X.iloc[val])[:, 1], y[val]

def mistakes(t):
    called = scores >= t
    return int((called & (truth == 0)).sum()), int((~called & (truth == 1)).sum())       # FP, FN

candidates = np.unique(np.r_[scores, np.inf])
counted = np.array([mistakes(t) for t in candidates])
print("C_FN / C_FP   formula   best | cost at 0.5   at formula   at best")
for ratio in [1, 2, 5, 10, 20]:
    costs = 20 * counted[:, 0] + 20 * ratio * counted[:, 1]
    best = candidates[np.flatnonzero(costs == costs.min())[-1]]
    cost_at = lambda t: 20 * mistakes(t)[0] + 20 * ratio * mistakes(t)[1]
    t_star = 1 / (1 + ratio)
    print(f"{ratio:>9}{t_star:>10.3f}{best:>7.3f} |{cost_at(0.5):>12}{cost_at(t_star):>13}{cost_at(best):>10}")
```
```output
C_FN / C_FP   formula   best | cost at 0.5   at formula   at best
        1     0.500  0.537 |         440          440       440
        2     0.333  0.447 |         740          740       720
        5     0.167  0.104 |        1640         1200      1020
       10     0.091  0.104 |        3140         1280      1120
       20     0.048  0.104 |        6140         1960      1320
```

Read the rows:
- **Ratio 1:** the formula says 0.5, and 0.5 has exactly the lowest cost (440). With equal costs the default is fine.
- **Ratio 2:** the formula (0.333) and the best threshold (0.447) are different numbers, but the costs are almost the same (740 and 720).
- **Ratio 5 and more:** the cost at 0.5 grows fast (1,640, 3,140, 6,140). The formula moves down and beats 0.5 in all three rows. But the **best** threshold stays at 0.104, so for ratio 20 the formula costs 1,960 against 1,320.
- Why does the best threshold stop at 0.104? At that point only **one** churner is still missed, and a lower threshold only adds false alarms. The formula is right if the probabilities are true. The forest's probabilities are rougher at the very low end, and 77 churners are few. So the formula is a **first guess**, and the check on the data is the second.

**Quick check 3:** Why is it wrong to choose the threshold on the test rows?

**Interview answer:**
> "I score the validation rows, try every threshold, and keep the one with the lowest cost. I also compare it with the threshold from the cost formula. I never choose it on the test set."

---

## 4. The Brier score: how good are the probabilities?

The cost looks at **decisions**. Sometimes you need the **probabilities** themselves, for example to tell a manager "this customer leaves with 34% chance". Then we score the probabilities.

**Definition:** The **Brier score** is the mean squared difference between the probability and the truth (0 or 1):

```text
Brier = (1 ÷ n) · Σ (p − y)²
```

Lower is better. 0 means perfect, certain, correct answers.

**By hand, the 10 customers above:** the squared differences are 0.01, 0.01, 0.04, 0.64, 0.09, 0.09, 0.04, 0.64, 0.01, 0.01. Their sum is 1.58, so Brier = **0.158**. The score of a model that always says 0.5 is 0.25. The row #4 (p = 0.2, but the customer left) and row #8 (p = 0.8, but the customer stayed) cost 0.64 each: **confident mistakes are punished hard**.

**A baseline:** a model that always says the share of positives, `s`, has a Brier score of about `s · (1 − s)`. For churn, `s` = 0.158 in the training rows, so this is 0.158 × 0.842 = 0.133. On our validation rows (share 0.163) the first line of the output shows **0.1365**. **Log loss** (Day 18) is the other common score for probabilities. Both reward honest probabilities.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
truth = y[val]

share = y[train].mean()
print(f"{'always ' + format(share, '.3f'):<22} Brier {brier_score_loss(truth, np.full(len(val), share)):.4f} | log loss {log_loss(truth, np.full(len(val), share)):.4f}")
models = {"logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)),
          "random forest": RandomForestClassifier(300, random_state=0),
          "gradient boosting": HistGradientBoostingClassifier(random_state=0)}
for name, model in models.items():
    p = model.fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
    print(f"{name:<22} Brier {brier_score_loss(truth, p):.4f} | log loss {log_loss(truth, p):.4f}")
```
```output
always 0.158           Brier 0.1365 | log loss 0.4449
logistic regression    Brier 0.0800 | log loss 0.2482
random forest          Brier 0.0396 | log loss 0.1348
gradient boosting      Brier 0.0420 | log loss 0.1520
```

All three models beat the baseline. The forest has the best scores on both measures, in line with the PR-AUC ranking of Day 20.

**Quick check 4:** A model gives p = 0.9 for a customer who stays. What is the squared error of this one row?

**Interview answer:**
> "The Brier score is the mean squared error of the predicted probabilities. It punishes confident mistakes hard. I compare it with the baseline of always predicting the positive share."

---

## 5. Calibration: does "70%" mean 70%?

**Definition:** A model is **calibrated** if, among the rows where it says "70%", about 70% are really positive.

A model can **rank** well (high AUC) and still be badly calibrated: ROC-AUC only needs the order of the scores. So the formula of section 2 can fail even for a model with a great AUC.

| Step | What happens | How |
|---|---|---|
| 1 | cut the rows into **bins** of similar predicted probability | equal width, or **quantile** bins with the same number of rows in each |
| 2 | in each bin: the **mean predicted** probability | `p.mean()` |
| 3 | in each bin: the **real share** of positives | `y.mean()` |
| 4 | compare the two. Equal numbers mean calibrated | a table, or the **reliability diagram** |

### By hand: the 10 customers, 2 bins
| Bin | Customers | Mean predicted | Real share |
|---|---|---|---|
| p < 0.5 | #1 to #5 | (0.1 + 0.1 + 0.2 + 0.2 + 0.3) ÷ 5 = **0.18** | 1 of 5 = **0.20** |
| p ≥ 0.5 | #6 to #10 | (0.7 + 0.8 + 0.8 + 0.9 + 0.9) ÷ 5 = **0.82** | 4 of 5 = **0.80** |

The pairs are close, so these probabilities are calibrated. One number sums up the gaps: the **expected calibration error** = Σ (rows in bin ÷ all rows) × |mean predicted − real share| = 0.5 × 0.02 + 0.5 × 0.02 = **0.02**.

### A model that is not calibrated
We train a logistic regression with `class_weight="balanced"` (Day 21 teaches it: the rare class counts more in training). It is a good ranker (its AUC is as good as the plain model), but it **pushes all probabilities up**. We compare it with the forest, using 8 quantile bins of the validation rows.

```python
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
truth = y[val]
models = {"random forest": RandomForestClassifier(300, random_state=0),
          "logistic, balanced": make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000, class_weight="balanced"))}
print(f"real share of churners in validation: {truth.mean():.3f}")
for name, model in models.items():
    p = model.fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
    real, predicted = calibration_curve(truth, p, n_bins=8, strategy="quantile")
    print(f"{name} | mean score {p.mean():.3f} | ROC-AUC {roc_auc_score(truth, p):.3f}")
    print("  predicted:", predicted.round(2))
    print("  real:     ", real.round(2))
```
```output
real share of churners in validation: 0.163
random forest | mean score 0.154 | ROC-AUC 0.981
  predicted: [0.   0.   0.01 0.02 0.06 0.32 0.83]
  real:      [0.   0.   0.   0.02 0.02 0.32 0.95]
logistic, balanced | mean score 0.293 | ROC-AUC 0.918
  predicted: [0.   0.01 0.03 0.08 0.19 0.39 0.72 0.91]
  real:      [0.   0.   0.   0.   0.08 0.17 0.44 0.61]
```

![Reliability diagram: the forest, the balanced logistic regression, and the same model after calibration](plots/reliability.png)

**How to read the picture:** the grey diagonal is perfect calibration. A curve **below** the diagonal says "too high": the model promises more churn than happens.

- **The forest** is close to the diagonal: in the top bin it says 0.83 and 95% leave (a little **under-confident**, as forests often are).
- **The balanced logistic regression** is far below it. Its mean score is **0.293**, but the real share is 0.163. When it says 0.72, only 44% leave; when it says 0.91, 61% do.

Each bin has about 60 rows or more (bins with the same edge are merged, so the forest has 7 bins). Each real share has a noise of several points, so read the **big** gaps only.

**Quick check 5:** A model has a perfect AUC but says "0.9" for every customer who leaves and "0.8" for every customer who stays. Is it calibrated?

**Interview answer:**
> "A model is calibrated if, among the rows where it says 70%, about 70% are positive. I check it with a reliability diagram. A model can rank well and still be badly calibrated, because AUC uses only the order."

---

## 6. CalibratedClassifierCV: fix the probabilities

**Idea:** learn a small **map** from the model's score to the real frequency. The map must be learned on rows the model **did not train on**, or it only learns the model's overconfidence.

| Step | What happens | Who |
|---|---|---|
| 1 | cut the **training** rows into 5 folds | `cv=5` |
| 2 | train the model on 4 folds | the library |
| 3 | score the 5th fold: honest scores | the library |
| 4 | learn the map from these scores to the 0/1 truth | **sigmoid** or **isotonic** |
| 5 | repeat for each fold: 5 models with 5 maps | the library |
| 6 | to predict: **average** the 5 calibrated outputs | the library |

| Method | The map | When |
|---|---|---|
| `"sigmoid"` (Platt scaling) | `p = 1 ÷ (1 + e^(−(A·score + B)))`: only 2 numbers A and B | few rows, or an S-shaped distortion |
| `"isotonic"` | a **non-decreasing step function**, with as many steps as the data supports | many rows (about 1,000 or more); it can overfit on few |

**Isotonic by hand:** 6 held-out scores in order, with truth 0, 0, 1, **0**, 1, 1. The map must never go down. The 3rd and 4th rows break this rule (1, then 0), so we **pool** them: their mean is 0.5. The map becomes 0, 0, 0.5, 0.5, 1, 1.

Both maps are **monotonic**: they never change the order of the scores, so the **ranking** (AUC) stays the same or almost the same. Calibration changes the **numbers**, not the ranking.

```python
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
truth = y[val]

bases = {"logistic, balanced": make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000, class_weight="balanced")),
         "random forest": RandomForestClassifier(300, random_state=0),
         "gradient boosting": HistGradientBoostingClassifier(random_state=0)}
print(f"{'':<30}mean score  Brier  log loss")
for name, base in bases.items():
    versions = {"raw": base.fit(X.iloc[train], y[train])}
    for method in ["sigmoid", "isotonic"]:
        versions[method] = CalibratedClassifierCV(base, method=method, cv=5).fit(X.iloc[train], y[train])
    for version, model in versions.items():
        p = model.predict_proba(X.iloc[val])[:, 1]
        print(f"{name + ', ' + version:<30}{p.mean():>9.3f}{brier_score_loss(truth, p):>8.4f}{log_loss(truth, p):>9.4f}")
```
```output
                              mean score  Brier  log loss
logistic, balanced, raw           0.293  0.1128   0.3470
logistic, balanced, sigmoid       0.151  0.0820   0.2524
logistic, balanced, isotonic      0.150  0.0812   0.2463
random forest, raw                0.154  0.0396   0.1348
random forest, sigmoid            0.157  0.0401   0.1409
random forest, isotonic           0.161  0.0414   0.1353
gradient boosting, raw            0.153  0.0420   0.1520
gradient boosting, sigmoid        0.161  0.0388   0.1295
gradient boosting, isotonic       0.159  0.0375   0.1239
```

**Read it honestly:**
- **Balanced logistic regression:** calibration helps **a lot**. The mean score falls from 0.293 to about 0.15 (the real share is 0.163), and the Brier score falls from 0.1128 to about 0.082. Both maps give nearly the same result.
- **Gradient boosting:** it helps a little (Brier 0.0420 to 0.0388 with sigmoid and 0.0375 with isotonic).
- **Random forest: it does not help.** Brier 0.0396 goes to 0.0401 and 0.0414, and the log loss is also not better. The forest was already close to the diagonal, so the extra map only adds noise.

So calibration is not a free gain. It helps a model that is **systematically** off. You check it with the Brier score and a reliability diagram on **validation** rows. The reliability diagram of the first model after the sigmoid map is the third curve in the picture of section 5.

**Quick check 6:** Why must `CalibratedClassifierCV` learn its map from rows that the model did not train on?

**Interview answer:**
> "Calibration fits a small monotonic map from scores to real frequencies, using out-of-fold predictions. Sigmoid has two parameters and suits few rows. Isotonic is more flexible and needs more rows. It changes the numbers, not the ranking, and I check that it helped with the Brier score on validation data."

---

## 7. The improve ladder: default → best threshold → calibrated

All rows use the random forest and the cost on the **validation** rows (C_FP = 20, C_FN = 200). V0 says "nobody leaves".

```python
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
truth, C_FP, C_FN = y[val], 20, 200

raw = RandomForestClassifier(300, random_state=0).fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
calibrated = CalibratedClassifierCV(RandomForestClassifier(300, random_state=0), method="isotonic", cv=5)
calibrated = calibrated.fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]

def cost(scores, t):
    called = scores >= t
    fp, fn = int((called & (truth == 0)).sum()), int((~called & (truth == 1)).sum())
    return fp, fn, C_FP * fp + C_FN * fn

grid = np.unique(np.r_[raw, np.inf])
grid_costs = np.array([cost(raw, t)[2] for t in grid])
best = grid[np.flatnonzero(grid_costs == grid_costs.min())[-1]]       # on a tie, the highest threshold
steps = [("V0 nobody leaves", raw, np.inf, "-"),
         ("V1 forest, threshold 0.5", raw, 0.5, f"{brier_score_loss(truth, raw):.4f}"),
         (f"V2 forest, best threshold {best:.3f}", raw, best, f"{brier_score_loss(truth, raw):.4f}"),
         ("V3 calibrated, formula 0.0909", calibrated, C_FP / (C_FP + C_FN), f"{brier_score_loss(truth, calibrated):.4f}")]
print(f"{'':<36}  FP  FN   cost  Brier")
for name, scores, t, brier in steps:
    fp, fn, total = cost(scores, t)
    print(f"{name:<36}{fp:>4}{fn:>4}{total:>7}  {brier}")
```
```output
                                      FP  FN   cost  Brier
V0 nobody leaves                       0  77  15400  -
V1 forest, threshold 0.5               7  15   3140  0.0396
V2 forest, best threshold 0.104       46   1   1120  0.0396
V3 calibrated, formula 0.0909         41   2   1220  0.0414
```

**Read it honestly:**
- **V1 to V2** is the big step: the cost falls from 3,140 to 1,120. We catch 14 more churners (15 misses become 1) and accept 39 more false alarms.
- **V3 is not better than V2.** Its cost is 1,220 against 1,120. The difference is 100, which is half of **one** missed churner, so the data cannot tell them apart. V3's Brier score (0.0414) is even a little **worse** than the raw forest (0.0396), as section 6 showed.
- Why do we still use **V3** for the project? Its threshold comes from a **formula** with no search on the data, so it does not depend on the luck of one validation set. When the costs change, the threshold changes by one line of arithmetic. And its probabilities can be shown to a user. We choose it for these reasons, **not** because its validation cost is lower.
- V2's number is a minimum over many tries on the same rows, so it is the more optimistic of the two.

**Quick check 7:** The costs change: a miss now costs 100 and an offer costs 50. What is the new formula threshold?

**Interview answer:**
> "I move from the default 0.5 to a threshold from the costs, which usually gives the biggest gain. Calibration helps when the model is systematically off, and I check it with the Brier score and a reliability diagram. If it does not help, I do not use it."

---

## 8. Error analysis: what do the extra alarms buy?

Going from threshold 0.5 to 0.104, the forest sends **more** offers. Are they worth it? We look at the **added** alarms: the customers with a score between 0.104 and 0.5.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
scores = RandomForestClassifier(300, random_state=0).fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
truth = y[val]

added = (scores >= 0.104) & (scores < 0.5)
share = truth[added].mean()
print(f"added alarms: {added.sum()} | real churners among them: {truth[added].sum()} ({share:.1%})")
print(f"expected gain of one added alarm: {share:.3f} x 200 - {1 - share:.3f} x 20 = {share * 200 - (1 - share) * 20:.1f}")
missed = (scores < 0.104) & (truth == 1)
print("churners still missed, with their scores:", scores[missed].round(3))
```
```output
added alarms: 53 | real churners among them: 14 (26.4%)
expected gain of one added alarm: 0.264 x 200 - 0.736 x 20 = 38.1
churners still missed, with their scores: [0.013]
```

The added alarms are **not** very precise: only about 1 in 4 is a real churner. But a churner is worth 200 and a false alarm costs 20, so each added alarm still has a **positive expected gain** (about +38). This is the same thing the formula says: offer when p is above 0.09, and these customers have p of about 0.26. The model cannot tell the churners from the stayers well in this "grey zone".

**Quick check 8:** With C_FP = 20 and C_FN = 200, what share of real churners must a group of alarms have, at least, to be worth sending?

**Interview answer:**
> "When I lower the threshold, I look at the added alarms. Their precision may be low, but if a miss costs ten false alarms, a precision above 1 in 11 already pays. That is what the cost formula says."

---

## 9. The checkpoint: a churn classifier with an API

Days 16 to 22 give you all the pieces. The folder `project/` holds a small, complete project.

| Step | What we did | Where |
|---|---|---|
| 1 | split 70/15/15 with seed 42 | Day 1 split, `load_split()` |
| 2 | baseline: "nobody leaves" (accuracy 0.837, cost 15,400) | Day 20, and section 3 |
| 3 | compare logistic regression, forest, boosting (PR-AUC on validation) | Days 17 to 20 |
| 4 | calibrate the forest (isotonic) and take the threshold from the costs | sections 2 and 6 |
| 5 | **one** check on the test rows | below |
| 6 | serve it with FastAPI | `project/app.py` |
| 7 | test the API | `project/check_api.py` |
| 8 | answer 20 questions on Days 16 to 22 | [interview_notes.md](interview_notes.md) |

`project/churn_model.py` trains the model (a short file). `project/app.py` has two routes: `GET /health` and `POST /predict`. The input is checked by **pydantic** (for example `complaints` must be 0 or 1), and a bad input gets the answer **422**. To start it for real: `uvicorn app:app --port 8000` from the `project` folder, then open `/docs` in a browser. Here we call it **inside Python** with FastAPI's `TestClient`, so no server is needed. The two customers are the first customer who left and the first who stayed in the validation rows.

```python
import json
import sys

sys.path.insert(0, "project")
from app import app
from churn_model import FEATURES, load_split
from fastapi.testclient import TestClient

client = TestClient(app)
print(client.get("/health").json())
_, validation, _ = load_split()
for label in [1, 0]:
    row = validation[validation["churn"] == label].iloc[0]
    reply = client.post("/predict", json=json.loads(row[FEATURES].to_json())).json()
    print("customer who", "left  " if label else "stayed", "->", reply)
```
```output
{'status': 'ok'}
customer who left   -> {'churn_probability': 0.9543, 'threshold': 0.0909, 'send_offer': True}
customer who stayed -> {'churn_probability': 0.0272, 'threshold': 0.0909, 'send_offer': False}
```

### The one check on the test rows
We look at the test rows **once**, with the model and the threshold that we already chose. We change nothing afterwards.

```python
import sys

import numpy as np

sys.path.insert(0, "project")
from churn_model import COST_LOST, COST_OFFER, FEATURES, THRESHOLD, load_split, train

model = train()
_, _, test = load_split()
truth = test["churn"].to_numpy()
p = model.predict_proba(test[FEATURES])[:, 1]
print(f"test rows {len(test)}, churners {truth.sum()}")
for name, t in [("nobody leaves", np.inf), ("threshold 0.5", 0.5), (f"threshold {THRESHOLD:.4f}", THRESHOLD)]:
    called = p >= t
    fp, fn = int((called & (truth == 0)).sum()), int((~called & (truth == 1)).sum())
    print(f"{name:<18} FP {fp:>3} | FN {fn:>3} | cost {COST_OFFER * fp + COST_LOST * fn}")
called = p >= THRESHOLD
print(f"at {THRESHOLD:.4f}: precision {truth[called].mean():.3f}, recall {called[truth == 1].mean():.3f}")
```
```output
test rows 473, churners 69
nobody leaves      FP   0 | FN  69 | cost 13800
threshold 0.5      FP  18 | FN   7 | cost 1760
threshold 0.0909   FP  40 | FN   3 | cost 1400
at 0.0909: precision 0.623, recall 0.957
```

**Read it honestly:** on the test rows the cost falls from 13,800 ("nobody") to 1,400, and the formula threshold beats 0.5 (1,760). The recall is 0.957 (66 of 69 churners) and the precision is 0.623: we send 106 offers to reach 66 real churners. With only 69 churners in the test rows, the exact numbers (such as 3 misses) have **a wide margin**. The validation cost of V3 was 1,220 and the test cost is 1,400: the same size, since the difference is less than one missed churner (200).

**Quick check 9:** Why did the API return the answer 422 for `complaints = 2`?

**Interview answer:**
> "I split the data, build a baseline, compare models by PR-AUC, calibrate the best one, and choose the threshold from the costs. I check the test rows once. Then I serve the model with FastAPI, validate the input with pydantic, and test the routes with a test client."

---

## 10. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `calibration_curve(y, p, n_bins, strategy)` | the points of a reliability diagram | checking probabilities | `strategy="quantile"` for skewed scores. It returns the real share **first**, then the predicted mean |
| `CalibrationDisplay.from_predictions` | draws it | pictures | |
| `CalibratedClassifierCV(model, method, cv)` | learns a score-to-probability map | a model that is systematically off | learns from out-of-fold predictions. To calibrate an **already trained** model, wrap it in `FrozenEstimator` and fit on a separate set |
| `brier_score_loss`, `log_loss` | score probabilities | model comparison | the Brier score does not tell you where the model is off: draw the diagram too |
| `TunedThresholdClassifierCV` | finds a threshold by cross-validation for a score you choose | when you do not want to write the sweep | give it a scorer from `make_scorer` (a **cost** must use `greater_is_better=False`). Not run here |
| `fastapi.FastAPI`, `pydantic.BaseModel` | the web API and the input checks | serving a model | train or load the model **once** at start-up, not in each request |
| `fastapi.testclient.TestClient` | calls the app inside Python | API tests | needs `httpx` |

---

## 11. The workflow and day summary

```text
costs from the business → score probabilities on validation rows → check calibration (Brier, reliability diagram)
→ calibrate only if it helps → threshold = formula, then check with a sweep on validation rows
→ ONE final check on test rows → serve and test
```

| Idea | One line |
|---|---|
| Expected cost | C_FP · FP + C_FN · FN |
| Best threshold | for true probabilities: C_FP ÷ (C_FP + C_FN). 0.5 only for equal costs |
| Sweep | try every score as a threshold on validation rows. The curve is jagged |
| Brier score | mean of (p − y)². Baseline: s(1 − s) |
| Calibration | "70%" should mean 70%. Check with a reliability diagram |
| CalibratedClassifierCV | sigmoid (2 numbers) or isotonic (steps), learned out-of-fold |
| Our result | cost 3,140 → 1,120 (best threshold) or 1,220 (calibrated, formula) |
| Checkpoint | model + threshold + API + test + 20 questions |

**Done when:** you can show why the threshold for C_FP = 20 and C_FN = 200 is 0.09, draw (or read) a reliability diagram, and say when calibration helps and when it does not.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
