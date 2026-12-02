# Day 20 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. All splits use seed 42 (the Day 1 split). We do not use test rows.

| Dataset | One row is... | Positive class (label 1) | From |
|---|---|---|---|
| `spambase.csv` | one email | spam | UCI Spambase |
| `churn.csv` | one phone customer | the customer left | UCI Iranian Churn Dataset |

---

## Lesson 1 — Which mistake is bigger? (churn)
**Predict:** a logistic regression for churn, at threshold 0.5. Are there more false negatives (missed churners) or more false positives (false alarms)?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn").to_numpy(), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)).fit(X[train], y[train])
pred = (model.predict_proba(X[val])[:, 1] >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y[val], pred).ravel()
print("TP", tp, "| FP", fp, "| FN", fn, "| TN", tn)
```

<details><summary>Check after you try</summary>

There are far more **false negatives**: **51** missed churners against **9** false alarms (TP 26, TN 386). The model is careful: it says "leaves" for only 35 customers. Accuracy is (26 + 386) ÷ 472 = 0.873, but it finds only 26 of the 77 churners.
</details>

---

## Lesson 2 — The accuracy trap (churn)
**Predict:** what accuracy does "nobody leaves" get on the **training** rows? And what is its recall?

```python
import numpy as np
import pandas as pd

data = pd.read_csv("datasets/churn.csv")
y = data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
for name, rows in [("train", train), ("validation", val)]:
    print(f"{name:<11}rows {len(rows)} | churn share {y[rows].mean():.3f} | accuracy of 'nobody leaves' {1 - y[rows].mean():.3f}")
```

<details><summary>Check after you try</summary>

On the training rows, "nobody leaves" gets **0.842**, and on the validation rows **0.837**. Its recall is **0**, because it never says "leaves". Any model must beat 0.84 before accuracy tells you something.
</details>

---

## Lesson 3 — A spam filter that almost never loses a good email (Spambase)
**Predict:** you want precision of at least 0.99 for spam on the validation emails. Which threshold in the list gives it first, and what is the recall there?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/spambase.csv")
X, y = data.drop(columns="class").to_numpy(), data["class"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)).fit(X[train], y[train])
scores, truth = model.predict_proba(X[val])[:, 1], y[val]

for t in [0.90, 0.95, 0.97, 0.98, 0.99, 0.995]:
    pred = scores >= t
    tp, fp = (pred & (truth == 1)).sum(), (pred & (truth == 0)).sum()
    print(f"threshold {t:<6} good emails in spam {fp:>2} | precision {tp / (tp + fp):.3f} | recall {tp / (truth == 1).sum():.3f}")
```

<details><summary>Check after you try</summary>

Threshold **0.97** is the first one in the list with precision above 0.99 (0.992). There is only **1** good email in the spam folder, but the recall is **0.465**: more than half of the spam reaches the inbox. Be careful: with only 1 false alarm among 417 good emails, the precision changes a lot if one email changes (at 0.99 it is 0.990, at 0.98 it is 0.992). A threshold chosen on so few mistakes is not very stable. Day 22 shows how to choose with costs.
</details>

---

## Lesson 4 — AUC only looks at the order (churn)
**Predict:** divide every score by 10. Does the ROC-AUC change? Does the F1 at threshold 0.5 change?

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn").to_numpy(), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)).fit(X[train], y[train])
scores, truth = model.predict_proba(X[val])[:, 1], y[val]
for name, s in [("scores", scores), ("scores / 10", scores / 10)]:
    print(f"{name:<12} ROC-AUC {roc_auc_score(truth, s):.4f} | F1 at 0.5 {f1_score(truth, s >= 0.5, zero_division=0):.3f}")
```

<details><summary>Check after you try</summary>

The ROC-AUC does **not** change (0.9182 for both): the order of the scores is the same. The F1 at 0.5 **does** change: with scores divided by 10 no score reaches 0.5, so nobody is called positive and F1 is **0**. The AUC does not depend on the threshold, but a threshold metric does.
</details>

---

## Lesson 5 — Rare positives hurt PR-AUC, not ROC-AUC (churn)
**Predict:** keep only a quarter of the churners in the validation rows (the first 19, in row order). The model is the same. What happens to ROC-AUC and to average precision?

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
scores = RandomForestClassifier(300, random_state=0).fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
truth = y[val]

positives = np.flatnonzero(truth == 1)
keep = np.sort(np.r_[np.flatnonzero(truth == 0), positives[:len(positives) // 4]])
for name, rows in [("all validation rows", np.arange(len(truth))), ("a quarter of the churners", keep)]:
    t, s = truth[rows], scores[rows]
    print(f"{name:<27} churn share {t.mean():.3f} | ROC-AUC {roc_auc_score(t, s):.3f} | average precision {average_precision_score(t, s):.3f}")
```

<details><summary>Check after you try</summary>

The ROC-AUC stays high (0.981 and 0.987; it moves a little by chance because the churners that remain are not the same). The **average precision falls from 0.920 to 0.819**, because the churn share fell from 0.163 to 0.046 and every false alarm now costs more precision. The model did not change. The PR-AUC depends on how rare the positives are. So compare PR-AUC values only on data with the same positive share.
</details>

---

## Lesson 6 — What does a useless model score? (churn)
**Predict:** give every customer a random score. What are the ROC-AUC and the average precision?

```python
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

data = pd.read_csv("datasets/churn.csv")
y = data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
val = order[a:a + int(0.15 * len(y))]
truth = y[val]
rng = np.random.default_rng(0)
for trial in range(3):
    s = rng.random(len(val))
    print(f"random scores {trial + 1}: ROC-AUC {roc_auc_score(truth, s):.3f} | average precision {average_precision_score(truth, s):.3f}")
print(f"churn share: {truth.mean():.3f}")
```

<details><summary>Check after you try</summary>

The ROC-AUC is **near 0.5** (0.567, 0.484, 0.512). The average precision is **near the churn share 0.163** (0.198, 0.203, 0.172). They are not exactly equal to these values, because only 77 customers are churners, so random luck moves the numbers. This is why you always compare PR-AUC with the positive share, not with 0.5.
</details>

---

## Lesson 7 — Macro, weighted and micro (made up)
**Predict:** in the lesson's 3-class table, class C (2 rows) is always wrong. Change the last row to `[0, 0, 2]`, so that class C is always right. Which average moves the most: macro, weighted or micro?

```python
import numpy as np
from sklearn.metrics import f1_score

for name, cm in [("C always wrong", [[85, 4, 1], [3, 4, 1], [1, 1, 0]]),
                 ("C always right", [[85, 4, 1], [3, 4, 1], [0, 0, 2]])]:
    cm = np.array(cm)
    y_true = np.repeat([0, 1, 2], cm.sum(axis=1))
    y_pred = np.concatenate([np.repeat([0, 1, 2], row) for row in cm])
    scores = {a: round(f1_score(y_true, y_pred, average=a), 3) for a in ["macro", "weighted", "micro"]}
    print(f"{name}: {scores}")
```

<details><summary>Check after you try</summary>

**Macro** moves the most: from **0.473** to **0.707**. Weighted goes from 0.892 to 0.913 and micro from 0.890 to 0.910. Class C has only 2 of the 100 rows, so it hardly changes the weighted and micro numbers. It counts as one third of the macro number.
</details>

---

## Lesson 8 — Do copies of a row inflate the scores? (churn)
**Predict:** 300 of the 3,150 churn rows are exact copies of another row. Some validation rows have a copy in the training rows. If you remove those validation rows, does the average precision fall a lot?

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]

seen = set(map(tuple, data.iloc[train].to_numpy()))
has_copy = np.array([tuple(row) in seen for row in data.iloc[val].to_numpy()])
print("validation rows with an exact copy in the training rows:", int(has_copy.sum()), "of", len(val))

scores = RandomForestClassifier(300, random_state=0).fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]
truth = y[val]
print("average precision, all validation rows:   ", round(average_precision_score(truth, scores), 3))
print("average precision, rows without a copy:   ", round(average_precision_score(truth[~has_copy], scores[~has_copy]), 3))
```

<details><summary>Check after you try</summary>

**58** of the 472 validation rows have an exact copy in the training rows. The average precision is **0.920** with all rows and **0.922** without these rows: almost no change. (For the logistic regression it moves from 0.699 to 0.710.) So the copies do not explain the scores. Even so, always ask whether the same row can be on both sides of the split. Day 21 teaches leakage.
</details>

---

## Final task — report to a manager
A manager says: **"The churn model has 95% accuracy. Ship it!"** Use the random forest of lesson section 9 (accuracy 0.953, recall 0.805, precision 0.899, PR-AUC 0.920; "nobody leaves" has accuracy 0.837).

Write 5 sentences:
1. Compare the accuracy with the baseline.
2. Say what share of the churners the model finds, and what share of its alarms are real.
3. Say which mistake you think costs more here, and why.
4. Say what you would look at next (a threshold, or the missed customers).
5. Say how many churners you would expect to be missed among 100 churners, and why the validation set gives only a rough number.

Put your answer in [results_log.md](results_log.md).
