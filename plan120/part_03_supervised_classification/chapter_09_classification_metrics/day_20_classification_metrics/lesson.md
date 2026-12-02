# Day 20 — Classification metrics: which mistakes cost money?

[← Day page](README.md)

Day 19 gave you a model that returns **probabilities**. Today you learn to **judge** it. One number is not enough, because different mistakes cost different money.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

**The data.** Both tables are small CSV files in `datasets/`. The split is the Day 1 split (seed 42): 70% train, 15% validation, 15% test. Today we do **not** use the test rows.

| Data | One row is... | The **positive** class (label 1) | Rows: train / validation / test |
|---|---|---|---|
| `spambase.csv` | one email, as 57 word and character counts | spam (39.4% of rows) | 3,220 / 690 / 691 |
| `churn.csv` | one phone customer, 13 account and usage numbers | the customer **left** (churn, 15.7% of rows) | 2,205 / 472 / 473 |

The **positive class** is the one we want to **find**. Calling it "positive" does not mean "good".

---

## 1. The idea: four kinds of answer

**Two stories.**
- A bank has a machine that looks for **fraud**. If it **misses** a fraud, the bank loses about 500. If it wrongly stops a good payment, a short phone call costs about 5.
- A **spam filter** has the opposite problem. If it puts a good email (a job offer) into the spam folder, you may lose a lot. If one spam reaches your inbox, you delete it in one second.

Both machines make mistakes, but **the same count of mistakes costs very different money**. So we do not ask only "how many are right?".

**Definition:** For a yes/no question, every row ends in one of **four** outcomes. They are shown in the **confusion matrix**.

| | model says **positive** | model says **negative** |
|---|---|---|
| **really positive** | **TP** true positive: found | **FN** false negative: **missed** |
| **really negative** | **FP** false positive: **false alarm** | **TN** true negative: correctly left alone |

How to read the names: the **second word** is what the model said. The **first word** says if it was right.

We use one small table of **made-up numbers** for the whole hand calculation: 1,000 emails, spam is positive.

| TP = 40 | FN = 20 | (60 emails are really spam) |
|---|---|---|
| **FP = 10** | **TN = 930** | (940 emails are really not spam) |

Now the real thing: the validation emails of Spambase, with a scaled logistic regression (Day 17 and 18). The model gives a spam probability. We say "spam" when it is **0.5 or more**.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/spambase.csv")
X, y = data.drop(columns="class").to_numpy(), data["class"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)).fit(X[train], y[train])
pred = (model.predict_proba(X[val])[:, 1] >= 0.5).astype(int)

truth = y[val]
tp = int(((truth == 1) & (pred == 1)).sum())
fp = int(((truth == 0) & (pred == 1)).sum())
fn = int(((truth == 1) & (pred == 0)).sum())
tn = int(((truth == 0) & (pred == 0)).sum())
print("TP", tp, "| FP", fp, "| FN", fn, "| TN", tn, "| total", tp + fp + fn + tn)
print("scikit-learn:")
print(confusion_matrix(truth, pred))
```
```output
TP 241 | FP 20 | FN 32 | TN 397 | total 690
scikit-learn:
[[397  20]
 [ 32 241]]
```

Be careful: scikit-learn puts **class 0 first**. So its table is `[[TN, FP], [FN, TP]]`, and the top-left number is **TN**, not TP. Our four counts match it.

**Quick check 1:** A cancer test says "cancer" for a healthy person. Which of the four outcomes is this?

**Interview answer:**
> "A confusion matrix counts true positives, false positives, false negatives and true negatives. Every metric for a yes/no model is built from these four numbers."

---

## 2. Accuracy, and when it lies

**Definition:** **Accuracy** is the share of rows the model got right.

```text
accuracy = (TP + TN) ÷ (TP + FP + FN + TN)
```

By hand, with the table above: (40 + 930) ÷ 1,000 = **0.97**. That looks great.

**The trap.** A bank checks 1,000 payments. Only 10 are fraud. A "model" that says **"not fraud" every time** has TN = 990 and FN = 10. Its accuracy is 990 ÷ 1,000 = **0.99**. It finds **no** fraud at all.

So always compare accuracy with a **baseline**: the model that always says the most common class.

- **Spambase, validation:** the baseline ("never spam") is right for 417 of 690 emails: **0.604**. Our model is right for 241 + 397 = 638 emails: **0.925**. A wide margin.
- **Churn, validation:** the baseline is **0.837** (section 9). The gap will be much smaller, and accuracy hides what we care about.

Accuracy is fine when the classes are about equal and every mistake costs about the same. It is a bad choice when one class is rare (fraud, churn, a disease), or when a miss and a false alarm cost very different money.

**Quick check 2:** A hospital test finds a rare illness (1 in 200 people). A test that says "healthy" for everybody has what accuracy?

**Interview answer:**
> "Accuracy counts all mistakes as equal and is dominated by the biggest class. With rare positives, a model that never finds one can still have 99% accuracy. I compare with the majority baseline and look at precision and recall."

---

## 3. Precision, recall, F1 and the false-positive rate

Four questions about the same model. Each one divides by a different group.

| Name | The question | Formula | Read it from the table |
|---|---|---|---|
| **Precision** | when the model says positive, how often is it right? | TP ÷ (TP + FP) | the **column** "says positive" |
| **Recall** (also called sensitivity or TPR) | of all real positives, how many did we find? | TP ÷ (TP + FN) | the **row** "really positive" |
| **FPR** (false-positive rate) | of all real negatives, how many raised a false alarm? | FP ÷ (FP + TN) | the **row** "really negative" |
| **F1** | one number that mixes precision and recall | 2PR ÷ (P + R) | |

### By hand, with TP = 40, FP = 10, FN = 20, TN = 930
```text
precision = 40 ÷ (40 + 10)  = 40 ÷ 50   = 0.800
recall    = 40 ÷ (40 + 20)  = 40 ÷ 60   = 0.667
FPR       = 10 ÷ (10 + 930) = 10 ÷ 940  = 0.011
F1        = 2 × 0.800 × 0.667 ÷ (0.800 + 0.667) = 1.0667 ÷ 1.4667 = 0.727
```
There is a shortcut for paper: **F1 = 2·TP ÷ (2·TP + FP + FN)** = 80 ÷ (80 + 10 + 20) = 80 ÷ 110 = **0.727**. It gives the same answer without dividing twice.

### New maths: why F1 is a harmonic mean
F1 is the **harmonic mean** of precision and recall. It is lower than the plain average when the two numbers are far apart. Take a mailbox where 1 email in 100 is spam (made up), and a model that marks **every** email as spam: recall is 1.00 and precision is 0.01.

```text
plain average = (1.00 + 0.01) ÷ 2         = 0.505   (looks half good)
F1            = 2 × 1.00 × 0.01 ÷ 1.01    = 0.020   (shows the truth)
```
F1 is high only when **both** numbers are high.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/spambase.csv")
X, y = data.drop(columns="class").to_numpy(), data["class"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)).fit(X[train], y[train])
truth, pred = y[val], (model.predict_proba(X[val])[:, 1] >= 0.5).astype(int)

tp, fp = int(((truth == 1) & (pred == 1)).sum()), int(((truth == 0) & (pred == 1)).sum())
fn, tn = int(((truth == 1) & (pred == 0)).sum()), int(((truth == 0) & (pred == 0)).sum())
precision, recall = tp / (tp + fp), tp / (tp + fn)
print(f"precision {precision:.4f} | recall {recall:.4f} | FPR {fp / (fp + tn):.4f}")
print(f"F1 {2 * precision * recall / (precision + recall):.4f} | shortcut {2 * tp / (2 * tp + fp + fn):.4f}")
print(f"scikit-learn: precision {precision_score(truth, pred):.4f}, recall {recall_score(truth, pred):.4f}, F1 {f1_score(truth, pred):.4f}")
```
```output
precision 0.9234 | recall 0.8828 | FPR 0.0480
F1 0.9026 | shortcut 0.9026
scikit-learn: precision 0.9234, recall 0.8828, F1 0.9026
```

**What it means:** of every 100 emails called spam, about 92 are spam. Of every 100 real spam emails, the filter finds about 88. It sends about 5 of every 100 good emails to the spam folder (FPR). Which is worst depends on the cost (section 8).

F1 is a good choice when positives are rare and you need **both** precision and recall. It is a poor choice when a miss and a false alarm have **very different** costs, because F1 treats them as equal (Day 22 uses money). F1 also **ignores TN**: more correct "negative" answers do not change it.

**Quick check 3:** A model has precision 0.5 and recall 0.5. What is its F1?

**Interview answer:**
> "Precision is the share of predicted positives that are correct. Recall is the share of real positives that we find. F1 is their harmonic mean, so it is high only when both are high. I use them instead of accuracy when the positive class is rare."

---

## 4. The threshold moves the trade-off

A model gives a **score**, such as a probability. To get a label, we pick a **threshold** `t`: say "positive" when the score is `t` or higher.

| Step | What happens | Who | How |
|---|---|---|---|
| 1 | the model gives each row a score | model | `predict_proba` |
| 2 | you choose `t`, then score ≥ t gives "positive" | you and your code | 0.5 is only a default (Day 22) |
| 3 | you count TP, FP, FN, TN | your code | section 1 |

A **low** threshold calls many rows positive: you find more positives (higher recall) but make more false alarms (lower precision). A **high** threshold does the opposite.

### By hand: 8 made-up emails
The scores of the 4 spam emails are 0.9, 0.8, 0.6, 0.4. The scores of the 4 good emails are 0.7, 0.5, 0.3, 0.2.

| Threshold t | Called positive | TP | FP | Recall = TP ÷ 4 | FPR = FP ÷ 4 | Precision = TP ÷ (TP + FP) |
|---|---|---|---|---|---|---|
| 0.95 | none | 0 | 0 | 0.00 | 0.00 | (no one called) |
| 0.85 | 0.9 | 1 | 0 | 0.25 | 0.00 | 1.00 |
| 0.75 | 0.9, 0.8 | 2 | 0 | 0.50 | 0.00 | 1.00 |
| 0.65 | 0.9, 0.8, 0.7 | 2 | 1 | 0.50 | 0.25 | 0.67 |
| 0.55 | 0.9 to 0.6 | 3 | 1 | 0.75 | 0.25 | 0.75 |
| 0.45 | 0.9 to 0.5 | 3 | 2 | 0.75 | 0.50 | 0.60 |
| 0.35 | 0.9 to 0.4 | 4 | 2 | 1.00 | 0.50 | 0.67 |
| 0.25 | 0.9 to 0.3 | 4 | 3 | 1.00 | 0.75 | 0.57 |
| 0.10 | all 8 | 4 | 4 | 1.00 | 1.00 | 0.50 |

At 0.95 nobody is positive: recall 0 and FPR 0. At 0.1 everybody is positive: recall 1 and FPR 1. Between them, **recall and FPR go up together**. These nine (FPR, recall) pairs are the points of the ROC curve in section 5.

### The real emails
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

print("threshold   TP  FP   FN | precision recall   FPR")
for t in [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]:
    pred = scores >= t
    tp, fp = int((pred & (truth == 1)).sum()), int((pred & (truth == 0)).sum())
    fn, tn = int((~pred & (truth == 1)).sum()), int((~pred & (truth == 0)).sum())
    print(f"{t:>9} {tp:>4}{fp:>4}{fn:>5} | {tp / (tp + fp):>9.3f}{tp / (tp + fn):>7.3f}{fp / (fp + tn):>7.3f}")
```
```output
threshold   TP  FP   FN | precision recall   FPR
      0.1  273 136    0 |     0.667  1.000  0.326
      0.3  258  48   15 |     0.843  0.945  0.115
      0.5  241  20   32 |     0.923  0.883  0.048
      0.7  218  12   55 |     0.948  0.799  0.029
      0.9  172   3  101 |     0.983  0.630  0.007
     0.99  103   1  170 |     0.990  0.377  0.002
```

![Precision, recall and FPR of the spam model at every threshold](plots/threshold_sweep.png)

Going from 0.1 to 0.99, **precision rises and recall falls**. This is the **precision–recall trade-off**: you cannot raise one for free. For a spam filter, a threshold near 0.9 keeps only a few good emails in the spam folder (3 of 417), but 101 spam emails reach the inbox. Choosing the best threshold is Day 22.

**Quick check 4:** You lower the threshold from 0.5 to 0.3. Do TP and FP go up or down?

**Interview answer:**
> "Precision and recall pull against each other. A lower threshold finds more positives but adds false alarms. The threshold is a business choice, not 0.5 by habit."

---

## 5. ROC curve and AUC

**Definition:** The **ROC curve** plots **recall (TPR)** on the up axis against **FPR** on the right axis, for **every** threshold. "ROC" means receiver operating characteristic, an old radar name.

| Step | What happens | How |
|---|---|---|
| 1 | sort all rows by score, highest first | `np.argsort(-scores)` |
| 2 | walk down the list: a positive row moves the point **up** by 1 ÷ (all positives), a negative row moves it **right** by 1 ÷ (all negatives) | `np.cumsum` |
| 3 | equal scores: only the **last** row of the group is a point | `np.diff` |

A perfect model goes straight up, then right: the top-left corner. Random guessing is the diagonal.

### AUC: the area, and what it means
**AUC** (area under the curve) is the area below the ROC curve. For the 8 emails the area is **0.8125**. There is a second, simpler way to see it:

> **ROC-AUC is the probability that a random positive row gets a higher score than a random negative row.**

By hand: 4 spam and 4 good emails make 4 × 4 = **16 pairs**. Count the pairs where the spam score is higher. Spam 0.9 beats all 4 good emails. Spam 0.8 beats all 4. Spam 0.6 beats 3 (0.5, 0.3, 0.2). Spam 0.4 beats 2 (0.3, 0.2). That is 4 + 4 + 3 + 2 = 13 pairs.

13 ÷ 16 = **0.8125**. Both ways agree. A pair with **equal** scores counts as one half.

| AUC | Meaning |
|---|---|
| 1.0 | every positive is above every negative |
| 0.5 | no better than a coin |
| below 0.5 | the model ranks the **wrong way** (flip it) |

AUC uses **only the order** of the scores. It does not depend on one threshold, and it does not tell you if the probabilities are right.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/spambase.csv")
X, y = data.drop(columns="class").to_numpy(), data["class"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)).fit(X[train], y[train])
scores, truth = model.predict_proba(X[val])[:, 1], y[val]

def roc_points(y_true, s):
    rank = np.argsort(-s, kind="stable")
    y_sorted, s_sorted = y_true[rank], s[rank]
    tp, fp = np.cumsum(y_sorted), np.cumsum(1 - y_sorted)
    last = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]      # last row of each distinct score
    return np.r_[0, fp[last] / fp[-1]], np.r_[0, tp[last] / tp[-1]]

fpr, tpr = roc_points(truth, scores)
area = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)                       # one trapezoid for each step
library = roc_curve(truth, scores, drop_intermediate=False)
print("same points as scikit-learn:", np.allclose(fpr, library[0]) and np.allclose(tpr, library[1]))
print(f"points {len(fpr)} | area {area:.4f} | roc_auc_score {roc_auc_score(truth, scores):.4f}")

pos, neg = scores[truth == 1], scores[truth == 0]
print(f"pairs {len(pos) * len(neg)} | positive scored higher in {(pos[:, None] > neg[None, :]).mean():.4f}")
print(f"all scores divided by 10: AUC {roc_auc_score(truth, scores / 10):.4f}")
```
```output
same points as scikit-learn: True
points 676 | area 0.9782 | roc_auc_score 0.9782
pairs 113841 | positive scored higher in 0.9782
all scores divided by 10: AUC 0.9782
```

The three ways agree. Dividing every score by 10 does **not** change the AUC, because the order is the same. (It would change the best threshold.)

![The ROC and precision-recall curves of three churn models](plots/roc_pr_churn.png)

The left picture shows the ROC curves of the churn models of section 9. The right picture belongs to section 6.

**Quick check 5:** A model has ROC-AUC 0.80. What does "0.80" say about a random spam email and a random good email?

**Interview answer:**
> "ROC-AUC is the probability that a random positive gets a higher score than a random negative. It measures the ranking quality over all thresholds, not the quality at one threshold."

---

## 6. Precision–recall curve and average precision

**Definition:** The **PR curve** plots **precision** against **recall** for every threshold. Its area is the **PR-AUC**. We usually calculate it as **average precision (AP)**: after each positive row, take the precision, and average these numbers.

```text
AP = sum over thresholds of  (recall now − recall before) × precision now
```

### By hand, the same 8 emails
Walk down the list (highest score first). Each time you meet a spam email, recall goes up by 1 ÷ 4 = 0.25.

| Rows so far | Spam found | Precision there | Recall step |
|---|---|---|---|
| 0.9 | 1 | 1 ÷ 1 = 1.000 | 0.25 |
| 0.9, 0.8 | 2 | 2 ÷ 2 = 1.000 | 0.25 |
| 0.9, 0.8, 0.7, 0.6 | 3 | 3 ÷ 4 = 0.750 | 0.25 |
| 0.9 down to 0.4 (6 rows) | 4 | 4 ÷ 6 = 0.667 | 0.25 |

AP = 0.25 × (1.000 + 1.000 + 0.750 + 0.667) = **0.854**.

### The baseline is the share of positives
A model that guesses at random has precision equal to the **share of positives**, at every recall. So the PR curve of a random model is a **flat line at the positive share**. For churn that is 0.163. For ROC, random is always 0.5.

### Why ROC-AUC can look too good for a rare class
By hand: 10,000 payments, 20 are fraud. A model finds 16 of them (recall 0.80) with 100 false alarms.

```text
FPR       = 100 ÷ 9,980 = 0.010       → a point very near the top-left of the ROC curve
precision = 16 ÷ (16 + 100) = 0.138   → of 116 alarms, only 16 are real fraud
```

FPR divides by the **huge** group of negatives, so even 100 false alarms look small. Precision does **not** use TN, so it feels every false alarm. Here is a real case, the **churn** validation rows. A scaled logistic regression learns from the training rows. We calculate the PR points ourselves.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn").to_numpy(), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)).fit(X[train], y[train])
scores, truth = model.predict_proba(X[val])[:, 1], y[val]

def average_precision(y_true, s):
    rank = np.argsort(-s, kind="stable")
    y_sorted, s_sorted = y_true[rank], s[rank]
    tp, fp = np.cumsum(y_sorted), np.cumsum(1 - y_sorted)
    last = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]
    precision, recall = tp[last] / (tp[last] + fp[last]), tp[last] / tp[-1]
    return np.sum(np.diff(np.r_[0, recall]) * precision)

print(f"churners in validation: {truth.sum()} of {len(truth)} = {truth.mean():.3f}")
print(f"ROC-AUC {roc_auc_score(truth, scores):.4f}")
print(f"average precision: ours {average_precision(truth, scores):.4f} | scikit-learn {average_precision_score(truth, scores):.4f}")
print(f"a random model would get ROC-AUC 0.5 and average precision about {truth.mean():.3f}")
```
```output
churners in validation: 77 of 472 = 0.163
ROC-AUC 0.9182
average precision: ours 0.6995 | scikit-learn 0.6995
a random model would get ROC-AUC 0.5 and average precision about 0.163
```

ROC-AUC **0.918** sounds excellent. Average precision **0.70** is much lower, and it is far above the random line (0.163), so the model does learn something. The PR curve is the **honest** view for rare positives. (The right picture of section 5 shows both.)

| | ROC curve / ROC-AUC | PR curve / average precision |
|---|---|---|
| axes | recall against FPR | precision against recall |
| random model | 0.5 | the positive share |
| uses TN | yes (in FPR) | no |
| good when | classes are about equal | positives are rare and you care about them |

**Quick check 6:** A dataset has 2% positives. What average precision does a random model get?

**Interview answer:**
> "ROC-AUC compares recall with the false-positive rate, which divides by all negatives, so it can look very good when positives are rare. PR-AUC uses precision, which feels every false alarm. For rare events I report PR-AUC and compare it with the positive share."

---

## 7. More than two classes: macro, micro, weighted

With K classes, each class has its **own** precision, recall and F1. We read one class at a time: that class is "positive" and all others are "negative". Then we need **one number** for all classes. There are three ways.

| Average | How | Every... counts equally |
|---|---|---|
| **macro** | the plain mean of the K F1 values | **class** (a rare class matters as much as a big one) |
| **weighted** | the mean, weighted by the number of true rows of each class | **row** (almost like accuracy) |
| **micro** | add all TP, FP and FN of all classes, then calculate one F1 | **row** (for single-label problems it equals accuracy) |

### By hand: 3 classes, 100 made-up rows
The rows are the truth, the columns are the prediction (as in Day 19).

| | pred A | pred B | pred C | row total |
|---|---|---|---|---|
| **true A** | 85 | 4 | 1 | 90 |
| **true B** | 3 | 4 | 1 | 8 |
| **true C** | 1 | 1 | 0 | 2 |

| Class | TP | FP (column − TP) | FN (row − TP) | F1 = 2TP ÷ (2TP + FP + FN) |
|---|---|---|---|---|
| A | 85 | 4 | 5 | 170 ÷ 179 = 0.950 |
| B | 4 | 5 | 4 | 8 ÷ 17 = 0.471 |
| C | 0 | 2 | 2 | 0 ÷ 4 = 0 |

- **macro** F1 = (0.9497 + 0.4706 + 0) ÷ 3 = **0.473**
- **weighted** F1 = (90 × 0.9497 + 8 × 0.4706 + 2 × 0) ÷ 100 = **0.892**
- **micro** F1: TP = 89, FP = 11, FN = 11, so 178 ÷ (178 + 11 + 11) = **0.890**, the same as the accuracy 89 ÷ 100.

The model is **bad** on the two small classes. Macro (0.473) shows it. Weighted and micro (about 0.89) hide it, because class A has 90 of the 100 rows.

```python
import numpy as np
from sklearn.metrics import classification_report, f1_score

cm = np.array([[85, 4, 1], [3, 4, 1], [1, 1, 0]])                  # made up: rows = truth, columns = prediction
y_true = np.repeat([0, 1, 2], cm.sum(axis=1))
y_pred = np.concatenate([np.repeat([0, 1, 2], row) for row in cm])
print(classification_report(y_true, y_pred, target_names=["A", "B", "C"], digits=3, zero_division=0))
for average in ["macro", "weighted", "micro"]:
    print(f"{average:<9} F1 {f1_score(y_true, y_pred, average=average):.3f}")
```
```output
              precision    recall  f1-score   support

           A      0.955     0.944     0.950        90
           B      0.444     0.500     0.471         8
           C      0.000     0.000     0.000         2

    accuracy                          0.890       100
   macro avg      0.467     0.481     0.473       100
weighted avg      0.895     0.890     0.892       100

macro     F1 0.473
weighted  F1 0.892
micro     F1 0.890
```

`classification_report` prints precision, recall and F1 for each class, with `support` (the number of true rows), and the averages. Day 19 used the same idea for the ten digits.

Use **macro** when every class matters, also the rare ones (the usual safe choice). Use **weighted** for the overall quality in proportion to class sizes.

**Quick check 7:** In the 3-class table, what is the recall of class C?

**Interview answer:**
> "Macro averages the per-class scores, so a rare class counts as much as a common one. Weighted uses the class sizes, and micro pools all counts, which equals accuracy for single-label problems. I report macro when the rare classes matter."

---

## 8. Choose the metric from the cost

**By hand: fraud.** 10,000 payments, 100 are fraud. A miss costs **500**, a false alarm costs **5** (made-up costs). Two models:

| | FN | FP | cost = 500·FN + 5·FP | errors | accuracy | recall | precision |
|---|---|---|---|---|---|---|---|
| **A** | 3 | 40 | 1,500 + 200 = **1,700** | 43 | 0.9957 | 0.970 | 0.708 |
| **B** | 8 | 10 | 4,000 + 50 = **4,050** | 18 | 0.9982 | 0.920 | 0.902 |

Accuracy and precision say **B** is better. The cost says **A** is better, by a lot. **Recall** agrees with the cost, because a miss is the expensive mistake.

**Rule:** find the **expensive** mistake, then watch the metric that sees it.

| Situation | Expensive mistake | Watch this metric |
|---|---|---|
| fraud, a serious disease, a safety check | **miss** (FN) | **recall**, at a precision you can afford |
| spam filter, banning a user, a legal alarm | **false alarm** (FP) | **precision** (or FPR) |
| rare positives, both mistakes matter | both | **F1** or **PR-AUC** |
| ranking: whom to call first | the order | ROC-AUC or PR-AUC |
| balanced classes, equal costs | any | accuracy |

In section 4, the spam filter at threshold 0.9 had precision 0.983 (good emails are almost safe) and recall 0.630. Pick the metric **before** you look at the results, so you cannot tune the story to the numbers. Turning costs into one threshold is Day 22.

**Quick check 8:** A system flags tax returns for a human check. A human check is cheap. A missed cheater is expensive. Which metric?

**Interview answer:**
> "I start from the cost of each mistake. If a miss is expensive, like fraud, I watch recall. If a false alarm is expensive, like a good email lost in spam, I watch precision. With rare positives I use PR-AUC and F1, not accuracy."

---

## 9. The improve ladder: accuracy → F1 → PR-AUC

**The job:** find the churn customers. Positive = left. The validation rows have 77 churners among 472. The baseline V0 says "nobody leaves". The models learn from the training rows. All use the threshold 0.5 for accuracy and F1.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/churn.csv")
X, y = data.drop(columns="churn"), data["churn"].to_numpy()
order = np.random.default_rng(42).permutation(len(y))
a = int(0.70 * len(y))
train, val = order[:a], order[a:a + int(0.15 * len(y))]
truth = y[val]

models = {"V1 logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000)),
          "V2 gradient boosting": HistGradientBoostingClassifier(random_state=0),
          "V3 random forest": RandomForestClassifier(300, random_state=0)}
results = {"V0 nobody leaves": np.zeros(len(val))}
for name, model in models.items():
    results[name] = model.fit(X.iloc[train], y[train]).predict_proba(X.iloc[val])[:, 1]

print(f"{'':<24}accuracy recall    F1 ROC-AUC PR-AUC")
for name, s in results.items():
    pred = (s >= 0.5).astype(int)
    print(f"{name:<24}{accuracy_score(truth, pred):>8.3f}{recall_score(truth, pred):>7.3f}{f1_score(truth, pred, zero_division=0):>6.3f}"
          f"{roc_auc_score(truth, s):>8.3f}{average_precision_score(truth, s):>7.3f}")
```
```output
                        accuracy recall    F1 ROC-AUC PR-AUC
V0 nobody leaves           0.837  0.000 0.000   0.500  0.163
V1 logistic regression     0.873  0.338 0.464   0.918  0.699
V2 gradient boosting       0.943  0.805 0.821   0.980  0.913
V3 random forest           0.953  0.805 0.849   0.981  0.920
```

**Read it honestly:**
- **V0** has accuracy 0.837 and finds **nobody**. Its PR-AUC (0.163) is the positive share.
- **V1** has accuracy 0.873. That is only 3.6 points above V0. It looks fine, but it finds **only a third** of the churners (recall 0.338, F1 0.464). Its ROC-AUC (0.918) also looks fine. **PR-AUC (0.699)** is the number that shows the weakness.
- **V2 and V3** are much better on **all** the columns: F1 about 0.82 and 0.85, PR-AUC about 0.91 and 0.92.
- **V2 against V3 is a tie.** The validation set has only 77 churners. One more found churner moves recall by 1.3 points. The differences (0.943 against 0.953 accuracy, 0.913 against 0.920 PR-AUC) are too small to pick a winner. We would choose by speed, simplicity, or by CV (Day 40).

So the ladder is not only about better models. It is also about **better numbers to look at**: accuracy barely separates V0 from V1 (0.837 and 0.873), while recall and F1 show the gap at once, and PR-AUC shows how much V1 ranks worse than V2 and V3.

**Quick check 9:** Why does V1 have a high ROC-AUC but a low recall?

**Interview answer:**
> "For imbalanced data I move from accuracy to F1 and then to PR-AUC. Accuracy hides the rare class. ROC-AUC can still look good. PR-AUC and recall at a chosen precision show how well we find the rare positives."

---

## 10. Error analysis: which churners does the random forest miss?

We use V3 at threshold 0.5 and split the validation rows into four groups. Then we compare **who** is in each group.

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
pred = (scores >= 0.5).astype(int)

group = np.select([(truth == 1) & (pred == 1), (truth == 1) & (pred == 0), (truth == 0) & (pred == 1)],
                  ["caught (TP)", "missed (FN)", "false alarm (FP)"], "left alone (TN)")
table = pd.DataFrame({"rows": 1, "complained": X.iloc[val]["complaints"].to_numpy(),
                      "still active": (X.iloc[val]["status"].to_numpy() == 1) * 1,
                      "seconds of use": X.iloc[val]["seconds_of_use"].to_numpy()}).groupby(group)
print(table.agg({"rows": "sum", "complained": "mean", "still active": "mean", "seconds of use": "mean"}).round(2))
print("scores of the missed churners:", np.sort(scores[(truth == 1) & (pred == 0)]).round(2))
complained = X.iloc[train]["complaints"].to_numpy() == 1
print(f"training rows: churn rate {y[train][complained].mean():.2f} if the customer complained, {y[train][~complained].mean():.2f} if not")
```
```output
                  rows  complained  still active  seconds of use
caught (TP)         62        0.44          0.21         1703.24
false alarm (FP)     7        0.00          0.00          125.86
left alone (TN)    388        0.01          0.86         4932.51
missed (FN)         15        0.07          0.53         1547.60
scores of the missed churners: [0.01 0.1  0.11 0.12 0.13 0.22 0.24 0.24 0.28 0.29 0.35 0.38 0.39 0.45
 0.45]
training rows: churn rate 0.83 if the customer complained, 0.10 if not
```

What the table says:
- **Complaints are a strong sign.** 44% of the caught churners had complained, but only 7% of the missed ones. (The last line of the output uses the training rows only.)
- The **missed** churners show fewer warning signs: 93% did not complain, and 53% are still active, against 21% of the caught ones. Their use (about 1,500 seconds) is as low as that of the caught churners (about 1,700), so low use alone does not tell them apart.
- All 7 **false alarms** are non-active lines with almost no use (about 126 seconds). The model thinks they are leaving, and here they did not. We cannot know why from these columns.
- The scores of the missed churners are **not all near 0**: 14 of 15 are between 0.10 and 0.45. A lower threshold would catch several of them, with more false alarms. Day 22 does this with costs.

The limit: 15 and 7 are small counts. This is a hint for the next experiment, not a proof.

**Quick check 10:** The model misses churners who never complained. Name one new column that might help.

**Interview answer:**
> "I split the validation rows into caught, missed, false alarms and correct negatives, and compare them. In churn, most missed customers had not complained, and 14 of their 15 scores were between 0.10 and 0.45, so a lower threshold would catch several."

---

## 11. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `confusion_matrix(y_true, y_pred)` | the four counts | every yes/no model | class 0 is first: `[[TN, FP], [FN, TP]]` |
| `precision_score`, `recall_score`, `f1_score` | one metric | quick checks | the default positive class is label 1. Use `pos_label` or `average=` otherwise |
| `classification_report` | per-class precision, recall, F1, support, averages | a full view | `zero_division=0` hides a warning when a class is never predicted |
| `roc_curve`, `roc_auc_score` | ROC points and AUC | ranking quality | give **scores**, not 0/1 labels. For many classes, set `multi_class` |
| `precision_recall_curve`, `average_precision_score` | PR points and AP | rare positives | the baseline is the positive share |
| `cross_val_score(scoring=...)` | the metric inside CV | model choice | strings: `"f1"`, `"roc_auc"`, `"average_precision"` |

---

## 12. The workflow and day summary

```text
name the positive class → find the expensive mistake → choose the metric BEFORE the experiment
→ split → baseline (majority class) → model → confusion matrix at one threshold
→ ROC and PR curves over all thresholds → look at the missed and false-alarm rows
```

| Idea | One line |
|---|---|
| TP, FP, FN, TN | the four outcomes. `[[TN, FP], [FN, TP]]` in scikit-learn |
| Accuracy | right ÷ all. A bad choice for rare positives |
| Precision, recall | TP ÷ predicted positive, TP ÷ real positive |
| F1 | harmonic mean. 2TP ÷ (2TP + FP + FN) |
| Threshold | lower: more recall and more false alarms |
| ROC-AUC | P(random positive scores above random negative). Random = 0.5 |
| PR-AUC (AP) | honest for rare positives. Random = positive share |
| Macro, micro, weighted | classes equal, pooled counts, class sizes |
| The choice | start from the cost of each mistake |

**Done when:** you can compute precision, recall and F1 on paper from a 2×2 table (try TP = 30, FP = 20, FN = 10, TN = 940), and say which mistake costs more in fraud and in spam.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
