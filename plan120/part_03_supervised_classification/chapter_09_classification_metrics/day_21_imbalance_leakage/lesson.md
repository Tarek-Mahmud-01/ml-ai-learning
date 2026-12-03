# Day 21 — Imbalanced data and data leakage: when the score lies

[← Day page](README.md)

Day 20 showed that accuracy can hide a rare class. Today we **fix** the problem in three ways, and we learn the second big way a score can lie: **data leakage**.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. The shared code is in [fraud_tools.py](fraud_tools.py): it loads the tables and makes the Day 1 split.

**The data.**

| Data | One row is... | The **positive** class (label 1) |
|---|---|---|
| `payments_sim.csv` | one card payment. **Made up by us** with a random number generator: 30,000 rows, exactly 2% fraud | fraud |
| `churn.csv` | one phone customer (the real table of Days 20 and 22): 3,150 rows, 15.7% churn | the customer **left** |
| `spambase.csv` | one e-mail (the real table of Days 16 to 28). Only in `dataset_practice.md` | spam |

We use the Day 1 split (seed 42): 70% training, 15% validation, 15% test. We choose with **5-fold stratified cross-validation (CV) on the training rows** (Day 26). The validation rows are a second look. The **test rows stay locked**. Real fraud data is private, so the payments are made up; section 6 repeats the main result on the **real** churn table.

---

## 1. The idea: accuracy lies

**A story.** A bank checks 1,000 payments. Only 20 are fraud. A lazy "model" says **"no fraud" every time**. It is right for 980 payments: accuracy **98%**. It has found **no** fraud at all.

**Definition:** a data set has **class imbalance** when one class (the **majority** class) has far more rows than another (the **minority** class). Here fraud is the minority, and it is the one we want to find.

Day 20 said: compare accuracy with a **baseline**, and look at recall and PR-AUC. Now the made-up payments:

```python
import pandas as pd
from fraud_tools import split_rows

table = pd.read_csv("datasets/payments_sim.csv")
train, val, test = split_rows(len(table))
print(f"rows: train {len(train)}, validation {len(val)}, test {len(test)} (the test rows stay locked)")
for name, rows in [("train", train), ("validation", val)]:
    part = table.iloc[rows]
    print(f"{name:10s} {part['fraud'].sum():3d} fraud among {len(part):5d} payments = {part['fraud'].mean():.2%}")
print(table.iloc[train].groupby("fraud").mean().round(2).to_string())
```
```output
rows: train 21000, validation 4500, test 4500 (the test rows stay locked)
train      422 fraud among 21000 payments = 2.01%
validation  92 fraud among  4500 payments = 2.04%
       amount   hour  distance_km  payments_last_hour  foreign  online  card_age_days
fraud
0       82.41  13.46        11.93                1.00     0.05    0.40         1049.0
1      166.62   9.23        34.46                2.17     0.25    0.66          411.5
```

Fraud payments are bigger, farther from home, younger cards, and they come in bursts. But the two groups **overlap**, so it is not easy. Now the trap, with the Day 1 split:

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fraud_tools import payments_split

X, y, X_val, y_val, names = payments_split()
models = {"always 'no fraud'": DummyClassifier(strategy="prior"),
          "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))}
print("model                accuracy  recall  ROC-AUC  PR-AUC")
for name, model in models.items():
    score = model.fit(X, y).predict_proba(X_val)[:, 1]
    pred = (score >= 0.5).astype(int)
    print(f"{name:20s} {accuracy_score(y_val, pred):8.4f} {recall_score(y_val, pred):7.3f} {roc_auc_score(y_val, score):8.3f} {average_precision_score(y_val, score):7.3f}")
tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
print(f"logistic regression: caught {tp} of {tp + fn} fraud, {fp} false alarms, {fn} missed")
```
```output
model                accuracy  recall  ROC-AUC  PR-AUC
always 'no fraud'      0.9796   0.000    0.500   0.020
logistic regression    0.9856   0.359    0.948   0.623
logistic regression: caught 33 of 92 fraud, 6 false alarms, 59 missed
```

Read the table with care:
- The lazy model has accuracy 0.9796. The logistic regression has 0.9856, only **0.6 points** more. Yet the lazy model finds **0 of 92** fraud rows, and the logistic regression finds **33**.
- **ROC-AUC 0.948** looks excellent. **PR-AUC 0.623** is the honest number (Day 20). A random model gets a PR-AUC equal to the **share of fraud**, 0.020 here.
- The model **misses** 59 of 92 fraud rows. At the 0.5 cut it is very careful: only 6 false alarms.

**Why does the model miss so much?** The model gives every payment a **probability** of fraud. Fraud is rare and the two groups overlap, so even a suspicious payment often gets a probability **below 0.5**. Only 39 of the 4,500 payments reach 0.5 (33 + 6 in the last line), and the cut 0.5 calls all the others "normal". (The training loss of Day 18 is an **average** over rows, so the 98% normal rows also decide most of the fit.)

**Quick check:** a model says "no fraud" for 10,000 payments, and 50 of them are fraud. What are its accuracy and its recall?

**Interview answer:**
> "With a rare class, accuracy is dominated by the majority class, so a model that never finds the rare class can still score 98%. I compare with the majority baseline and look at recall, precision and PR-AUC. The baseline PR-AUC is the share of positives."

---

## 2. Fix 1: class weights

**Idea.** Tell the loss that a rare row is **more important**. Then a mistake on a fraud row costs more during training.

**Definition:** a **class weight** is a number that multiplies the loss of every row of that class. The usual "balanced" choice gives every class the **same total weight**:

```text
w_c = n ÷ (k × n_c)
```

`n` is the number of rows, `k` the number of classes, `n_c` the number of rows in class `c`.

### By hand: 1,000 payments, 20 fraud
```text
normal: w = 1000 ÷ (2 × 980) = 0.5102     total weight 980 × 0.5102 = 500
fraud:  w = 1000 ÷ (2 × 20)  = 25         total weight  20 × 25     = 500
```
Each class now has the same total weight, 500. One fraud row counts as much as **49** normal rows (25 ÷ 0.5102). In the log loss of Day 18, every row's term is multiplied by its weight: `L = −(1/n) Σ w(yᵢ) · [yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ)]`.

```python
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from fraud_tools import payments_split

X, y, X_val, y_val, names = payments_split()
n, k = len(y), 2
counts = np.bincount(y)
mine = n / (k * counts)                                     # w_c = n / (k * n_c)
print("rows of each class:", counts.tolist())
print("my weights:          ", mine.round(4).tolist())
print("scikit-learn weights:", compute_class_weight("balanced", classes=np.array([0, 1]), y=y).round(4).tolist())
print("weight of all normal rows:", round(mine[0] * counts[0], 1), "| weight of all fraud rows:", round(mine[1] * counts[1], 1))
```
```output
rows of each class: [20578, 422]
my weights:           [0.5103, 24.8815]
scikit-learn weights: [0.5103, 24.8815]
weight of all normal rows: 10500.0 | weight of all fraud rows: 10500.0
```

**A weight is the same as copying rows.** A weight of 5 for fraud gives the same coefficients as writing every fraud row 5 times (`dataset_practice.md`, lesson 2, checks it). Weights are cheaper: no extra rows, no extra time. Now we turn the weight of fraud up, and watch the validation rows:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fraud_tools import payments_split

X, y, X_val, y_val, names = payments_split()
print("fraud weight  recall precision  false alarms  PR-AUC")
for w in [1, 3, 10, 25]:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight={0: 1, 1: w})).fit(X, y)
    score = model.predict_proba(X_val)[:, 1]
    pred = (score >= 0.5).astype(int)
    fp = confusion_matrix(y_val, pred)[0, 1]
    print(f"{w:12d} {recall_score(y_val, pred):7.3f} {precision_score(y_val, pred):9.3f} {fp:13d} {average_precision_score(y_val, score):7.3f}")
```
```output
fraud weight  recall precision  false alarms  PR-AUC
           1   0.359     0.846             6   0.623
           3   0.500     0.648            25   0.619
          10   0.652     0.395            92   0.618
          25   0.804     0.230           248   0.612
```

A bigger weight gives **more recall** and **less precision**: the model flags more payments. (This table uses a weight ratio of 25 to 1. The "balanced" rule above gives a ratio of 49 to 1, so it goes even further: section 6.) The PR-AUC hardly moves (0.623 down to 0.612). That is the key fact of this day: **a weight does not teach the model to rank fraud better. It moves the model to another point on the same precision-recall curve.** (The **operating point** is the pair of recall and precision that the model has at one cut.) You will see this in a picture in section 5.

**When to use:** a missed positive is much worse than a false alarm, and the model uses a loss that accepts weights (logistic regression, trees, forests, SVM: `class_weight`; XGBoost: `scale_pos_weight`, Day 32). **Careful:** the model's probabilities are no longer honest (a score of 0.7 does not mean 70%). If you need real probabilities, re-calibrate (Day 22).

**Quick check:** 900 rows of class A and 100 rows of class B. What is the balanced weight of each class?

**Interview answer:**
> "A class weight multiplies the loss of the rare class, so mistakes on it cost more. The balanced rule is n divided by k times the class count. It is the same as copying the rare rows. It raises recall and lowers precision, but it mostly moves the operating point and does not improve the ranking."

---

## 3. Fix 2: re-sampling (random, SMOTE, SMOTE-Tomek)

**Idea.** Change the **training table** so that the classes are more equal. We never touch the validation or test rows.

| Method | What it does | Good | Careful |
|---|---|---|---|
| **random over-sampling** | copy minority rows, chosen at random, until the classes are equal | simple, keeps all information | exact copies: a flexible model **memorises** them; slow to train |
| **random under-sampling** | delete majority rows at random until the classes are equal | fast, small | throws away data (here, 20,156 of 20,578 normal rows) |
| **SMOTE** | **make new** minority rows between real ones (below) | no exact copies | needs numbers on a similar scale; can invent odd points |
| **SMOTE-Tomek** | SMOTE, then remove the pairs that sit on the border (below) | cleaner border | slower |

### SMOTE: new points on a line
SMOTE means **S**ynthetic **M**inority **O**ver-sampling **TE**chnique. For each new row:

| Step | What happens | How |
|---|---|---|
| 1 | pick a real minority row `xᵢ` | at random |
| 2 | find its `k` nearest **minority** neighbours (Day 23 distance) | `k = 5` is the usual default |
| 3 | pick one of them, `x_nn`, at random | at random |
| 4 | pick a random number `λ` from 0 to 1 | at random |
| 5 | the new row is a point on the line between the two | `x_new = xᵢ + λ · (x_nn − xᵢ)` |

`λ = 0` gives `xᵢ`, `λ = 1` gives `x_nn`, and `λ = 0.5` gives the middle.

### By hand: five made-up fraud points
Two numbers each: (distance ÷ 10 km, amount ÷ 100). The points are A = (1, 2), B = (2, 4), C = (4, 3), D = (5, 5), E = (8, 1). Take `k = 2` and `xᵢ = A`:

```text
distance A to B = √((2−1)² + (4−2)²) = √5  = 2.236     ← nearest
distance A to C = √((4−1)² + (3−2)²) = √10 = 3.162     ← second
distance A to D = 5.000,  A to E = 7.071
x_nn = B and λ = 0.5:  x_new = (1, 2) + 0.5 × ((2, 4) − (1, 2)) = (1, 2) + 0.5 × (1, 2) = (1.5, 3)
```

Here is SMOTE from scratch (8 lines). The helper `on_a_segment` (in `fraud_tools.py`) tests that a new point really lies on a line between a point and one of its `k` nearest neighbours. Then the library's SMOTE runs on a small table with 20 made-up normal rows:

```python
import numpy as np
from imblearn.over_sampling import SMOTE
from fraud_tools import on_a_segment

# five made-up fraud payments: (distance in 10 km, amount in 100)
fraud = np.array([[1.0, 2.0], [2.0, 4.0], [4.0, 3.0], [5.0, 5.0], [8.0, 1.0]])


def smote(X_min, n_new, k=5, seed=0):
    """New minority points: each lies on the line between a minority point and one of its k nearest minority neighbours."""
    rng = np.random.default_rng(seed)
    d = np.linalg.norm(X_min[:, None, :] - X_min[None, :, :], axis=2)    # all distances between minority points
    np.fill_diagonal(d, np.inf)                                         # a point is not its own neighbour
    nearest = np.argsort(d, axis=1)[:, :k]                              # the k nearest neighbours of each point
    i = rng.integers(0, len(X_min), n_new)                              # start point of each new point
    j = nearest[i, rng.integers(0, k, n_new)]                           # one of its neighbours
    lam = rng.random((n_new, 1))                                        # how far along the line (0 to 1)
    return X_min[i] + lam * (X_min[j] - X_min[i])


mine = smote(fraud, 6, k=2)
print("my 6 new points:\n", mine.round(2))
print("all on a segment:", all(on_a_segment(p, fraud, 2) for p in mine))
X_all = np.vstack([fraud, np.random.default_rng(1).normal(5, 2.5, (20, 2))])      # 20 normal payments (made up)
y_all = np.r_[np.ones(5, int), np.zeros(20, int)]
X_new, y_new = SMOTE(k_neighbors=2, random_state=0).fit_resample(X_all, y_all)
library = X_new[len(X_all):]
print("SMOTE of imbalanced-learn adds", len(library), "points, classes now", np.bincount(y_new).tolist(),
      "| all on a segment:", all(on_a_segment(p, fraud, 2) for p in library))
```
```output
my 6 new points:
 [[5.57 2.21]
 [4.27 3.54]
 [2.91 3.54]
 [3.87 3.06]
 [3.63 3.18]
 [1.01 2.  ]]
all on a segment: True
SMOTE of imbalanced-learn adds 15 points, classes now [20, 20] | all on a segment: True
```

The two programs use different random numbers, so their points differ. They follow the **same rule**, and both pass the test. The picture shows the idea on the real fraud rows: each orange triangle sits between blue dots.

![SMOTE draws new points between real fraud rows](plots/smote_idea.png)

**Care points for SMOTE.**
- It uses **distances**, so scale the columns first (Day 23). Our code scales inside the pipeline.
- A point **between** two rows can be nonsense. The mean of hour 23 and hour 1 is hour 12. A middle value of a yes/no column is 0.5. For mixed data use `SMOTENC` (it copies the most common category of the neighbours). It is not run here.
- It does not add **information**: it only draws more points where the minority already is. With fewer than `k + 1` minority rows it cannot work (lower `k_neighbors`).

### Tomek links, SMOTE-Tomek and the row counts
**Definition:** a **Tomek link** is a pair of rows of **different** classes that are each other's **nearest neighbour**. Such a pair sits on the border between the classes, or one of them is noise. **SMOTE-Tomek** first makes the SMOTE rows, then removes both rows of every Tomek link. The border becomes cleaner.

**By hand** (one number for each row). Normal rows: 1, 2, 3, 7, 8. Fraud rows: 3.4, 6.6, 9.5. The nearest neighbour of 3.0 is 3.4 (distance 0.4), and the nearest neighbour of 3.4 is 3.0. So (3.0, 3.4) is a link. In the same way (7.0, 6.6) is a link. The fraud row 9.5 has nearest neighbour 8.0, but the nearest neighbour of 8.0 is 7.0, so 9.5 has no link.

```python
import numpy as np
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from fraud_tools import payments_split


def tomek_links(X, y):
    """Pairs (i, j) that are each other's nearest neighbour and have different classes."""
    nearest = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(X, return_distance=False)[:, 1]
    return [(i, int(j)) for i, j in enumerate(nearest) if i < j and nearest[j] == i and y[i] != y[j]]


line = np.array([[1.0], [2.0], [3.0], [7.0], [8.0], [3.4], [6.6], [9.5]])
labels = np.array([0, 0, 0, 0, 0, 1, 1, 1])
print("toy links:", [(float(line[i, 0]), float(line[j, 0])) for i, j in tomek_links(line, labels)])

X, y, X_val, y_val, names = payments_split()
Z = StandardScaler().fit_transform(X)
print("training rows: normal", int((y == 0).sum()), "| fraud", int(y.sum()))
rows = {}
for name, sampler in [("random over", RandomOverSampler(random_state=0)), ("random under", RandomUnderSampler(random_state=0)),
                      ("SMOTE", SMOTE(random_state=0)), ("SMOTE-Tomek", SMOTETomek(random_state=0))]:
    Z2, y2 = sampler.fit_resample(Z, y)
    rows[name] = len(y2)
    print(f"{name:13s} -> rows {len(y2):6d} | normal {int((y2 == 0).sum())} | fraud {int(y2.sum())}")
links = tomek_links(*SMOTE(random_state=0).fit_resample(Z, y))
print(f"Tomek links after SMOTE: {len(links)} | SMOTE-Tomek removed {rows['SMOTE'] - rows['SMOTE-Tomek']} rows = 2 x {len(links)}")
```
```output
toy links: [(3.0, 3.4), (7.0, 6.6)]
training rows: normal 20578 | fraud 422
random over   -> rows  41156 | normal 20578 | fraud 20578
random under  -> rows    844 | normal 422 | fraud 422
SMOTE         -> rows  41156 | normal 20578 | fraud 20578
SMOTE-Tomek   -> rows  41100 | normal 20550 | fraud 20550
Tomek links after SMOTE: 28 | SMOTE-Tomek removed 56 rows = 2 x 28
```

Random over-sampling and SMOTE give the same row counts (both bring the fraud rows up to 20,578), and random under-sampling keeps only 844 rows. Only a few rows are removed by the Tomek step (28 links among 41,156 rows), so SMOTE-Tomek behaves almost like SMOTE here. How many rows it removes depends on how close the two classes sit.

**Quick check:** SMOTE makes a new point from A = (2, 2) and its neighbour B = (6, 4), with λ = 0.25. Where is the new point?

**Interview answer:**
> "SMOTE creates new minority rows on the line between a minority row and one of its nearest minority neighbours: x_new = x + λ(x_nn − x). It avoids exact copies. I scale the features first, and I use it only on the training rows."

---

## 4. Re-sample inside the folds only

**A story.** A teacher makes a practice exam from the **same** questions as the real exam, with the numbers changed a little. Students who learn the practice exam get 100%. This does not show that they learned.

When we make extra rows **before** cross-validation, the copies or neighbours of one fraud row sit in the **fitting** folds, and the row itself sits in the **scored** fold. The model has "seen" the answer.

**The rule:** cut the data into folds **first**. Make the extra rows **inside each fold**, from the **fitting** rows only. Score the **untouched** rows. This is the "SMOTE only inside CV" of the course map.

There is a second fault. If the scored fold is also re-sampled, it has 50% fraud, and the precision you measure is for a world that does not exist. **Score on rows with the real class share.**

`imblearn.pipeline.make_pipeline` does the right thing: a re-sampling step works only when the pipeline is **fitted**, and never when it **predicts**.

```python
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from fraud_tools import payments_split

X, y, X_val, y_val, names = payments_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
forest = lambda: RandomForestClassifier(100, random_state=0, n_jobs=-1)


def line(name, truth, score):
    pred = (score >= 0.5).astype(int)
    print(f"{name:34s} {recall_score(truth, pred):6.3f} {precision_score(truth, pred):9.3f} {f1_score(truth, pred):6.3f} {average_precision_score(truth, score):7.3f}")


print("                                   recall precision     F1  PR-AUC")
# WRONG: make the extra rows first, then cross-validate
Z_all, y_all = SMOTE(random_state=0).fit_resample(StandardScaler().fit_transform(X), y)
line("WRONG: SMOTE, then CV", y_all, cross_val_predict(forest(), Z_all, y_all, cv=cv, method="predict_proba")[:, 1])
# RIGHT: SMOTE is a step inside every fold, and it sees the fitting rows only
pipe = make_pipeline(StandardScaler(), SMOTE(random_state=0), forest())
line("RIGHT: SMOTE inside each fold", y, cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1])
line("validation rows (the real answer)", y_val, pipe.fit(X, y).predict_proba(X_val)[:, 1])
```
```output
                                   recall precision     F1  PR-AUC
WRONG: SMOTE, then CV               0.991     0.977  0.984   0.999
RIGHT: SMOTE inside each fold       0.604     0.384  0.470   0.476
validation rows (the real answer)   0.598     0.451  0.514   0.545
```

The wrong way reports F1 **0.984** and PR-AUC 0.999. The right way reports F1 **0.470**. The validation rows, which no step has seen, say **0.514**. The wrong number is more than **twice** the true one, and it would make a bad model look perfect. (A random forest memorises well, so it shows the leak strongly. A logistic regression memorises little, so the copies leak less. But it still reports a far too good precision and F1, because of the second fault: the scored rows are 50% fraud.)

**Quick check:** your colleague balanced the classes with random over-sampling on the whole table, then split the rows into train and test. What is wrong?

**Interview answer:**
> "I re-sample only the fitting rows, inside each cross-validation fold, and I score on untouched rows with the real class share. If I make the extra rows before the split, copies of one row land on both sides and the score is inflated."

---

## 5. Choose the metric and the cut

**Metric.** After re-sampling or weighting, the model's scores are shifted, so accuracy and F1 at the 0.5 cut change a lot. Compare models with a number that does **not** depend on one cut: **PR-AUC** (Day 20). Then choose the cut separately.

**The cut.** Day 20 showed that 0.5 is only a default. We choose the cut that gives the best F1 on the **out-of-fold scores**: scores from `cross_val_predict`, where every training row is scored by a model that did not see it. Then we check it on the validation rows. (Day 22 chooses the cut from **money costs**.)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fraud_tools import payments_split

X, y, X_val, y_val, names = payments_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
out_of_fold = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]       # every row scored by a model that never saw it

precision, recall, cuts = precision_recall_curve(y, out_of_fold)
f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1])                   # one F1 for each cut
best = cuts[np.nanargmax(f1)]
print(f"best cut on the out-of-fold scores: {best:.3f} (F1 {np.nanmax(f1):.3f})")

score_val = model.fit(X, y).predict_proba(X_val)[:, 1]
print("cut     CV rows: recall precision F1 | validation rows: recall precision F1")
for cut in [0.5, best]:
    p, v = out_of_fold >= cut, score_val >= cut
    print(f"{cut:.3f}  {recall_score(y, p):14.3f} {precision_score(y, p):9.3f} {f1_score(y, p):.3f} | {recall_score(y_val, v):22.3f} {precision_score(y_val, v):9.3f} {f1_score(y_val, v):.3f}")
```
```output
best cut on the out-of-fold scores: 0.249 (F1 0.564)
cut     CV rows: recall precision F1 | validation rows: recall precision F1
0.500           0.372     0.813 0.511 |                  0.359     0.846 0.504
0.249           0.521     0.615 0.564 |                  0.511     0.635 0.566
```

The best cut is **0.249**, not 0.5. It was chosen on the CV rows only, and it **also** improves the validation rows (F1 0.504 to 0.566; recall 0.359 to 0.511). No weight and no new rows were needed.

![Weights and SMOTE move the point, not the curve](plots/pr_curves.png)

The picture shows the precision-recall curves of three models on the validation rows: plain, with class weights, and with SMOTE. The three curves lie **close together** (the plain model is a little higher in the middle). The markers show where each model stands at the 0.5 cut. The weights and SMOTE moved the model to the **right** along the curve (more recall, less precision). A lower cut on the plain model moves it in the same direction. All of these are ways to choose a point on one curve.

**Quick check:** why do we choose the cut on the out-of-fold scores, and not on the validation rows?

**Interview answer:**
> "Weights, re-sampling and a lower threshold mostly move the operating point along the same precision-recall curve. So I compare models with PR-AUC, and I choose the threshold on out-of-fold scores, from the cost of each mistake."

---

## 6. The improve ladder: baseline → weights → SMOTE → cut

Every row of the table is a model trained on the training rows. Choices come from CV; the validation rows are the check. The last column is a **made-up cost**: a missed fraud costs 50, a false alarm costs 1 (the cost of a short phone call). The code only puts together the pieces of sections 2 to 5: a pipeline with `class_weight`, a pipeline with SMOTE, and the cut from out-of-fold scores. It is in `fraud_tools.py` (function `ladder`): read it once.

```python
from fraud_tools import payments_split, ladder

ladder(payments_split, miss_cost=50, nobody_name="V0 always 'no fraud'")
```
```output
                              cut |  CV: F1 PR-AUC | validation: recall precision    F1 PR-AUC | cost 50:1
V0 always 'no fraud'         0.500 |  0.000  0.020 |             0.000     0.000 0.000  0.020 |      4600
V1 logistic regression       0.500 |  0.511  0.574 |             0.359     0.846 0.504  0.623 |      2956
V2 + class weights           0.500 |  0.227  0.544 |             0.891     0.146 0.251  0.605 |       979
V3 + SMOTE inside CV         0.500 |  0.231  0.551 |             0.891     0.152 0.260  0.604 |       957
V3b + SMOTE-Tomek inside CV  0.500 |  0.231  0.551 |             0.891     0.152 0.260  0.604 |       957
V4 V1 + tuned cut            0.249 |  0.564  0.574 |             0.511     0.635 0.566  0.623 |      2277
```

**Read it honestly.**
- **V0** has an accuracy of 98% and a cost of 4,600 (92 missed fraud rows × 50). It is the baseline to beat.
- **V2 and V3** give recall **0.891** (82 of 92 fraud rows found), but precision falls to about 0.15: about 5 of 6 alarms are false. Their **F1 is much lower** (0.25 and 0.26 against 0.50) and their **PR-AUC is not better** (0.605 and 0.604 against 0.623). They did not learn more. They only moved the point. SMOTE did **not** beat plain weights here, and **V3b** (SMOTE-Tomek, also inside the folds) is the same as V3 in every column: the Tomek step removed only 56 rows of 41,156 on the whole training table (section 3).
- **V4** has the best F1 (0.566 on validation, 0.564 in CV). It is the best choice if a miss and a false alarm cost about the same.
- **The cost changes the winner.** At 50 to 1, V3 (957) and V2 (979) cost the least, and V1 is worst of the models (2,956). So "which version is best" depends on the **cost**, and not on one score. Day 22 turns costs into a cut.
- The validation set has only 92 fraud rows: one row is 1.1 points of recall. Differences of 2 or 3 points (V2 against V3) are **ties**.

**Does it carry over to real data?** The payments are made up. Here is the same function on the real churn table (positive = the customer left). The cost is 5 to 1 (a lost customer costs 5, a useless offer costs 1: also made up).

```python
from fraud_tools import churn_split, ladder

ladder(churn_split, miss_cost=5, nobody_name="V0 nobody leaves", max_iter=5000)
```
```output
                              cut |  CV: F1 PR-AUC | validation: recall precision    F1 PR-AUC | cost 5:1
V0 nobody leaves             0.500 |  0.000  0.158 |             0.000     0.000 0.000  0.163 |       385
V1 logistic regression       0.500 |  0.609  0.774 |             0.338     0.743 0.464  0.699 |       264
V2 + class weights           0.500 |  0.650  0.770 |             0.831     0.508 0.631  0.693 |       127
V3 + SMOTE inside CV         0.500 |  0.654  0.767 |             0.805     0.496 0.614  0.695 |       138
V3b + SMOTE-Tomek inside CV  0.500 |  0.654  0.767 |             0.805     0.496 0.614  0.696 |       138
V4 V1 + tuned cut            0.284 |  0.679  0.774 |             0.740     0.570 0.644  0.699 |       143
```

The **same story** holds on the real table. PR-AUC stays at 0.77 in CV and 0.69 to 0.70 on validation for V1 to V4. The F1 rises from 0.464 (V1) to 0.631 (V2), 0.614 (V3, and the same for V3b) and 0.644 (V4). Here the 0.5 cut was too high for the plain model, so every fix helps, and a tuned cut is as good as weights or SMOTE. (Day 20 reported 0.699 for this model, and 0.338 recall: the same V1.) The ladder is not "SMOTE is best". It is "**choose the point on the curve from the cost**".

**Quick check:** model A has recall 0.9 and precision 0.2. Model B has recall 0.5 and precision 0.7. A miss costs 100 and a false alarm costs 1. Can you say which is better without more numbers?

**Interview answer:**
> "I start with the majority baseline, then try class weights, re-sampling inside the folds, and a tuned threshold. I judge them with PR-AUC and with the cost of each mistake, not with accuracy. Often the three fixes move along the same curve, and a tuned threshold is the cheapest."

---

## 7. Error analysis: who is missed?

We take V4 (the plain model with the cut 0.249) and split the validation rows into four groups.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fraud_tools import payments_split

X, y, X_val, y_val, names = payments_split()
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)
score = model.predict_proba(X_val)[:, 1]
pred = score >= 0.249
group = np.select([(y_val == 1) & pred, (y_val == 1) & ~pred, (y_val == 0) & pred], ["fraud caught", "fraud missed", "false alarm"], "normal, left alone")
table = pd.DataFrame(X_val, columns=names).groupby(group).agg({"amount": "median", "hour": "mean", "distance_km": "median", "payments_last_hour": "mean", "foreign": "mean", "online": "mean", "card_age_days": "median"})
table.insert(0, "rows", pd.Series(group).value_counts())
print(table.round(2).to_string())
```
```output
                    rows  amount   hour  distance_km  payments_last_hour  foreign  online  card_age_days
false alarm           27   56.30   9.59         23.5                2.59     0.30    0.74          271.0
fraud caught          47  147.18   6.64         42.5                2.89     0.30    0.83          288.0
fraud missed          45  117.73  10.40         17.0                1.49     0.07    0.64          502.0
normal, left alone  4381   49.64  13.53          8.4                0.97     0.05    0.40          959.0
```

- The **missed** fraud rows look **more like normal** payments than the caught ones do: a median distance of 17 km (caught: 42 km, normal: 8 km), fewer payments in the last hour, and only 7% foreign (caught: 30%). In the simulation the two groups overlap, so some missed rows are **very hard** to find.
- The **false alarms** (27 rows) look like fraud: young cards (median 271 days), 74% online, 23.5 km from home. A person may need to look at these.
- Re-sampling does not add information. It cannot find fraud that **looks normal** in the columns we have. A new column (for example, "is this a new shop for this card?") could help more than any fix of this day.

**Quick check:** the missed fraud rows have a small distance from home. Name one new column that might help.

**Interview answer:**
> "I split the validation rows into caught, missed, false alarms and correct negatives and compare the columns. The missed frauds look more like normal payments, and re-sampling adds no information. I need a new feature, not a new sampler."

---

## 8. Data leakage

**A story.** A student gets the exam questions the day before. He scores 100%. The score is true, but it does **not** tell how well he knows the subject.

**Definition:** **data leakage** is when **information from outside the training rows** (from the validation rows, from the test rows, or from the future) helps to build the model. The score then looks better than the real performance.

| Kind | Example | Why it is wrong |
|---|---|---|
| **fitting a step on all rows** | scaling, filling missing values, PCA, **feature selection**, SMOTE, target encoding, done before the split | the step "saw" the rows we later score |
| **target leakage** | a column that is only known **after** the outcome (a "chargeback filed" column in a fraud table) | at prediction time the column does not exist |
| **twins on both sides** | the same row (or the same customer, or the same patient) in train and test | the model scores by memory (Day 26) |
| **the future** | a random split of data in time order, or a "last 30 days" column that includes days after the prediction date | the model sees what it cannot know |
| **choosing with the test rows** | trying 40 settings and keeping the one with the best test score | the test rows became training rows |

**The rule from your class notes:** split the data first, **fit every preprocessing step on the training rows only**, and never use future or target-related information. A `Pipeline` does this for you: inside CV, every step is fitted on the fitting folds only.

### 8.1 Scaling before the split
```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fraud_tools import churn_split

X, y, X_val, y_val, names = churn_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
X_scaled = StandardScaler().fit_transform(X)                 # LEAK: the mean and std come from all training rows, also the scored fold
print("PR-AUC (average precision), 5-fold CV  scaled first   scaled inside the folds")
for name, model in [("logistic regression", LogisticRegression(max_iter=5000)), ("5 nearest neighbours", KNeighborsClassifier(5))]:
    first = cross_val_score(model, X_scaled, y, cv=cv, scoring="average_precision").mean()
    inside = cross_val_score(make_pipeline(StandardScaler(), model), X, y, cv=cv, scoring="average_precision").mean()
    print(f"{name:21s} {first:20.4f} {inside:25.4f}")
```
```output
PR-AUC (average precision), 5-fold CV  scaled first   scaled inside the folds
logistic regression                 0.7748                    0.7748
5 nearest neighbours                0.8854                    0.8913
```

**No inflation here.** The two numbers are equal for the logistic regression, and the leaky number is even a little **lower** for KNN. The reason: scaling uses **no labels**, and the mean and standard deviation of 1,764 rows barely change when 441 rows are added. So the leak is real, but **small**. It is a bad habit, not a disaster. (You may read that scaling before the split inflates the score. On this table it does not, and we report what we measured.) A step that uses the **labels** leaks much more.

### 8.2 Feature selection before the split
We make **pure noise**: 100 rows, 1,000 random columns and **coin-flip labels**. Nothing can be learned, so the true accuracy is 0.5. We keep the 10 columns that fit the labels best, then cross-validate.

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

cv = StratifiedKFold(5, shuffle=True, random_state=0)
first, inside = [], []
for seed in range(20):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(100, 1000))             # 100 rows, 1,000 columns of pure noise (made up)
    y = rng.integers(0, 2, 100)                  # labels are coin flips: nothing can be learned
    X_best = SelectKBest(f_classif, k=10).fit_transform(X, y)            # LEAK: the labels of ALL rows pick the 10 columns
    first.append(cross_val_score(LogisticRegression(), X_best, y, cv=cv).mean())
    inside.append(cross_val_score(make_pipeline(SelectKBest(f_classif, k=10), LogisticRegression()), X, y, cv=cv).mean())
print(f"accuracy, average of 20 repeats: select first {np.mean(first):.3f} | select inside the folds {np.mean(inside):.3f}")
print("the true accuracy is 0.5: the labels are random")
```
```output
accuracy, average of 20 repeats: select first 0.783 | select inside the folds 0.488
the true accuracy is 0.5: the labels are random
```

Selecting **before** CV gives about **0.78** on pure noise. This is a model that knows nothing. With 1,000 columns, some columns match the labels by luck, and the labels of the scored rows helped us find them. Selecting **inside** the folds gives **0.49**: the truth. The more columns you have and the fewer rows, the bigger the lie.

### 8.3 A target-leak column
In the payments table we add a made-up column `chargeback_filed`: 1 when the customer reports the fraud. It is filled in **after** the bank finds the fraud.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fraud_tools import payments_split

X, y, X_val, y_val, names = payments_split()
rng = np.random.default_rng(1)


def add_chargeback(labels):         # made up: a column that is filled in AFTER the bank finds the fraud
    return np.where(labels == 1, rng.random(len(labels)) < 0.9, rng.random(len(labels)) < 0.002).astype(float)[:, None]


X_leak, X_val_leak = np.hstack([X, add_chargeback(y)]), np.hstack([X_val, add_chargeback(y_val)])
columns = names + ["chargeback_filed"]
print("single-column ROC-AUC on the training rows (0.5 = useless, 1.0 = perfect)")
for j, name in enumerate(columns):
    auc = roc_auc_score(y, X_leak[:, j])
    print(f"  {name:20s} {max(auc, 1 - auc):.3f}")
for label, A, B in [("without the column", X, X_val), ("with the column", X_leak, X_val_leak)]:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(A, y)
    print(f"{label:19s} validation PR-AUC {average_precision_score(y_val, model.predict_proba(B)[:, 1]):.3f}")
```
```output
single-column ROC-AUC on the training rows (0.5 = useless, 1.0 = perfect)
  amount               0.713
  hour                 0.692
  distance_km          0.753
  payments_last_hour   0.729
  foreign              0.598
  online               0.627
  card_age_days        0.851
  chargeback_filed     0.954
without the column  validation PR-AUC 0.623
with the column     validation PR-AUC 0.962
```

The column has a single-column AUC of 0.954, far above every other column (the best of them is 0.851). The PR-AUC on the validation rows jumps from 0.623 to 0.962. This is **too good to be true**, and it is. The model could not use the column on a new payment: the bank does not know yet if it is fraud. **A quick scan** for the single-column AUC finds such a column. The **real cure** is a question for every column: **"will I know this value at the moment I must predict?"**

### 8.4 Catch leakage in someone else's notebook
Read this notebook (made up, nothing to run). Find the problems before you read the table.

```text
 1  df = pd.read_csv("payments.csv")
 2  df = df.fillna(df.mean())                                   # fill the empty cells
 3  X, y = df.drop(columns="fraud"), df["fraud"]
 4  X = StandardScaler().fit_transform(X)                       # scale
 5  X = SelectKBest(f_classif, k=10).fit_transform(X, y)        # keep the 10 best columns
 6  X, y = SMOTE().fit_resample(X, y)                           # balance the classes
 7  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
 8  model = RandomForestClassifier().fit(X_train, y_train)
 9  print(model.score(X_test, y_test))                          # 0.99
10  # I tried 40 settings and kept the best test score.
```

| Line | Problem | Size of the lie |
|---|---|---|
| 2, 4 | fitted on all rows (the mean, the scale) | small (section 8.1) |
| 5 | the **labels** of all rows pick the columns | **large** (section 8.2) |
| 6 | new rows made before the split: twins on both sides, and a balanced test set | **large** (section 4) |
| 7 | no stratified split, and no check for time order or twins | medium |
| 9 | accuracy on a balanced test set, no baseline | the number means nothing (section 1) |
| 10 | the test rows chose the settings | medium (Day 26) |

**Fix:** split first (with the Day 1 rule); put steps 2, 4, 5 and 6 in a **pipeline**; choose with CV; use PR-AUC and recall; look at the test rows once.

**Quick check:** a hospital model uses the column "days in hospital" to predict who will be sent home early. What is the problem?

**Interview answer:**
> "Leakage means the model used information it will not have in real use. Three examples are preprocessing fitted on all rows, a column that is known only after the outcome, and twins or the future on both sides of the split. I prevent the first with a pipeline, and I ask for every column when it is known."

---

## 9. Libraries, workflow and summary

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `class_weight="balanced"`, `compute_class_weight` | weights the loss by class | the model accepts weights | probabilities are no longer calibrated |
| `imblearn` samplers: `RandomOverSampler`, `RandomUnderSampler`, `SMOTE`, `SMOTENC`, `SMOTETomek` | change the training table | after weights or the cut did not help | only on the fitting rows; scale first |
| `imblearn.pipeline.make_pipeline` | a pipeline that holds a sampler | always, with CV | the sampler works in `fit` only; scikit-learn's own pipeline refuses a sampler |
| `cross_val_predict(method="predict_proba")` | out-of-fold scores | to choose a cut or to plot a curve | the rows come from different models: do not use them for the final score of one model |
| `precision_recall_curve`, `average_precision_score` | PR curve and PR-AUC | rare positives | the baseline is the positive share |
| `SelectKBest`, `StandardScaler` inside a `Pipeline` | steps fitted on the fitting rows | always | a step outside the pipeline can leak |
| `StratifiedKFold` | folds with the same class share | imbalanced data | for time or groups use `TimeSeriesSplit` or `GroupKFold` |

```text
split first (Day 1 rule) → baseline → metric and cost chosen BEFORE → pipeline with all steps
→ weights or sampler INSIDE the folds → PR-AUC and recall → cut from out-of-fold scores
→ look at missed rows → ask of every column: known at prediction time?
```

| Idea | One line |
|---|---|
| Accuracy | dominated by the big class; compare with the baseline |
| Class weight | `n ÷ (k × n_c)`; same as copying rows; moves the point |
| SMOTE | `x_new = xᵢ + λ(x_nn − xᵢ)`; scale first; inside the folds only |
| The ladder | weights, SMOTE and a tuned cut move along one curve; choose the cut on out-of-fold scores, from the cost |
| Leakage | information from outside the training rows; a step that uses labels leaks the most |

**Done when:** you can explain, in two minutes, why re-sampling before the split inflates a score, and you can find at least four problems in the notebook of section 8.4.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
