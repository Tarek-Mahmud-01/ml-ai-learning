# Day 26 — Model shoot-out: how do you choose a classifier?

[← Day page](README.md)

You know four classifiers: logistic regression (Days 17–19), KNN (Day 23), Naive Bayes (Day 24) and SVM (Day 25). Today they compete **under the same rules**. This is also **Checkpoint B2**: you serve the chosen model with an API.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Sections 5 to 7 take about a minute. The shared code is in [shootout_tools.py](shootout_tools.py): read it once.

---

## 1. The idea: no free lunch

**A story.** Which is best: a bicycle, a truck or a boat? It depends on the road and the load.

**Definition:** the **"no free lunch"** idea says that **no learning method is best for every problem**. The exact theorem is about an average over **all possible** problems. For daily work it means: **test the models on your data**. A ranking from another dataset is only a hint.

A competition is fair only if everyone gets the same conditions.

| Rule | Why |
|---|---|
| same **rows** and same **folds** (parts of the data, section 3) | some rows are easier than others: same practice and same exam for every model |
| same **metric**, decided before | otherwise you can pick the score that flatters your favourite |
| preparation **inside** each fold | otherwise information leaks from the scored rows |
| a similar **effort**: preparation and tuning | a tuned model against an untuned one is not fair |
| **test rows locked** | they must not help to choose |

**Quick check:** You tune SVM for two days and use KNN with default settings. SVM wins. What can you conclude?

**Interview answer:**
> "No model is best on every problem. I compare candidates on my own data, with the same folds, the same metric, preparation inside the folds and a similar tuning effort."

---

## 2. Three datasets, one split

| Dataset | One row is | Features | Classes | Positive class |
|---|---|---|---|---|
| `breast_cancer` | one tumour sample | 30 measurements of cell nuclei | 2 | **malignant** (cancer) |
| `spambase` | one e-mail | 57 numbers: word and character percentages, runs of capital letters | 2 | **spam** |
| `digits` | one small image of a handwritten digit | 64 pixels (8 × 8), ink from 0 to 16 | 10 | none: all 10 count |

The **positive class** is the class you look for. In scikit-learn's `breast_cancer`, the number **0 means malignant**, so we turn the labels around. Check it, do not trust memory.

We use the Day 1 split (seed 42): 70% training, 15% validation, 15% test. All choices use the **training** rows with cross-validation. The **validation** rows give a second look. The **test** rows stay **locked**: the course map asks for no final test today.

```python
from sklearn.datasets import load_breast_cancer
from shootout_tools import DATASETS, load_dataset, split_rows

data = load_breast_cancer()
print("scikit-learn labels: 0 =", data.target_names[0], "| 1 =", data.target_names[1])
for name in DATASETS:
    X, y = load_dataset(name)                         # here 1 = malignant, 1 = spam
    train, val, test = split_rows(len(y))
    kind = f"{y[train].mean():.1%} positive" if len(set(y)) == 2 else f"{len(set(y))} classes"
    print(f"{name:14s}{X.shape[1]:3d} features | train {len(train):4d}, val {len(val):3d}, test {len(test):3d} | train: {kind}")
```
```output
scikit-learn labels: 0 = malignant | 1 = benign
breast_cancer  30 features | train  398, val  85, test  86 | train: 38.2% positive
spambase       57 features | train 2947, val 631, test 632 | train: 40.0% positive
digits         64 features | train 1257, val 269, test 271 | train: 10 classes
```

### Remove exact copies before the split
The `spambase` file has many **exact duplicate rows**. If one copy is in the training folds and its twin is in the scored fold, a model can score by **remembering**. This is a form of **leakage**. `load_dataset` removes the extra copies **before** the split. How much do copies matter? We add them back to the training rows only.

```python
import pandas as pd
from sklearn.model_selection import cross_val_score
from shootout_tools import folds, new_model, split_rows, with_prep

raw = pd.read_csv("datasets/spambase.csv")
clean = raw.drop_duplicates().reset_index(drop=True)
train = clean.iloc[split_rows(len(clean))[0]]
with_copies = raw.merge(train, how="inner")          # the training rows, with every copy
print("rows in the file:", len(raw), "| extra copies:", int(raw.duplicated().sum()))
print("training rows:", len(train), "| with their copies:", len(with_copies))
one_neighbour = new_model("knn").set_params(n_neighbors=1)      # pure memory
for name, model in [("1-NN", one_neighbour), ("logistic", new_model("logistic"))]:
    for label, table in [("copies removed", train), ("copies kept", with_copies)]:
        X, y = table.drop(columns="spam").to_numpy(float), table["spam"].to_numpy()
        score = cross_val_score(with_prep("log+scaled", model), X, y, cv=folds()).mean()
        print(f"{name:9s}{label:15s} CV accuracy {score:.4f}")
```
```output
rows in the file: 4601 | extra copies: 391
training rows: 2947 | with their copies: 3229
1-NN     copies removed  CV accuracy 0.9124
1-NN     copies kept     CV accuracy 0.9213
logistic copies removed  CV accuracy 0.9359
logistic copies kept     CV accuracy 0.9390
```

Both scores look better with copies, and 1-nearest-neighbour, which works only by memory, gains the most. The gain is not skill. (Some real e-mails may truly arrive twice, but a score should tell how the model does on e-mails it has **not** seen.)

**Quick check:** Why must we remove the copies **before** the split, and not after it?

**Interview answer:**
> "I check what the labels mean in code and say which class is positive. I remove exact duplicates before splitting, because twins on both sides reward memorising."

---

## 3. Stratified 5-fold cross-validation

One validation set gives **one** score, and it depends on luck. **Cross-validation (CV)** gives several scores from the training rows.

**Definition:** in **K-fold CV** you cut the training rows into K parts (**folds**). K times, you fit on K − 1 folds and score the fold that was left out. A **stratified** split keeps **the same class shares in every fold**.

### Steps
| Step | What | How |
|---|---|---|
| 1 | make the folds **once** | for each class: shuffle its rows, then deal them like cards to fold 1, 2, ..., K |
| 2 | for each fold k | fit the **whole pipeline** (preparation and model) on the other folds |
| 3 | score | measure on fold k, which the pipeline has not seen |
| 4 | summarise | mean of the K scores, and their standard deviation |

### By hand
**Tiny practice numbers:** rows 0–3 are positive (4 rows), rows 4–9 are negative (6 rows), K = 2. Without shuffling, to keep it easy:

| Deal | Fold 1 | Fold 2 |
|---|---|---|
| positives 0, 1, 2, 3 | 0, 2 | 1, 3 |
| negatives 4 to 9 | 4, 6, 8 | 5, 7, 9 |
| result | 2 positive of 5 = **40%** | 2 positive of 5 = **40%** (as in all 10 rows) |

Now the CV score. `Σ` means "add them all", `K` is the number of folds and `scoreₖ` is the score on fold k.

```text
CV score = (1/K) × Σ scoreₖ          std = √[ (1/K) × Σ (scoreₖ − CV score)² ]
```

Five made-up fold scores: 0.90, 0.92, 0.94, 0.88, 0.96.

```text
mean        = (0.90 + 0.92 + 0.94 + 0.88 + 0.96) ÷ 5 = 4.60 ÷ 5 = 0.92
differences = −0.02, 0.00, +0.02, −0.04, +0.04
squares     = 0.0004, 0.0000, 0.0004, 0.0016, 0.0016        sum = 0.0040
std         = √(0.0040 ÷ 5) = √0.0008 = 0.0283
report      = 0.920 ± 0.028
```

The **std** shows how much the folds differ. It is **not** a guarantee that the real score is inside this range.

### From scratch, then check with the library
```python
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import PredefinedSplit, cross_val_score
from shootout_tools import new_model, train_and_validation, with_prep

X, y, _, _ = train_and_validation("breast_cancer")
rng = np.random.default_rng(42)
fold = np.empty(len(y), dtype=int)
for label in np.unique(y):                       # one class at a time
    rows = rng.permutation(np.flatnonzero(y == label))
    fold[rows] = np.arange(len(rows)) % 5        # deal: 0,1,2,3,4,0,1,...

model = with_prep("scaled", new_model("logistic"))
mine = []
for k in range(5):
    fitted = clone(model).fit(X[fold != k], y[fold != k])     # a fresh copy each time
    mine.append((fitted.predict(X[fold == k]) == y[fold == k]).mean())
    print(f"fold {k}: {(fold == k).sum()} rows, {y[fold == k].mean():.1%} malignant, accuracy {mine[-1]:.4f}")
print(f"CV score {np.mean(mine):.4f} +- {np.std(mine):.4f}")
library = cross_val_score(model, X, y, cv=PredefinedSplit(fold))   # use MY folds
print("same as cross_val_score on the same folds:", np.allclose(mine, library))
```
```output
fold 0: 81 rows, 38.3% malignant, accuracy 0.9136
fold 1: 80 rows, 38.8% malignant, accuracy 0.9625
fold 2: 79 rows, 38.0% malignant, accuracy 0.9873
fold 3: 79 rows, 38.0% malignant, accuracy 0.9747
fold 4: 79 rows, 38.0% malignant, accuracy 0.9747
CV score 0.9626 +- 0.0257
same as cross_val_score on the same folds: True
```

`clone` makes an unfitted copy, so no fold remembers another. From now on we use scikit-learn's `StratifiedKFold(5, shuffle=True, random_state=42)`. With the same data and library version, it gives **every model the same folds**. Its folds differ from mine, so its scores differ a little.

**When it is a bad choice:** for **time-ordered** data, random folds let the model learn from the future. For rows that belong **together** (several rows from one patient), keep each group in one fold.

**Quick check:** The three fold scores are 0.80, 0.90 and 1.00. What is the CV score?

**Interview answer:**
> "In stratified K-fold CV, each fold keeps the class shares. I fit the whole pipeline on K−1 folds, score the remaining one, and report the mean and spread. All models get the same folds."

---

## 4. What to measure: accuracy, F1 and time

Day 20 teaches the metrics. Here is what you need today.

| Metric | Plain meaning |
|---|---|
| **accuracy** | share of all predictions that are right |
| **precision** / **recall** | of the predicted positives, how many are right / of the real positives, how many were found |
| **F1** | one number from precision P and recall R: `2PR ÷ (P + R)`. It is low if either is low |
| **macro-F1** | F1 for each class in turn, then the plain average. Each class counts the same |
| **train time** / **predict time** | how long `fit` / `predict` takes. A user waits for `predict` |

**By hand (made-up):** 20 e-mails, 8 are spam. A model finds 6 spam, misses 2, and marks 1 real e-mail as spam. So TP = 6, FN = 2, FP = 1, TN = 11.

```text
accuracy = (6 + 11) ÷ 20 = 0.85
F1 (spam)     = 2·TP ÷ (2·TP + FP + FN) = 12 ÷ (12 + 1 + 2) = 0.80
F1 (not spam) = swap the roles:           22 ÷ (22 + 2 + 1) = 0.88
macro-F1 = (0.80 + 0.88) ÷ 2 = 0.84
```

(`2·TP ÷ (2·TP + FP + FN)` is the same as `2PR ÷ (P + R)`.) For the two-class sets we report **F1 of the positive class**, for `digits` **macro-F1**. Our **main** metric for choosing is **accuracy**. In real work, choose the metric from the **cost of each mistake** (Days 20 and 22).

Measure time with `time.perf_counter()`, **repeat** it, and take the median: one measurement can be disturbed by other programs.

**Quick check:** TP = 3, FP = 1, FN = 1. What is F1?

**Interview answer:**
> "I decide the main metric before comparing. I also report F1 for the class I care about, or macro-F1 for many classes, plus training and prediction time."

---

## 5. The shoot-out: V1 to V3

- **V1:** the **baseline**: always answer the biggest class.
- **V2:** four models with default settings on the **raw** numbers. (Only logistic regression gets `max_iter=5000`, so that it can finish.)
- **V3:** the same models with **standard scaling** (Day 11) inside the pipeline.

```python
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate
from shootout_tools import DATASETS, MODELS, f1_name, folds, new_model, train_and_validation, with_prep

print("           V2 raw: accuracy    F1    | V3 scaled: accuracy   F1")
for data in DATASETS:
    X, y, _, _ = train_and_validation(data)
    f1 = f1_name(y)
    scoring = ["accuracy", f1]
    base = cross_validate(DummyClassifier(strategy="most_frequent"), X, y, cv=folds(), scoring=scoring)
    print(f"{data} ({len(y)} rows) baseline: accuracy {base['test_accuracy'].mean():.3f}, {f1} {base['test_' + f1].mean():.3f}")
    for model in MODELS:
        cells = []
        for prep in ["raw", "scaled"]:
            r = cross_validate(with_prep(prep, new_model(model)), X, y, cv=folds(), scoring=scoring)
            acc = r["test_accuracy"]
            cells.append(f"{acc.mean():.3f} ± {acc.std():.3f}  {r['test_' + f1].mean():.3f}")
        print(f"  {model:9s}{cells[0]} |   {cells[1]}")
```
```output
           V2 raw: accuracy    F1    | V3 scaled: accuracy   F1
breast_cancer (398 rows) baseline: accuracy 0.618, f1 0.000
  logistic 0.955 ± 0.006  0.941 |   0.972 ± 0.020  0.963
  knn      0.940 ± 0.028  0.918 |   0.960 ± 0.015  0.945
  nb       0.930 ± 0.023  0.905 |   0.935 ± 0.021  0.913
  svm      0.917 ± 0.019  0.882 |   0.965 ± 0.019  0.953
spambase (2947 rows) baseline: accuracy 0.600, f1 0.000
  logistic 0.921 ± 0.009  0.899 |   0.920 ± 0.011  0.899
  knn      0.776 ± 0.010  0.714 |   0.891 ± 0.011  0.860
  nb       0.825 ± 0.018  0.814 |   0.817 ± 0.018  0.806
  svm      0.702 ± 0.019  0.526 |   0.922 ± 0.012  0.900
digits (1257 rows) baseline: accuracy 0.107, f1_macro 0.019
  logistic 0.974 ± 0.006  0.974 |   0.975 ± 0.006  0.975
  knn      0.985 ± 0.009  0.985 |   0.972 ± 0.012  0.972
  nb       0.831 ± 0.012  0.831 |   0.774 ± 0.015  0.768
  svm      0.988 ± 0.012  0.988 |   0.979 ± 0.012  0.979
```

![CV accuracy of the four models on three datasets](plots/cv_scores.png)

(The black triangles, "log, then scaled", are the extra choice of section 6.)

| What the table shows | |
|---|---|
| all four models beat the baseline | but raw SVM on `spambase` (0.702) is not far above 0.600, and its F1 is only 0.526 |
| **the winner changes** | with scaling: logistic on `breast_cancer`, SVM on `spambase` (by 0.002) and on `digits` |
| scaling is a big help on `spambase` | SVM rises from 0.702 to 0.922, KNN from 0.776 to 0.891 |
| **scaling can hurt** | on `digits`, KNN, SVM and Naive Bayes are **better raw** |

The last row is important. "Always scale for KNN and SVM" is a good **habit to test**, not a law.

**Quick check:** On `spambase`, which model changes the least between raw and scaled?

**Interview answer:**
> "I start with a baseline, then run all candidates with the same folds. In my test the winner depended on the dataset, and scaling helped a lot on one dataset but hurt on another."

---

## 6. Preparation is part of the model (V4)

Why did scaling help in one place and hurt in another? KNN and RBF-SVM work with **distances**, and the scale of a column decides its **weight** in a distance. `spambase` has very skewed columns, so there we add a third choice: **log, then scale** (`log(1 + value)`, Day 11).

```python
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from shootout_tools import MODELS, folds, load_dataset, new_model, train_and_validation, with_prep

X, y, _, _ = train_and_validation("spambase")
print("spambase CV accuracy:    raw  scaled  log+scaled")
for model in MODELS:
    s = [cross_val_score(with_prep(p, new_model(model)), X, y, cv=folds()).mean()
         for p in ["raw", "scaled", "log+scaled"]]
    print(f"  {model:18s}" + "".join(f"{v:8.3f}" for v in s))
names, spread = load_dataset("spambase")[0].columns, X.std(axis=0)
widest = np.argmax(spread)
print(f"widest raw column: {names[widest]}, std {spread[widest]:.1f} | middle column std {np.median(spread):.1f}")

D = train_and_validation("digits")[0]
Z = StandardScaler().fit_transform(D)
row, pixel = np.unravel_index(np.argmax(np.abs(Z)), Z.shape)
print(f"digits: largest raw value {D.max():.0f} | largest after scaling {np.abs(Z).max():.1f}")
print(f"  it is pixel {pixel}: raw value {D[row, pixel]:.0f}, with ink in only {(D[:, pixel] > 0).sum()} of {len(D)} rows")

X, y, _, _ = train_and_validation("breast_cancer")
for smooth in [1e-9, 0.0]:
    s = [cross_val_score(with_prep(p, GaussianNB(var_smoothing=smooth)), X, y, cv=folds()).mean()
         for p in ["raw", "scaled"]]
    print(f"Gaussian NB, var_smoothing={smooth:g}: raw {s[0]:.4f} | scaled {s[1]:.4f}")
```
```output
spambase CV accuracy:    raw  scaled  log+scaled
  logistic             0.921   0.920   0.936
  knn                  0.776   0.891   0.926
  nb                   0.825   0.817   0.829
  svm                  0.702   0.922   0.937
widest raw column: capital_run_length_total, std 592.8 | middle column std 0.4
digits: largest raw value 16 | largest after scaling 35.4
  it is pixel 56: raw value 1, with ink in only 1 of 1257 rows
Gaussian NB, var_smoothing=1e-09: raw 0.9297 | scaled 0.9347
Gaussian NB, var_smoothing=0: raw 0.9347 | scaled 0.9347
```

| Case | What happens |
|---|---|
| `spambase` raw | one column of capital letters spreads **far** more than the typical column. It almost decides every distance. Scaling fixes this, and the log also pulls in huge values |
| `digits` scaled | all pixels already share **one unit** (ink, 0 to 16). Scaling gives a nearly empty edge pixel as much weight as a central one. One rare dot of ink becomes a huge value |
| Naive Bayes | in theory, standard scaling does not change Gaussian NB. But scikit-learn adds `var_smoothing × the biggest variance` to **every** variance (Day 24 teaches Naive Bayes). This amount depends on the scale. With 0, raw and scaled agree here. (With 0, a column that is constant inside a class would break the model.) |

The rows about distances are the likely reason, which fits how the models work. The NB row is shown by the numbers.

**Decision for V4** (by CV on training rows): `breast_cancer` → **scaled**, `spambase` → **log + scaled** (best for all four models), `digits` → **raw** (best for KNN, SVM and NB; logistic is a tie).

**When it is a bad idea:** trying very many preparations and keeping the luckiest one. Try a few that have a **reason**.

**Quick check:** All your columns are pixel values from 0 to 255. Must you standard-scale them before KNN?

**Interview answer:**
> "I treat preparation as part of the model and compare a few reasonable options inside CV. Distance-based models depend strongly on feature scale, but standardising features that already share a unit can hurt."

---

## 7. A small search (V5)

**Definition:** a **grid search** tries every combination from a short list of settings with CV, and keeps the best. (A **setting** that you choose before training is a **hyperparameter**.)

We try (see `GRIDS`): logistic: `C` = 0.01, 0.1, 1, 10, 100. KNN: k = 1, 3, 5, 7, 9, 15, 25 with equal or distance-based votes (14 combinations). Gaussian NB: `var_smoothing` (6 values). RBF SVM: `C` and `gamma` (16 combinations).

```python
from sklearn.model_selection import GridSearchCV, cross_val_score
from shootout_tools import CHOSEN_PREP, GRIDS, MODELS, folds, new_model, train_and_validation, with_prep

print("V4 = default settings (CV) | V5 = best of the grid (CV, then validation)")
for data, prep in CHOSEN_PREP.items():
    X, y, X_val, y_val = train_and_validation(data)
    print(f"{data} ({prep})")
    for model in MODELS:
        pipe = with_prep(prep, new_model(model))
        v4 = cross_val_score(pipe, X, y, cv=folds()).mean()
        search = GridSearchCV(pipe, GRIDS[model], cv=folds()).fit(X, y)
        best = ", ".join(f"{k[7:]}={v}" for k, v in search.best_params_.items())
        print(f"  {model:9s}V4 {v4:.4f} | V5 {search.best_score_:.4f}, val {(search.predict(X_val) == y_val).mean():.4f} ({best})")
```
```output
V4 = default settings (CV) | V5 = best of the grid (CV, then validation)
breast_cancer (scaled)
  logistic V4 0.9723 | V5 0.9723, val 0.9882 (C=0.1)
  knn      V4 0.9598 | V5 0.9673, val 0.9529 (n_neighbors=7, weights=uniform)
  nb       V4 0.9347 | V5 0.9422, val 0.9412 (var_smoothing=0.1)
  svm      V4 0.9648 | V5 0.9648, val 0.9765 (C=1, gamma=scale)
spambase (log+scaled)
  logistic V4 0.9359 | V5 0.9359, val 0.9477 (C=1)
  knn      V4 0.9264 | V5 0.9311, val 0.9287 (n_neighbors=5, weights=distance)
  nb       V4 0.8293 | V5 0.8368, val 0.8494 (var_smoothing=0.01)
  svm      V4 0.9372 | V5 0.9393, val 0.9429 (C=10, gamma=0.01)
digits (raw)
  logistic V4 0.9737 | V5 0.9737, val 0.9703 (C=1)
  knn      V4 0.9849 | V5 0.9896, val 0.9963 (n_neighbors=1, weights=uniform)
  nb       V4 0.8306 | V5 0.9228, val 0.9145 (var_smoothing=0.1)
  svm      V4 0.9881 | V5 0.9912, val 0.9926 (C=10, gamma=0.001)
```

- On `breast_cancer`, the logistic and SVM scores do not move. Logistic with C = 0.1 only **ties** the default.
- Most gains are small. The big one is **Naive Bayes on `digits`** (0.8306 → 0.9228). A likely reason: many pixels barely vary, and more smoothing stops them from dominating.
- Even after tuning, Naive Bayes is **last** on all three datasets.

**Careful:** the V5 CV score is a little **too hopeful**. You picked the best of many tries **on the same folds**, so some of its lead can be luck. Two remedies: a **second look** on rows outside the search (our validation rows), or **nested CV**, where the whole search runs inside an outer CV. With 85 validation rows, one row is more than 1 point of accuracy, so this second look is rough.

**Quick check:** Why is the best CV score of a big grid usually too hopeful?

**Interview answer:**
> "I tune every candidate with a small grid on the same folds. The winning CV score is optimistic because I selected it, so I confirm it on separate data or use nested CV."

---

## 8. A real winner, or a tie?

On `spambase`, SVM has 0.9393 and logistic 0.9359. Because the folds are the same, we can compare **fold by fold**. This is a **paired** comparison.

The **standard error (SE)** says roughly how uncertain a **mean** is: `SE = s ÷ √K`. Here s is the standard deviation with **K − 1** under the line (Day 2).

**One-standard-error rule** (a rule of thumb): (1) find the best CV mean and **its** SE; (2) draw a line at best mean − SE; (3) among the models **above the line**, take the **simplest**. Decide the order of "simple" **before** you look. Our order for the two models below, written down now: **logistic first** (a linear boundary, few numbers, probabilities built in), then the RBF SVM.

**By hand**, with the five scores of section 3: s = √(0.0040 ÷ 4) = 0.0316, SE = 0.0316 ÷ √5 = 0.0141, line = 0.920 − 0.014 = **0.906**. A simpler model with 0.910 passes. One with 0.900 does not.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
from shootout_tools import folds, train_and_validation, with_prep

X, y, _, _ = train_and_validation("spambase")
svm = cross_val_score(with_prep("log+scaled", SVC(C=10, gamma=0.01)), X, y, cv=folds())
logistic = cross_val_score(with_prep("log+scaled", LogisticRegression(max_iter=5000)), X, y, cv=folds())
print("fold    SVM    logistic  SVM - logistic")
for k, (a, b) in enumerate(zip(svm, logistic), start=1):
    print(f"  {k}   {a:.4f}   {b:.4f}     {a - b:+.4f}")
print(f"mean  {svm.mean():.4f}   {logistic.mean():.4f}     {(svm - logistic).mean():+.4f}")
line = svm.mean() - svm.std(ddof=1) / np.sqrt(5)
print(f"one-standard-error line: {line:.4f} | logistic above it: {bool(logistic.mean() >= line)}")
```
```output
fold    SVM    logistic  SVM - logistic
  1   0.9441   0.9424     +0.0017
  2   0.9525   0.9458     +0.0068
  3   0.9338   0.9304     +0.0034
  4   0.9219   0.9168     +0.0051
  5   0.9440   0.9440     +0.0000
mean  0.9393   0.9359     +0.0034
one-standard-error line: 0.9340 | logistic above it: True
```

![SVM and logistic regression on each spambase fold](plots/spam_folds.png)

SVM is ahead in **4 folds** and **tied in 1**, so its small lead is rather consistent. But the lead is only about 0.3 points, while one model moves about 3 points from fold to fold.

**Our order of simple** (written down above): logistic comes before this SVM. Logistic is above the line, so we **choose logistic for `spambase`**. The validation rows agree that SVM is not clearly better: 0.9477 for logistic, 0.9429 for SVM.

**Careful:** folds share training rows, so the five scores are **not independent**. The SE and any test built on it are only rough guides. The rule does not say the two models are equal. It says this evidence is too weak to pay for the more complex one. If 0.3 points were worth a lot of money, you would collect more data.

**Quick check:** Best mean 0.900 with SE 0.010. A simpler model has 0.885. Does the rule pick it?

**Interview answer:**
> "I compare models fold by fold on the same folds. If a simpler model is within about one standard error of the best, I usually prefer it, knowing that CV folds give only a rough measure of uncertainty."

---

## 9. Time and size

A model that is 0.3 points better but 100 times slower may be the wrong choice. **Size** matters too: it is what the model must keep to make a prediction.

| Model | What it keeps after `fit` |
|---|---|
| logistic regression | one weight for each feature (for each class), and an intercept |
| Naive Bayes | a mean and a variance for each feature and class, and the class shares |
| KNN | the **whole training table** |
| RBF SVM | the **support vectors** (Day 25) and one weight for each |

KNN grows with **every** training row. SVM grows with the number of support vectors. Logistic regression and Naive Bayes grow only with the number of features and classes. You count these numbers in lesson 6 of [dataset_practice.md](dataset_practice.md).

**Times** change from run to run, so they are not checked. This is **one run on the author's computer** of [time_models.py](time_models.py). Each cell is `fit / predict 1000 rows`, in milliseconds:

```text
milliseconds, median of 7 runs: fit / predict 1000 rows (default settings)
dataset              logistic            knn             nb            svm
breast_cancer       3.4 / 0.2      0.7 / 3.2      1.5 / 0.6     3.3 / 11.1
spambase           13.0 / 0.5      3.4 / 6.9      5.6 / 1.0   129.5 / 90.4
digits             82.3 / 0.2     0.4 / 12.3      1.5 / 1.5    36.0 / 63.2
```

In this run, logistic regression predicted fastest on all three sets. KNN had the shortest `fit` (it mainly stores the data) but slower predictions. SVM had the slowest predictions every time. All four are fast at this size. The gaps matter with **many rows** or **many requests**.

**Quick check:** You double the training rows. Which model's stored size surely doubles?

**Interview answer:**
> "I measure fit and predict time several times and take the median. KNN is cheap to train but pays at prediction time. An RBF SVM's prediction cost grows with its support vectors."

---

## 10. Error analysis (validation rows)

```python
import numpy as np
from shootout_tools import CHOSEN_PREP, load_dataset, MODELS, new_model, train_and_validation, with_prep

print("validation rows wrong by exactly 0, 1, 2, 3 or 4 of the 4 models")
for data, prep in CHOSEN_PREP.items():
    X, y, X_val, y_val = train_and_validation(data)
    said = {m: with_prep(prep, new_model(m)).fit(X, y).predict(X_val) for m in MODELS}
    wrong = {m: s != y_val for m, s in said.items()}
    counts = np.bincount(np.sum(list(wrong.values()), axis=0), minlength=5)
    print(f"{data:14s}{counts.tolist()} | errors:", ", ".join(f"{m} {w.sum()}" for m, w in wrong.items()))
    if data == "digits":
        print("digits SVM mistakes (true -> read as):", [f"{a}->{b}" for a, b in zip(y_val[wrong["svm"]], said["svm"][wrong["svm"]])])

X, y, X_val, y_val = train_and_validation("spambase")
pred = with_prep("log+scaled", new_model("logistic")).fit(X, y).predict(X_val)
names = list(load_dataset("spambase")[0].columns)
columns = ["char_freq_exclamation", "char_freq_dollar", "word_freq_free", "word_freq_george", "word_freq_hp"]
print(f"\nspambase, logistic: accuracy {(pred == y_val).mean():.4f} | baseline {(y_val == 0).mean():.4f}")
print(f"{'mean value in the group':25s}rows" + "".join(f"{c.split('_freq_')[1]:>12s}" for c in columns))
for group, truth, said in [("spam caught", 1, 1), ("spam missed", 1, 0), ("real mail passed", 0, 0), ("false alarm", 0, 1)]:
    rows = (y_val == truth) & (pred == said)
    print(f"{group:25s}{rows.sum():>4d}" + "".join(f"{X_val[rows, names.index(c)].mean():>12.3f}" for c in columns))
```
```output
validation rows wrong by exactly 0, 1, 2, 3 or 4 of the 4 models
breast_cancer [78, 4, 1, 1, 1] | errors: logistic 2, knn 5, nb 4, svm 2
spambase      [493, 97, 16, 13, 12] | errors: logistic 33, knn 50, nb 96, svm 37
digits        [223, 39, 4, 3, 0] | errors: logistic 8, knn 4, nb 42, svm 2
digits SVM mistakes (true -> read as): ['3->8', '5->6']

spambase, logistic: accuracy 0.9477 | baseline 0.5943
mean value in the group  rows exclamation      dollar        free      george          hp
spam caught               235       0.545       0.184       0.639       0.000       0.010
spam missed                21       0.284       0.077       0.090       0.000       0.000
real mail passed          363       0.095       0.013       0.055       0.652       0.892
false alarm                12       0.191       0.040       0.309       0.013       0.000
```

**Shared errors.** Most rows are right for all four models. Some are wrong for **all four**: other models of this kind may struggle with them too. Look at such rows: unclear data, wrong labels, or missing information? (The SVM on `digits` has only 2 wrong validation rows: see the line that starts with `digits SVM`.)

**`spambase` mistakes.**
- **Missed spam** (21 rows) uses far fewer `!`, `$` and "free" than caught spam. It looks calmer, more like normal mail.
- **False alarms** (12 rows) say "free" more than other real mail, and almost never "george" or "hp".

**A warning about this data.** The real e-mails came from the work and personal mail of the people who built the set (at Hewlett-Packard, in 1999). The dataset's own notes say that "george" and the area code 650 point to real mail. So the model learned **whose** mail it is. This filter would probably work much worse for another person, or on today's spam. **A high score does not prove that a model will work elsewhere.**

In a real mail system, a false alarm (a lost real e-mail) usually costs more than a missed spam. Day 22 shows how to move the threshold for this.

**Quick check:** Why is "george" a dangerous feature for a spam filter that you sell to others?

**Interview answer:**
> "After scores, I read the errors: false positives and false negatives separately, and rows that every model misses. I also ask whether a strong feature will still mean the same thing in real use."

---

## 11. How to choose a model: one page

| Model | Think of it when... | In **our** table | Limit from how it works (not tested today) |
|---|---|---|---|
| **logistic** | you need probabilities, speed, a small model, readable weights | best on `breast_cancer`; very close to SVM on `spambase` | a straight boundary misses curves unless you add features |
| **RBF SVM** | the boundary is curved, the data is small or medium, you have time to tune | first on `spambase` and `digits` after the right preparation and search | training gets slow with very many rows |
| **KNN** | distance has a real meaning, you have enough rows, slow predictions are acceptable | excellent on raw `digits`; poor on raw `spambase` | suffers with many useless features (Day 23) |
| **Naive Bayes** | you have little data or word counts, or need a model in seconds | last on all three | its independence assumption is often wrong (Day 24); still a cheap start for text |

**The recipe**
```text
1. Write down: positive class, cost of each mistake, main metric, time and size limits
2. Remove copies, split, lock the test rows
3. Baseline
4. 3 or 4 different models, same stratified folds, preparation inside the pipeline
5. A few preparations with a reason, then a small grid for EVERY model
6. Fold-by-fold comparison; within about one SE, take the simpler or cheaper one
7. Read the errors on the validation rows; check time and size
8. Write the decision down. Only then, if the project needs it, test once
```

This is a guide from **three** datasets, not a law. In [results_log.md](results_log.md), write your own one-page version.

**Quick check:** You need an answer within one millisecond, you have a million training rows, and you must explain decisions. Which of the four do you try first?

**Interview answer:**
> "I pick candidates from the data size, the feature types and the product's limits, then let a fair CV comparison decide. I use KNN when distance is meaningful, an RBF SVM for curved boundaries on medium data, and Naive Bayes for a very cheap start, especially on text."

---

## 12. Checkpoint B2: serve the chosen model

We serve **one** model: the spam filter, with **logistic regression on log + scaled features** (the choice of section 8). [train_model.py](train_model.py) fits it on training + validation rows and saves it with `joblib` (Day 15). [app.py](app.py) is the **FastAPI** server with `POST /predict`. Try to write your own version in [practice.py](practice.py) first.

### Refuse bad input
A model gives a number for almost **any** input. So the API must check **every row** before the model sees it.

| Input | Why it is dangerous | Answer |
|---|---|---|
| a column is missing in one row | a table made from many rows would hide the gap | 422 |
| `null` or text | not a measurement | 422 |
| `true` / `false` | Python treats `True` as the number 1 | 422 |
| negative, or over 100 in a percent column | impossible; `log(1 + value)` even fails for values of −1 or lower | 422 |
| `NaN` | not legal JSON, but Python's reader accepts it. FastAPI's **default error message repeats the input** and can then crash (status 500) | 422, with our own message |

**422** means "I understood the request, but I cannot process this data".

```python
import numpy as np
from fastapi.testclient import TestClient

from app import build_app
from shootout_tools import load_dataset, new_model, split_rows, with_prep

X, y = load_dataset("spambase")
train, val, _ = split_rows(len(y))
A = X.to_numpy(float)
model = with_prep("log+scaled", new_model("logistic")).fit(A[train], y[train])
client = TestClient(build_app(model, list(X.columns)))
pick = [val[y[val] == 1][0], val[y[val] == 0][0]]       # one spam and one real e-mail
good = X.iloc[pick].to_dict(orient="records")

def test_predict():                                      # the one pytest
    answer = client.post("/predict", json={"rows": good})
    assert answer.status_code == 200
    assert np.allclose(answer.json()["spam_probability"], model.predict_proba(A[pick])[:, 1], atol=1e-4)
    short = {k: v for k, v in good[0].items() if k != "word_freq_free"}
    for rows in [[], [short], [good[0], short], [{**good[0], "word_freq_free": None}]]:
        assert client.post("/predict", json={"rows": rows}).status_code == 422

test_predict()
print("test passed")
print(client.post("/predict", json={"rows": good}).json(), "| truth:", y[pick].tolist())
for name, value in [("text", "0.5"), ("true/false", True), ("negative", -1), ("over 100", 250)]:
    answer = client.post("/predict", json={"rows": [{**good[0], "word_freq_free": value}]})
    print(f"{name:16s}{answer.status_code}  {answer.json()['detail']}")
answer = client.post("/predict", content='{"rows": [NaN]}', headers={"content-type": "application/json"})
print(f"{'NaN':16s}{answer.status_code}  {answer.json()['detail']}")
```
```output
test passed
{'spam_probability': [0.9959, 0.0183], 'label': ['spam', 'not spam']} | truth: [1, 0]
text            422  row 0: word_freq_free must be a number
true/false      422  row 0: word_freq_free must be a number
negative        422  row 0: word_freq_free must be from 0 to 100
over 100        422  row 0: word_freq_free must be from 0 to 100
NaN             422  send {"rows": [ {...}, ... ]}
```

`TestClient` calls the app inside Python, without a server. Importing it may print a deprecation warning about `httpx`; the test still works.

**Run it as a real server** (terminal commands, from the day folder; the checker does not run them):
```text
..\..\..\..\venv\Scripts\python.exe train_model.py
..\..\..\..\venv\Scripts\python.exe -m uvicorn app:server --factory     (then open http://127.0.0.1:8000/docs)
```

**Security:** loading a joblib file **can run code**: load only files you made. This is a **learning** server: a real one also needs login, request size limits, logging and monitoring.

**Quick check:** Why is checking only the column names of the whole table not enough?

**Interview answer:**
> "I serve the whole fitted pipeline, so preparation is identical in training and in use. The API validates every row and rejects missing, non-numeric or impossible values, and a test checks that the API gives the same probabilities as the model."

---

## 13. Libraries, ladder and day summary

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `DummyClassifier` | baseline | always, first | accuracy of "biggest class" can look high on rare events |
| `StratifiedKFold`, `cross_validate` | equal class shares; scores per fold | comparing classifiers | fixed seed; pass a **Pipeline**, not prepared data; not for time or grouped data |
| `GridSearchCV` | tries settings inside CV | small searches | its best score is optimistic; setting names look like `model__C` |
| `Pipeline`, `FunctionTransformer` | preparation + model in one object | CV and serving | a saved function must be importable |
| `FastAPI`, `TestClient` | web API and its tests | serving | validate input; add security |
| `joblib` | save and load a fitted pipeline | deployment | trusted files only; keep library versions |

### The improve ladder (CV accuracy on training rows, best model in each cell)

| Version | What changed | breast_cancer | spambase | digits |
|---|---|---|---|---|
| V1 | baseline | 0.618 | 0.600 | 0.107 |
| V2 | default models, raw | 0.955 (logistic) | 0.921 (logistic) | 0.988 (SVM) |
| V3 | standard scaling | 0.972 (logistic) | 0.922 (SVM) | **0.979** (SVM): worse |
| V4 | preparation chosen per dataset | 0.972 (logistic) | 0.937 (SVM) | 0.988 (SVM) |
| V5 | small grid search (a little optimistic) | 0.972 (logistic) | 0.939 (SVM) | 0.991 (SVM) |

The largest gain came from using **any** real model. After that, the **right preparation** often mattered more than the search, but not always: Naive Bayes on `digits` gained most from one setting.

**Remember:** test on your data · same rows, folds, metric and a similar effort · fit everything inside each fold · preparation is part of the model · for a near-tie take the simpler model · the API checks every row.

**Checkpoint tasks:** (1) your API passes your pytest; (2) answer the 20 questions in [interview notes](interview_notes.md) in your own words and save them in a new file, `plan120/interview_classification_16_26.md`; (3) write your one-page guide.

**Done when:** your `create_app` passes its test, and your [results log](results_log.md) has your summary table, your decision and your one-page guide.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
