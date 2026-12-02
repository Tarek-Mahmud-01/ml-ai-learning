# Day 26 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. Today we use a **new** dataset, so you see the same rules on data you did not read about.

| Dataset | One row is... | From |
|---|---|---|
| wine | one wine from Italy: 13 chemical measurements; 3 growers (classes 0, 1, 2) | built into scikit-learn (UCI Wine, CC BY 4.0) |
| `spambase.csv` | one e-mail | UCI Spambase, CC BY 4.0 (the file is in `datasets/`) |
| breast_cancer, digits | as in the lesson | built into scikit-learn (UCI, CC BY 4.0), used in lesson 6 |

We use the Day 1 split of wine (seed 42): 124 training rows, 26 validation rows, 28 test rows. **The test rows are not used today.**

---

## Lesson 1 — Stratified folds (wine)
**Predict:** a file is **sorted by class**. You cut it into 5 parts without shuffling. What do the folds look like, and does the CV score change?

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import KFold, cross_val_score
from shootout_tools import folds, new_model, split_rows, with_prep

X, y = load_wine(return_X_y=True)
train, _, _ = split_rows(len(y))                    # the test rows are not used
order = np.argsort(y[train], kind="stable")         # pretend the file is sorted by class
X, y = X[train][order], y[train][order]
model = with_prep("scaled", new_model("logistic"))
for name, cv in [("KFold(5), no shuffle", KFold(5)), ("StratifiedKFold(5)", folds())]:
    parts = [np.bincount(y[test], minlength=3).tolist() for _, test in cv.split(X, y)]
    scores = cross_val_score(model, X, y, cv=cv)
    print(name, "| rows of each class in each fold:", parts, "| CV accuracy", round(scores.mean(), 3))
```

<details><summary>Check after you try</summary>

Without shuffling, the folds hold **one or two classes each**, for example `[25, 0, 0]`: the whole fold is class 0. The CV accuracy is **0.928**. With stratified folds, every fold has 7 rows of class 0, 11 or 12 of class 1 and 6 or 7 of class 2, and the CV accuracy is **0.984**.

Be careful with the size of the gap: 124 rows is a small table, and one wrong row moves one fold by about 4 points. The folds with one class are still a bad design, because the model must predict classes it has hardly seen.
</details>

---

## Lesson 2 — Does scaling help? (wine)
**Predict:** which of the four models will suffer most from raw numbers? (Look at the wine columns: `proline` has values in the hundreds, `hue` is near 1.)

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from shootout_tools import MODELS, folds, new_model, split_rows, with_prep

X, y = load_wine(return_X_y=True)
train, _, _ = split_rows(len(y))
X, y = X[train], y[train]
for model in MODELS:
    raw = cross_val_score(with_prep("raw", new_model(model)), X, y, cv=folds()).mean()
    scaled = cross_val_score(with_prep("scaled", new_model(model)), X, y, cv=folds()).mean()
    print(f"{model:9s}raw {raw:.3f} | scaled {scaled:.3f}")
```

<details><summary>Check after you try</summary>

**KNN** (0.662 → 0.951) and **SVM** (0.677 → 0.976) gain about 30 points: both work with distances, and `proline` swamps the other columns. Logistic regression gains 2.4 points (0.952 → 0.976). Naive Bayes does not change (0.968). Compare with `digits` in the lesson, where scaling **hurt**: the answer depends on the data.

You may see a `ConvergenceWarning` for raw logistic regression: even 5000 steps are not enough on unscaled numbers.
</details>

---

## Lesson 3 — Baseline and macro-F1 (wine)
**Predict:** what accuracy does "always answer the biggest class" get on three classes? And its macro-F1?

```python
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate
from shootout_tools import folds, new_model, split_rows, with_prep

X, y = load_wine(return_X_y=True)
train, _, _ = split_rows(len(y))
X, y = X[train], y[train]
scoring = ["accuracy", "f1_macro"]
for name, model in [("baseline", DummyClassifier(strategy="most_frequent")),
                    ("logistic", with_prep("scaled", new_model("logistic")))]:
    r = cross_validate(model, X, y, cv=folds(), scoring=scoring)
    print(f"{name:9s}accuracy {r['test_accuracy'].mean():.3f} | macro-F1 {r['test_f1_macro'].mean():.3f}")
```

<details><summary>Check after you try</summary>

The baseline gets **0.460** accuracy (the biggest class has 57 of 124 training rows) and a macro-F1 of only **0.210**: it never finds two of the three classes, so their F1 is 0. Logistic regression reaches **0.976** accuracy and **0.977** macro-F1. Macro-F1 punishes a model that ignores a class. Plain accuracy does not do this so strongly.
</details>

---

## Lesson 4 — The one-standard-error rule (wine)
**Predict:** which of the four models are within one standard error of the best?

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from shootout_tools import MODELS, folds, new_model, split_rows, with_prep

X, y = load_wine(return_X_y=True)
train, _, _ = split_rows(len(y))
X, y = X[train], y[train]
scores = {m: cross_val_score(with_prep("scaled", new_model(m)), X, y, cv=folds()) for m in MODELS}
for m, s in scores.items():
    print(f"{m:9s}mean {s.mean():.4f}  SE {s.std(ddof=1) / np.sqrt(len(s)):.4f}")
best = max(scores, key=lambda m: scores[m].mean())
line = scores[best].mean() - scores[best].std(ddof=1) / np.sqrt(5)
print("best:", best, "| line:", round(line, 4), "| above the line:", [m for m in MODELS if scores[m].mean() >= line])
```

<details><summary>Check after you try</summary>

Logistic regression and SVM tie for the best (**0.976**, SE 0.0098), so the line is **0.9662**. Naive Bayes (0.968) is above it. KNN (0.951) is below. If you decided before that "simple" means **Naive Bayes, then logistic, then KNN, then SVM**, the rule picks **Naive Bayes**. With a different order of "simple" you pick another model. That is why the order must be decided **before** you look.
</details>

---

## Lesson 5 — Prediction time and the number of rows
**Predict:** you make the training table 100 times bigger. Which model gets slower at prediction: logistic regression, KNN, or both?

```python
import time

import numpy as np
from sklearn.datasets import load_wine
from shootout_tools import new_model, split_rows, with_prep

X, y = load_wine(return_X_y=True)
train, _, _ = split_rows(len(y))
X, y = X[train], y[train]
rng = np.random.default_rng(0)
query = np.tile(X, (9, 1))[:1000]                        # 1000 rows to predict


def predict_ms(model):
    seconds = []
    for _ in range(5):
        start = time.perf_counter()
        model.predict(query)
        seconds.append(time.perf_counter() - start)
    return 1000 * float(np.median(seconds))


for copies in [1, 100]:
    # made-up bigger table: the same rows, each with a tiny random shake
    big = np.vstack([X * (1 + 0.001 * rng.normal(size=X.shape)) for _ in range(copies)])
    big_y = np.tile(y, copies)
    for name in ["logistic", "knn"]:
        fitted = with_prep("scaled", new_model(name)).fit(big, big_y)
        print(f"{len(big_y):6d} training rows  {name:9s} predict 1000 rows: {predict_ms(fitted):.2f} ms")
```

<details><summary>Check after you try</summary>

Only **KNN** gets clearly slower, because it compares each new row with **every** stored row. Logistic regression keeps 13 weights for each class, so the number of training rows does not change its prediction time. The times are different on every computer. In the author's run, KNN needed roughly twice as long with 100 times more rows, and logistic regression barely moved. (Part of KNN's time is fixed work, so the growth is not 100 times.)
</details>

---

## Lesson 6 — How big is the saved model?
**Predict:** which model keeps the most numbers on `spambase`, and which keeps the fewest?

```python
from shootout_tools import CHOSEN_PREP, MODELS, new_model, train_and_validation, with_prep

print(f"{'dataset':15s}{'logistic':>9s}{'nb':>8s}{'knn':>10s}{'svm':>9s}   support vectors")
for data, prep in CHOSEN_PREP.items():
    X, y, _, _ = train_and_validation(data)
    f = {m: with_prep(prep, new_model(m)).fit(X, y).named_steps["model"] for m in MODELS}
    size = [f["logistic"].coef_.size + f["logistic"].intercept_.size,
            f["nb"].theta_.size + f["nb"].var_.size + f["nb"].class_prior_.size,
            X.size + y.size,                                     # KNN keeps the training table
            f["svm"].support_vectors_.size + f["svm"].dual_coef_.size + f["svm"].intercept_.size]
    print(f"{data:15s}{size[0]:>9,}{size[1]:>8,}{size[2]:>10,}{size[3]:>9,}   {f['svm'].n_support_.sum()} of {len(y)}")
```

<details><summary>Check after you try</summary>

On `spambase`: logistic regression keeps **58** numbers (57 weights and an intercept), Naive Bayes **230**, the SVM **47,793** and KNN **170,926** (the whole training table, including the labels). KNN is the biggest on all three datasets, and logistic regression is the smallest. The SVM keeps 824 of the 2,947 training rows as support vectors. We count default settings and ignore the preparation step, so this is a rough size, not a file size.
</details>

---

## Lesson 7 — Break the API (spambase)
**Predict:** which of these rows does the API refuse? Which status code?

```python
from fastapi.testclient import TestClient

from app import build_app
from shootout_tools import load_dataset, new_model, split_rows, with_prep

X, y = load_dataset("spambase")
train, _, _ = split_rows(len(y))
model = with_prep("log+scaled", new_model("logistic")).fit(X.to_numpy(float)[train], y[train])
client = TestClient(build_app(model, list(X.columns)))
row = X.iloc[train[0]].to_dict()
tries = [("a good row", row),
         ("capital_run_length_total = 5000", {**row, "capital_run_length_total": 5000}),
         ("word_freq_free = 120", {**row, "word_freq_free": 120}),
         ("word_freq_free = None", {**row, "word_freq_free": None}),
         ("word_freq_free = True", {**row, "word_freq_free": True}),
         ("an extra column", {**row, "colour": "red"})]
for name, one in tries:
    answer = client.post("/predict", json={"rows": [one]})
    print(f"{name:34s}{answer.status_code}")
```

<details><summary>Check after you try</summary>

The good row, the large `capital_run_length_total` (it is a **count**, not a percent) and the extra column all get **200**. The code only looks at the columns the model needs and ignores extra keys. A value of 120 in a **percent** column, `None` and `True` get **422**. Do you want an extra column to be refused too? That is a design choice: write down which one you picked.
</details>

---

## Final task — advise a team
A team has **50,000 rows**, **20 numeric columns**, a spam-like two-class target, and a rule that **one prediction must take under 5 milliseconds**. They also must **explain** each decision to a customer.

Write 4 sentences:
1. Which of the four models do you test first, and why?
2. Which one do you expect to be a poor fit, and why?
3. How do you compare them fairly? (name three rules)
4. What would make you change your mind?

Put your answer in [results_log.md](results_log.md).
