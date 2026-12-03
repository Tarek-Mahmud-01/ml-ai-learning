# Day 21 — Practice by topic with datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The test rows are **not used**.

| Dataset | One row is... | From |
|---|---|---|
| `payments_sim.csv` | one card payment (**made up** by us) | `make_payments_data.py` |
| `churn.csv` | one phone customer (positive = left) | UCI, CC BY 4.0 |
| `spambase.csv`, thinned to 5% spam **by us** | one e-mail (positive = spam) | UCI, CC BY 4.0. The thinning is **made for practice**: the real share is 39% |

---

## Lesson 1 — The accuracy trap on a real table (churn)
**Predict:** the churn table has about 16% churners. What accuracy does "nobody leaves" get? Will a logistic regression be much better?

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fraud_tools import churn_split

X, y, X_val, y_val, names = churn_split()
print(f"churn in the training rows: {y.mean():.1%}, in the validation rows: {y_val.mean():.1%}")
for name, model in [("nobody leaves", DummyClassifier(strategy="prior")),
                    ("logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)))]:
    score = model.fit(X, y).predict_proba(X_val)[:, 1]
    pred = (score >= 0.5).astype(int)
    print(f"{name:20s} accuracy {accuracy_score(y_val, pred):.3f} | recall {recall_score(y_val, pred):.3f} | PR-AUC {average_precision_score(y_val, score):.3f}")
```

<details><summary>Check after you try</summary>

"Nobody leaves" gets **0.837** accuracy and finds no churner. The logistic regression gets **0.873**: only 3.6 points more, and it finds only **33.8%** of the churners (the same numbers as Day 20). Its PR-AUC is **0.699**, against 0.163 for a random model.
</details>

---

## Lesson 2 — A weight is the same as copying rows (payments)
**Predict:** a class weight of 5 for fraud, or every fraud row written 5 times. Will the two models have the same coefficients?

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from fraud_tools import payments_split

X, y, X_val, y_val, names = payments_split()
Z = StandardScaler().fit_transform(X)
weighted = LogisticRegression(max_iter=2000, class_weight={0: 1, 1: 5}).fit(Z, y)
Z_copies = np.vstack([Z] + [Z[y == 1]] * 4)                 # every fraud row is now there 5 times
y_copies = np.r_[y, np.ones(4 * y.sum(), int)]
copied = LogisticRegression(max_iter=2000).fit(Z_copies, y_copies)
print("rows:", len(y), "->", len(y_copies))
print("same coefficients (difference below 0.000001):", bool(np.allclose(weighted.coef_, copied.coef_, atol=1e-6)))
```

<details><summary>Check after you try</summary>

**Yes.** The table grows from 21,000 to 22,688 rows (4 × 422 extra rows), and the coefficients agree to 6 decimals. The loss of a copied row is added 5 times, which is what a weight of 5 does. A weight is cheaper: no extra rows. The same is true for random over-sampling: it is a weight, written in a slow way.
</details>

---

## Lesson 3 — Weights and SMOTE when only 5% are spam
**Predict:** we keep all normal e-mails and only about 5% spam (98 spam rows in 1,864 training rows). Will class weights raise the F1 of the logistic regression? Will SMOTE help a random forest?

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from fraud_tools import spam_rare_split

X, y, X_val, y_val, names = spam_rare_split()
print(f"{len(y)} training rows, {int(y.sum())} spam ({y.mean():.1%}); {len(y_val)} validation rows, {int(y_val.sum())} spam")
cv = StratifiedKFold(5, shuffle=True, random_state=42)
forest = lambda: RandomForestClassifier(200, random_state=0, n_jobs=-1)
models = {"logistic plain": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
          "logistic + weights": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
          "forest plain": forest(),
          "forest + SMOTE": make_pipeline(StandardScaler(), SMOTE(random_state=0), forest())}
print("model                 CV: recall precision    F1 PR-AUC | validation F1")
for name, model in models.items():
    score = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (score >= 0.5).astype(int)
    val = f1_score(y_val, model.fit(X, y).predict(X_val))
    print(f"{name:21s} {recall_score(y, pred):12.3f} {precision_score(y, pred):9.3f} {f1_score(y, pred):5.3f} {average_precision_score(y, score):6.3f} | {val:.3f}")
```

<details><summary>Check after you try</summary>

- **Logistic + weights does not raise the F1.** Recall goes from 0.520 to **0.847**, but precision falls from 0.671 to 0.409, so the CV F1 goes **down** (0.586 to 0.551). PR-AUC also falls a little (0.591 to 0.535). Same story as the payments.
- **Forest + SMOTE helps here.** The plain forest at the 0.5 cut finds only 37.8% of the spam (recall 0.378). With SMOTE inside the folds, recall is **0.724** and the CV F1 rises from 0.525 to **0.740**. The PR-AUC changes from 0.787 to 0.817: a gain of 3 points, about one standard error, so **do not read it as a real gain**. The big F1 jump is mostly a **shift of the operating point** of a forest that was too careful.
- The validation rows hold only **18 spam e-mails**: one row is 5.6 points of recall. The validation F1 (0.690 and 0.718 for the forest) is too noisy to separate the two. This is why we choose by CV.
</details>

---

## Lesson 4 — Fix the colleague's code (churn)
**Predict:** the colleague scales, selects 5 columns, and applies SMOTE on the whole training table, then cross-validates a forest. Is the F1 he reports too high? By how much?

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from fraud_tools import churn_split

X, y, X_val, y_val, names = churn_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
forest = lambda: RandomForestClassifier(100, random_state=0, n_jobs=-1)

# the colleague's code: three steps first, then CV
Z = StandardScaler().fit_transform(X)
Z = SelectKBest(f_classif, k=5).fit_transform(Z, y)
Z, y_new = SMOTE(random_state=0).fit_resample(Z, y)
print("colleague, CV F1:   ", round(cross_val_score(forest(), Z, y_new, cv=cv, scoring="f1").mean(), 4))

# your turn: the same three steps, but inside a pipeline
pipe = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=5), SMOTE(random_state=0), forest())
print("pipeline, CV F1:    ", round(cross_val_score(pipe, X, y, cv=cv, scoring="f1").mean(), 4))
print("pipeline, validation F1:", round(f1_score(y_val, pipe.fit(X, y).predict(X_val)), 4))
```

<details><summary>Check after you try</summary>

The colleague reports an F1 of **0.948**. The pipeline gives **0.740** in CV, and the validation rows say **0.708**. The colleague's number is **0.21 too high**. The main fault is SMOTE before the folds: the extra rows leak, and the scored rows are balanced too. Try it yourself: change the code so that only **one** of the three steps is done outside the folds, and see which one moves the F1 most (we expect SMOTE, and almost nothing for the scaling).
</details>

---

## Lesson 5 — Who chooses the cut? (churn)
**Predict:** we choose the cut that gives the best F1 on the **validation** rows themselves. Will its F1 on the same rows be higher or lower than with the cut from the out-of-fold scores?

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fraud_tools import churn_split


def best_cut(truth, score):
    p, r, cuts = precision_recall_curve(truth, score)
    f1 = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1])
    return cuts[np.nanargmax(f1)], np.nanmax(f1)


X, y, X_val, y_val, names = churn_split()
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
out_of_fold = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
score_val = model.fit(X, y).predict_proba(X_val)[:, 1]
cut_cv, f1_cv = best_cut(y, out_of_fold)
cut_val, f1_val = best_cut(y_val, score_val)
print(f"cut chosen on the out-of-fold scores: {cut_cv:.3f} -> validation F1 {f1_score(y_val, score_val >= cut_cv):.3f}")
print(f"cut chosen on the validation rows:    {cut_val:.3f} -> validation F1 {f1_val:.3f}   (the same rows chose and judged)")
print(f"cut 0.5:                              validation F1 {f1_score(y_val, score_val >= 0.5):.3f}")
```

<details><summary>Check after you try</summary>

**Higher**, but only a little: **0.653** against **0.644**. The cut chosen on the validation rows (0.233) is tuned to the luck of those rows, so its F1 is a bit too good, and it is not a fair number. The honest cut is 0.284, from the out-of-fold scores. Both cuts are far better than 0.5 (F1 **0.464**). With a smaller validation set, or with more cuts to try, the optimism would be larger.
</details>

---

## Lesson 6 — Find the leak (churn)
**Predict:** we add a made-up column `closing_call_done`: 1 for 97% of the customers who left, and 1% of the others. It is filled in **after** the customer leaves. Which column has the highest single-column AUC? What happens to the PR-AUC if you keep it?

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fraud_tools import churn_split

X, y, X_val, y_val, names = churn_split()
rng = np.random.default_rng(5)


def add_column(labels):         # made up: filled in AFTER the customer has left (97% of leavers, 1% of the others)
    return np.where(labels == 1, rng.random(len(labels)) < 0.97, rng.random(len(labels)) < 0.01).astype(float)[:, None]


X_leak, X_val_leak = np.hstack([X, add_column(y)]), np.hstack([X_val, add_column(y_val)])
columns = names + ["closing_call_done"]
for j, name in enumerate(columns):
    auc = roc_auc_score(y, X_leak[:, j])
    print(f"{name:24s} {max(auc, 1 - auc):.3f}")
for label, A, B in [("without the column", X, X_val), ("with the column", X_leak, X_val_leak)]:
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(A, y)
    print(f"{label:19s} validation PR-AUC {average_precision_score(y_val, model.predict_proba(B)[:, 1]):.3f}")
```

<details><summary>Check after you try</summary>

`closing_call_done` has an AUC of **0.977**. The best real column is `status` with 0.807. With the leak, the validation PR-AUC jumps from **0.699** to **0.991**. A real model cannot use this column: at the moment we predict, the customer has not left yet. Note that the scan is only a **hint**. A leak can be weaker than this one, and a real strong column (here, `status` at 0.807) can look suspicious without being a leak. The question "when is this value known?" decides.
</details>

---

## Final task — report to a manager
A manager says: **"Our fraud model has 98% accuracy, so it is very good. Can we switch it on?"**

Write 4 sentences:
1. What does the number 98% tell us about the model? (use the numbers of section 1 of the lesson)
2. Which two numbers would you ask for?
3. What could you do to find more fraud, and what does it cost?
4. How would you check that a new score is not inflated by leakage?

Put your answer in [results_log.md](results_log.md).
