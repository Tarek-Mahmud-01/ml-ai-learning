# Day 29 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The test rows are **not used**.

| Dataset | One row is... | From |
|---|---|---|
| breast cancer | one tumour sample, 30 measurements. **1 = malignant** is the positive class (we turn the scikit-learn labels around) | built into scikit-learn (`load_breast_cancer`), UCI, CC BY 4.0. Day 1 split: 398 training rows, 85 validation rows |
| `spambase.csv` | one e-mail (positive = spam) | UCI, CC BY 4.0. Same file as Day 26. Day 1 split: 2,947 training rows, 631 validation rows |

---

## Lesson 1 — How many trees? (the formula)
**Predict:** with `σ² = 1`, the variance of a forest can never go below `ρ`. We want the second term, `(1 − ρ)/B`, to be **at most 5% of the floor**. Do you need more trees when `ρ` is small or when it is big?

```python
import numpy as np

print("floor rho*sigma2 = rho (sigma2 = 1). Trees needed so that the second term is at most 5% of the floor:")
for rho in [0.1, 0.4, 0.7]:
    trees = int(np.ceil((1 - rho) / (0.05 * rho)))
    print(f"rho {rho}: {trees} trees | variance with that many trees {rho + (1 - rho) / trees:.4f} | floor {rho}")
```

<details><summary>Check after you try</summary>

**More trees when `ρ` is small.** For `ρ = 0.1` you need 180 trees, for `ρ = 0.4` you need 30, and for `ρ = 0.7` only 9. When the trees are very alike, a few of them already reach the floor, and more trees add nothing. When they are different (`ρ` small), the second term stays big for longer, so more trees keep helping. So a forest of very different trees (for example Extra Trees) may need more trees to reach its floor. It is also one reason why the curve of section 7 flattens later for some data sets.
</details>

---

## Lesson 2 — OOB, CV and validation on breast cancer
**Predict:** the training accuracy of a forest on these 398 rows will be 1.0. Will the OOB score be close to the CV score?

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from forest_tools import cancer_split

X, y, X_val, y_val, names = cancer_split()
print(f"{len(y)} training rows ({y.mean():.1%} malignant), {len(y_val)} validation rows")
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for trees in [25, 100, 500]:
    forest = RandomForestClassifier(trees, oob_score=True, random_state=0, n_jobs=-1).fit(X, y)
    folds = cross_val_score(RandomForestClassifier(trees, random_state=0, n_jobs=-1), X, y, cv=cv)
    print(f"{trees:4d} trees: training {forest.score(X, y):.4f} | OOB {forest.oob_score_:.4f} | CV {folds.mean():.4f} | validation {forest.score(X_val, y_val):.4f}")
```

<details><summary>Check after you try</summary>

The training accuracy is **1.0000** for every forest: a lie, because every tree has seen about 63% of the rows. The OOB scores are **0.9472, 0.9623 and 0.9598**, and the CV scores are **0.9597, 0.9572 and 0.9598**: they agree within 1.3 points for 25 trees, within about 0.5 points for 100 trees and exactly for 500. The validation rows give **0.9412** for all three (80 of 85 rows right). With 85 rows, one row is 1.2 points, so the validation score cannot see the small differences. OOB and CV use all 398 rows.
</details>

---

## Lesson 3 — Does `max_features` matter on small, clean data?
**Predict:** on the spam data, a small `m` (1 to 7) was better than all columns. Is the picture the same for the 30 columns of breast cancer?

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from forest_tools import cancer_split

X, y, X_val, y_val, names = cancer_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("m   one tree (validation)   forest CV")
for m in [1, 2, 5, 10, 20, 30]:
    forest = RandomForestClassifier(200, max_features=m, random_state=0, n_jobs=-1).fit(X, y)
    one_tree = np.mean([tree.predict(X_val.astype(np.float32)) == y_val for tree in forest.estimators_])
    cv_score = cross_val_score(RandomForestClassifier(200, max_features=m, random_state=0, n_jobs=-1), X, y, cv=cv).mean()
    print(f"{m:<3d} {one_tree:19.4f} {cv_score:12.4f}")
```

<details><summary>Check after you try</summary>

**Not much.** The forest CV score stays between **0.9572 and 0.9648** for every `m`, and the best value is at `m = 1` (0.9648), but the whole range is 0.8 points, inside the noise (one standard error is about 0.8 points here). A single tree gets stronger with `m` (0.890 at `m = 1`, and 0.903 to 0.908 for `m` from 10 to 30), as on the spam data. The forest score hardly changes. A likely reason is that the 30 columns are strongly related (radius, perimeter and area say almost the same), so the trees reach similar answers with any `m`. The lesson: the best `m` depends on the data, so test a few values with CV, and do not expect a big gain.
</details>

---

## Lesson 4 — Bagging a stable model
**Predict:** we bag 50 copies of a full tree, of a logistic regression and of a 1-nearest-neighbour model on the spam data. Which one gains most?

```python
from sklearn.ensemble import BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from forest_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
bases = {"full tree": DecisionTreeClassifier(random_state=0),
         "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
         "1 nearest neighbour": make_pipeline(StandardScaler(), KNeighborsClassifier(1))}
print("base model            alone   bagged (50)   gain")
for name, base in bases.items():
    alone = cross_val_score(base, X, y, cv=cv).mean()
    bagged = cross_val_score(BaggingClassifier(base, n_estimators=50, random_state=0, n_jobs=-1), X, y, cv=cv).mean()
    print(f"{name:21s} {alone:.4f} {bagged:11.4f} {bagged - alone:+8.4f}")
```

<details><summary>Check after you try</summary>

The **tree** gains **+3.8 points** (0.8938 to 0.9321). The **logistic regression** gains **+0.03 points**: nothing. The **1-nearest-neighbour** gains **+0.6 points**. A logistic regression is a **stable** model: a bootstrap sample changes its coefficients only a little, so the 50 models are almost the same (`ρ` near 1) and averaging them does nothing. A full tree is **unstable**, so its copies differ and the average is much better. Bagging helps high-variance models.
</details>

---

## Lesson 5 — Importance with a random column (breast cancer)
**Predict:** we add one column of random numbers. On the spam data, the impurity importance ranked it 16th of 59. Where will it rank here?

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from forest_tools import cancer_split

X, y, X_val, y_val, names = cancer_split()
rng = np.random.default_rng(1)
A, A_val = np.c_[X, rng.random(len(y))], np.c_[X_val, rng.random(len(y_val))]
columns = names + ["random_number"]
forest = RandomForestClassifier(300, random_state=0, n_jobs=-1).fit(A, y)
impurity = forest.feature_importances_
permutation = permutation_importance(forest, A_val, y_val, n_repeats=20, random_state=0, n_jobs=-1)
j = len(columns) - 1
print(f"{len(columns)} columns. random_number: impurity {impurity[j]:.4f} (rank {(-impurity).argsort().argsort()[j] + 1}) | permutation {permutation.importances_mean[j]:+.4f}")
print("top 3 by impurity:   ", [columns[i] for i in np.argsort(-impurity)[:3]])
print("top 3 by permutation:", [columns[i] for i in np.argsort(-permutation.importances_mean)[:3]])
print("columns with a permutation drop above 0.005:", int((permutation.importances_mean > 0.005).sum()))
```

<details><summary>Check after you try</summary>

**Last.** Here the random column has an impurity importance of 0.0028 and **rank 31 of 31**, so the bias did **not** show on this data: the real columns are so strong that the noise gets almost no splits. Its permutation importance is 0.0000. The **bias of impurity importance depends on the data**: it showed on the spam data (many weak columns), and it did not show here, where a few columns dominate.
But the two top-3 lists are **different**. Impurity says `mean concave points`, `worst radius`, `worst area`. Permutation says `mean texture`, `worst texture`, `compactness error`. Only **2 columns** have a permutation drop above 0.005. The size columns (radius, perimeter, area) are so alike that when one is shuffled, the others still carry the information, so their permutation drop is small. **Correlated columns share the credit.** The permutation list is not a ranking of "how much the column knows", but "how much the model loses if only this column is destroyed".
</details>

---

## Lesson 6 — Extra Trees on breast cancer
**Predict:** will Extra Trees beat a random forest on these 398 rows?

```python
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from forest_tools import cancer_split

X, y, X_val, y_val, names = cancer_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
for name, make in [("random forest", RandomForestClassifier), ("extra trees", ExtraTreesClassifier)]:
    folds = cross_val_score(make(300, random_state=0, n_jobs=-1), X, y, cv=cv)
    model = make(300, random_state=0, n_jobs=-1).fit(X, y)
    print(f"{name:14s} CV {folds.mean():.4f} ± {folds.std():.4f} | validation {model.score(X_val, y_val):.4f}")
```

<details><summary>Check after you try</summary>

Extra Trees have a CV of **0.9698** against **0.9623** (a gain of 0.75 points, with a standard deviation of 1.7 points over the folds: a **tie**). On the validation rows they get **0.9647** against **0.9294**: three rows of 85. One row is 1.2 points, so we cannot call it a win. On both data sets Extra Trees were at least as good as the forest, so they are a cheap thing to try. But a gap this small needs a bigger data set or repeated CV before you believe it.
</details>

---

## Final task — report to a manager
A manager says: **"One decision tree gave us 89% on the spam filter. Why should we use 200 trees? It is slower and nobody can read it."**

Write 4 sentences:
1. What does the forest gain in accuracy, and why? (use the numbers of lesson section 1)
2. What does it lose?
3. How do you know the forest score is honest, without touching the test rows? (Two ways.)
4. What is the main setting to tune, and what do you expect from it?

Put your answer in [results_log.md](results_log.md).
