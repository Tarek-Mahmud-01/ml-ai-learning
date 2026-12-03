# Day 38 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. All three data sets are loaded from scikit-learn (nothing is copied into the book).
We use the Day 1 split and look at the **training rows only** (70% of the rows).

| Dataset | One row is... | From |
|---|---|---|
| digits (`load_digits`) | one 8 × 8 picture of a digit: 64 pixel columns, 1,797 rows, 10 classes | UCI Optical Recognition of Handwritten Digits. CC BY 4.0 |
| wine (`load_wine`) | one wine: 13 chemical measurements, 178 rows, 3 grape varieties | UCI Wine. CC BY 4.0 |
| diabetes (`load_diabetes`) | one patient: 10 columns, the target is a disease-progress number, 442 rows (Days 1 to 15) | B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least Angle Regression" (2004). We found no licence statement, so it is only loaded at run time |

---

## Lesson 1 — Variance threshold (digits)
**Predict:** how many of the 64 pixel columns never change in the training rows? How many columns are left if we remove every column with a variance of 1 or less?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.feature_selection import VarianceThreshold

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
X = X[order[:int(0.70 * len(y))]]                        # 1,257 training rows
print("columns with variance 0:", int((X.var(axis=0) == 0).sum()))
print("columns with variance below 1:", int((X.var(axis=0) < 1).sum()))
print("columns left with VarianceThreshold(1.0):", int(VarianceThreshold(1.0).fit(X).get_support().sum()))
```

<details><summary>Check after you try</summary>

**3** pixels are always 0, and **16** have a variance below 1 (they are almost always 0). `VarianceThreshold(1.0)` keeps **48** columns. All pixels share one unit (0 to 16), so a variance limit is fair here. This is the case where the filter is useful: columns that hardly ever change.
</details>

---

## Lesson 2 — Chi-square on pixels (digits)
**Predict:** pixel values are non-negative, so chi-square works. Will the best pixels be in the middle of the picture or at its border?

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.feature_selection import chi2

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
rows = order[:int(0.70 * len(y))]
score, p_value = chi2(X[rows], y[rows])
best = np.argsort(-score)[:5]
print("best pixels (row, column):", [(int(i // 8), int(i % 8)) for i in best])
print("their chi-square scores:", score[best].round(0))
```

<details><summary>Check after you try</summary>

The best pixels are in rows 4 to 6, in the **middle** of the picture: (5, 2), (4, 1), (5, 3), (4, 2) and (6, 6), with scores between 3,500 and 4,400. A pixel that is almost always white cannot tell the digits apart. The chi-square score is for a **class label with many classes** here (10 digits): it asks whether the pixel's total is spread over the digits as it would be by chance.
</details>

---

## Lesson 3 — VIF on wine
**Predict:** wine has 13 chemical columns. Are there copies of each other, as in the cancer data (where 24 of 30 columns had a VIF above 10)?

```python
import numpy as np
from sklearn.datasets import load_wine

data = load_wine()
order = np.random.default_rng(42).permutation(len(data.target))
X = data.data[order[:int(0.70 * len(order))]]            # 124 training rows
vif = np.diag(np.linalg.inv(np.corrcoef(X.T)))
print("columns with VIF above 5:", int((vif > 5).sum()), "| above 10:", int((vif > 10).sum()))
for j in np.argsort(-vif)[:3]:
    print(f"{data.feature_names[j]:32s} VIF {vif[j]:.1f}")
```

<details><summary>Check after you try</summary>

Only **one** column has a VIF above 5 (`flavanoids`, 6.8), and **none** is above 10. The next ones are `total_phenols` (4.1) and `od280/od315_of_diluted_wines` (4.0). The wine columns are related, but they are not copies of each other, so a VIF filter would remove little. This is why we look at the numbers before we choose a filter.
</details>

---

## Lesson 4 — Mutual information on wine
**Predict:** which wine column tells us most about the grape variety?

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

data = load_wine()
order = np.random.default_rng(42).permutation(len(data.target))
rows = order[:int(0.70 * len(order))]
X, y = StandardScaler().fit_transform(data.data[rows]), data.target[rows]
mi = mutual_info_classif(X, y, random_state=0)
for j in np.argsort(-mi)[:4]:
    print(f"{data.feature_names[j]:32s} MI {mi[j]:.2f}")
```

<details><summary>Check after you try</summary>

`flavanoids` is first (0.63), then `color_intensity` (0.52), `od280/od315_of_diluted_wines` (0.51) and `proline` (0.50). The values come from a nearest-neighbour estimate, so they can change a little with the random seed. Look at the **order**, not at the third decimal.
</details>

---

## Lesson 5 — How many wine columns? (RFECV)
**Predict:** with logistic regression, will the best CV accuracy need all 13 columns?

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

data = load_wine()
order = np.random.default_rng(42).permutation(len(data.target))
rows = order[:int(0.70 * len(order))]
X, y = StandardScaler().fit_transform(data.data[rows]), data.target[rows]
cv = StratifiedKFold(5, shuffle=True, random_state=42)
rfe = RFECV(LogisticRegression(max_iter=5000), step=1, cv=cv, scoring="accuracy").fit(X, y)
print("columns kept:", rfe.n_features_, "| CV accuracy with them:", rfe.cv_results_["mean_test_score"].max().round(3),
      "| with all 13:", rfe.cv_results_["mean_test_score"][-1].round(3))
print([str(data.feature_names[j]) for j in np.where(rfe.support_)[0]])
```

<details><summary>Check after you try</summary>

RFECV keeps **8** columns, with a CV accuracy of **0.984**, against **0.976** with all 13. (The scaler here was fitted on all the training rows before RFECV, a small leak that matters little for a scaler. In a real project, put it in a pipeline.) The difference is 0.8 points on 124 rows: about 1 row. The honest message is "8 columns are as good as 13", not "8 columns are better".
</details>

---

## Lesson 6 — Lasso picks columns (diabetes)
**Predict:** the correlation ranking of Day 3 starts with `bmi`, `s5`, `bp`. As the Lasso penalty `alpha` grows, which two columns survive last?

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

data = load_diabetes()
order = np.random.default_rng(42).permutation(len(data.target))
rows = order[:int(0.70 * len(order))]
X, y = StandardScaler().fit_transform(data.data[rows]), data.target[rows]
for alpha in [0.1, 1, 3, 10, 30]:
    weights = Lasso(alpha=alpha, max_iter=10000).fit(X, y - y.mean()).coef_
    print(f"alpha {alpha:5}: {int((weights != 0).sum())} columns left:", [str(data.feature_names[j]) for j in np.where(weights != 0)[0]])
```

<details><summary>Check after you try</summary>

The columns left are 9, 8, 7, 4 and 2. The last two are **`bmi` and `s5`**, the same two as at the top of the correlation ranking on Day 3. With `alpha = 10`, the four columns are `bmi`, `bp`, `s3` and `s5`. Note that `s3` stays although its correlation with the target was ranked only sixth: its link is negative, and it can add something that `bmi` does not have. A **small alpha** keeps many columns, a **big alpha** keeps few.
</details>

---

## Final task — a manager's request
A manager says: **"We have 2,000 columns and 800 customers. Pick the 20 best columns by their correlation with the target, then test the model by cross-validation."**

Write 4 sentences:
1. What is wrong with this plan?
2. How would you change the order of the steps?
3. What would you use instead of (or together with) correlation?
4. What would you report to the manager?

Put your answer in [results_log.md](results_log.md).
