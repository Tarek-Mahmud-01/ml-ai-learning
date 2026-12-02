# Day 27 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. Every table is cut with the Day 1 split (seed 42). **The test rows are not used today.**

| Dataset | One row is... | From |
|---|---|---|
| breast cancer | one tumour sample: 30 measurements; positive class = malignant | built into scikit-learn (UCI, CC BY 4.0) |
| wine | one Italian wine: 13 measurements; 3 growers (classes 0, 1, 2) | built into scikit-learn (UCI, CC BY 4.0) |
| diabetes | one patient: 10 columns; the target is a disease score | built into scikit-learn |

---

## Lesson 1 — Impurity of a real class mix (breast cancer)
**Predict:** 38% of the 398 training rows are malignant. Is the Gini impurity above or below 0.5? And the entropy: above or below 1?

```python
from tree_tools import cancer_split, entropy, gini

X, y, _, _ = cancer_split()
print(f"{len(y)} training rows, share malignant {y.mean():.4f}")
print(f"Gini {gini(y):.4f} | entropy {entropy(y):.4f}")
print("Gini if the share were 0.5:", gini([0, 1] * 5))
```

<details><summary>Check after you try</summary>

Gini is **0.4721** and entropy is **0.9594**. For two classes, neither can be above 0.5 (Gini) or 1 (entropy), and a 38 / 62 mix is close to the worst case. Check by hand: 2 × 0.3819 × 0.6181 = 0.4721.
</details>

---

## Lesson 2 — Which question is best? (breast cancer)
**Predict:** three questions: "worst radius ≤ 16.8", "mean texture ≤ 18" and "worst concave points ≤ 0.14". Which has the highest information gain, and which the lowest?

```python
from tree_tools import cancer_split, information_gain

X, y, _, _ = cancer_split()
for column, cut in [("worst radius", 16.8), ("mean texture", 18.0), ("worst concave points", 0.14)]:
    left = (X[column] <= cut).to_numpy()
    groups = [y[left], y[~left]]
    print(f"{column} <= {cut}: left {left.sum()} rows ({y[left].sum()} malignant), right {(~left).sum()} rows ({y[~left].sum()} malignant)")
    print(f"   information gain {information_gain(y, groups):.4f} | Gini gain {information_gain(y, groups, 'gini'):.4f}")
```

<details><summary>Check after you try</summary>

"Worst radius ≤ 16.8" is best (information gain **0.6109**), then "worst concave points ≤ 0.14" (**0.5309**). "Mean texture ≤ 18" is weak (**0.1189**): its left group is 14.6% malignant and its right group 53.5%. The radius question gives 8.7% on the left and 97.0% on the right, so its groups are much purer. A good question makes the groups very different from each other.
</details>

---

## Lesson 3 — The best cut of every column (breast cancer)
**Predict:** which kinds of columns will have the highest Gini gain: `worst ...` and `mean ...` measures of size and shape, or `... error` columns?

```python
import pandas as pd
from tree_tools import best_threshold, cancer_split

X, y, _, _ = cancer_split()
found = pd.DataFrame({c: best_threshold(X[c], y, "gini") for c in X.columns}, index=["cut", "gain"]).T
found = found.sort_values("gain", ascending=False)
print(found.head(5).round(4))
print(found.tail(3).round(4))
```

<details><summary>Check after you try</summary>

The top five are `worst radius` (gain 0.3471, cut 16.795), `mean concave points`, `worst perimeter`, `worst area` and `worst concave points`. The bottom three are `texture error` (0.0057), `fractal dimension error` and `smoothness error`. Size and shape columns separate the classes well. Some "error" columns are almost useless as a **single** question. They can still help later in a tree, after other questions.
</details>

---

## Lesson 4 — Gini or entropy on three classes (wine)
**Predict:** on the breast-cancer data both criteria chose the same root. Will they also do so on wine, which has **three** classes?

```python
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier
from tree_tools import best_threshold, entropy, gini, split_rows

data = load_wine(as_frame=True)
train, val, _ = split_rows(len(data.target))
X, y = data.data.iloc[train], data.target.to_numpy()[train]
X_val, y_val = data.data.iloc[val], data.target.to_numpy()[val]
print(f"{len(y)} training rows, rows of each class {pd.Series(y).value_counts().sort_index().tolist()}, Gini {gini(y):.4f}, entropy {entropy(y):.4f}")
for kind in ["gini", "entropy"]:
    gains = {c: best_threshold(X[c], y, kind) for c in X.columns}
    top = sorted(gains.items(), key=lambda item: -item[1][1])[:3]
    print(kind, "best 3:", [(c, round(float(cut), 3), round(gain, 4)) for c, (cut, gain) in top])
    tree = DecisionTreeClassifier(criterion=kind, max_depth=2, random_state=0).fit(X, y)
    print(f"   depth-2 tree: root {X.columns[tree.tree_.feature[0]]} <= {tree.tree_.threshold[0]:.3f}, validation accuracy {tree.score(X_val, y_val):.4f} ({len(y_val)} rows)")
```

<details><summary>Check after you try</summary>

**No.** Gini chooses `color_intensity ≤ 3.945` as the root. Entropy chooses `od280/od315_of_diluted_wines ≤ 2.115`. The two criteria gave almost the same ranking on breast cancer, but here the top columns differ. The validation scores are 0.8846 (Gini) and 0.9231 (entropy), but that is one row of 26, so it does not show a winner. Lesson: "almost the same" is a **usual** result, not a law. With CV you can test both.
</details>

---

## Lesson 5 — A regression tree (diabetes)
**Predict:** the correlation table of Day 3 put `bmi` first. Will the best first question of a regression tree also be about `bmi`?

```python
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from tree_tools import best_threshold, diabetes_train, variance

X, y = diabetes_train()
print(f"{len(y)} training rows, variance of the target {variance(y):.1f}")
found = pd.DataFrame({c: best_threshold(X[c], y, "variance") for c in X.columns}, index=["cut", "reduction"]).T
print(found.sort_values("reduction", ascending=False).head(3).round(4))
stump = DecisionTreeRegressor(max_depth=1, random_state=0).fit(X, y)
print("scikit-learn stump asks:", X.columns[stump.tree_.feature[0]], "<=", round(stump.tree_.threshold[0], 4),
      "| leaf predictions", stump.tree_.value.ravel()[1:].round(1))
```

<details><summary>Check after you try</summary>

No: the best first question is **s5 ≤ −0.0038** (variance reduction 1703.4 of 5855.6), then `bmi` (1381.5) and `bp` (1042.0). The scikit-learn stump agrees with your search. Its two leaves predict the mean of their rows: **112.8** and **195.3**. Correlation asks "how straight is the line?", and a tree asks "where is the best cut?". They need not rank the columns in the same order.
</details>

---

## Lesson 6 — Scaling does nothing to a tree (breast cancer)
**Predict:** you standardise every column (mean 0, std 1) before the tree. Do the answers change? Does the root cut change?

```python
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tree_tools import cancer_split

X, y, X_val, y_val = cancer_split()
scaler = StandardScaler().fit(X)
raw = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
scaled = DecisionTreeClassifier(max_depth=3, random_state=0).fit(scaler.transform(X), y)
print("same answers on the validation rows:", bool((raw.predict(X_val) == scaled.predict(scaler.transform(X_val))).all()))
print(f"root question, raw columns:    worst radius <= {raw.tree_.threshold[0]:.3f}")
print(f"root question, scaled columns: worst radius <= {scaled.tree_.threshold[0]:.3f}  (in standard units)")
```

<details><summary>Check after you try</summary>

The answers are the **same** on all validation rows. The cut changes from 16.795 to 0.103, because the unit changed, but it sits at the same place in the order of the rows. Scaling adds a step and makes the cut harder to read. Do it for KNN, SVM and logistic regression, not for trees.
</details>

---

## Lesson 7 — Importance moves around (breast cancer)
**Predict:** you remove the column `worst radius`, the top column of the tree, and grow the tree again. Which column takes its place?

```python
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from tree_tools import cancer_split

X, y, _, _ = cancer_split()


def top(columns):
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[columns], y)
    return pd.Series(tree.feature_importances_, index=columns).nlargest(3).round(3)


print(top(list(X.columns)))
print(top([c for c in X.columns if c != "worst radius"]))
```

<details><summary>Check after you try</summary>

With all 30 columns the top is `worst radius` (0.794), then `worst concave points` (0.116) and `worst texture` (0.043). Without it, `mean concave points` takes over with **0.778**, then `worst area` (0.129) and `worst concavity` (0.065). The credit goes to whatever column is left to do the same job. Do not say "this column is the most important in the world" from one tree. Day 29 shows permutation importance.
</details>

---

## Final task — explain a split to a manager
A manager asks: **"Why does the model ask about `worst radius` first?"**

Write 4 sentences:
1. What does the first question do to the rows? (use the counts from lesson 2 or the lesson)
2. How did the tree choose this question? (name the score)
3. What does this choice **not** tell us about the cause of cancer?
4. What would you check before you trust this tree?

Put your answer in [results_log.md](results_log.md).
