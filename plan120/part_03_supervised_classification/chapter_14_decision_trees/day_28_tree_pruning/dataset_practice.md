# Day 28 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. Today's practice uses the **breast-cancer** data (built into scikit-learn, UCI, CC BY 4.0) with the Day 1 split: 398 training rows and 85 validation rows. **1 = malignant** is the positive class. The test rows are not used.

In lessons 3 and 4, **we add noise ourselves** (flipped labels and random columns). This noise is **made for practice**: it shows an effect that the clean data hides.

---

## Lesson 1 — The depth curve on clean data (breast cancer)
**Predict:** on the spam data the CV score peaked at depth 6 and then fell. Will it do the same here?

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from tree_tools import cancer_split

X, y, X_val, y_val = cancer_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("max_depth  leaves   train   CV (5 folds)  validation")
for depth in [1, 2, 3, 4, 5, 6, 8, None]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y)
    folds = cross_val_score(DecisionTreeClassifier(max_depth=depth, random_state=0), X, y, cv=cv)
    print(f"{str(depth):9s}  {tree.get_n_leaves():5d}   {tree.score(X, y):.4f}  {folds.mean():.4f}        {tree.score(X_val, y_val):.4f}")
```

<details><summary>Check after you try</summary>

**No.** Here the CV score keeps rising slowly and ends at **0.9446** for the full tree, which has only **17 leaves** (the data has few rows and clear signals). The validation score is **0.8824** for depth 3 and for the full tree, and the training score reaches 1.0. So a full tree does **not always** overfit badly: the amount depends on the noise and on the size of the data. Notice also that the validation rows (85 of them) look harder than the CV folds (0.88 against 0.94). One validation row is 1.2 points.
</details>

---

## Lesson 2 — Your tree against scikit-learn
**Predict:** the lesson said "within 2 points". Will the full trees of the two programs also agree within 2 points on these 85 validation rows?

```python
from sklearn.tree import DecisionTreeClassifier
from tree_tools import count_leaves, cancer_split, grow, predict

X, y, X_val, y_val = cancer_split()
print("settings               | mine: leaves, validation | sklearn: leaves, validation | same answers")
for max_depth, min_leaf in [(3, 1), (None, 5), (None, 1)]:
    mine = grow(X, y, 2, max_depth, min_leaf)
    theirs = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf, random_state=0).fit(X, y)
    a, b = predict(mine, X_val), theirs.predict(X_val)
    print(f"depth {str(max_depth):4s} min_leaf {min_leaf:2d} | {count_leaves(mine):10d}, {(a == y_val).mean():.4f} | {theirs.get_n_leaves():12d}, {(b == y_val).mean():.4f} | {(a == b).mean():.4f}")
```

<details><summary>Check after you try</summary>

With depth 3, the two trees are the **same**. For the other two settings the leaf counts are equal (12 and 12, 17 and 17), but the answers differ on a few rows: **95%** of the answers agree for `min_leaf 5`, and **94%** for the full tree. For the full tree my validation accuracy is **0.9176** and scikit-learn's is **0.8824**: a gap of **3.5 points**, which is 3 rows of 85. It is above the "2 points" of the lesson. Deep inside a tree, two columns can give the **same** gain on a few rows. Each program breaks the tie in its own way, and with only 85 validation rows, 3 rows are a big share. On the larger spam set (631 rows) the gap was 0.6 points. A check: scikit-learn's own full tree, fitted with `random_state` 0 to 7, scores between 0.8824 and 0.9412 on these 85 rows, so a gap of 3.5 points between two programs is inside the spread that one program shows with different tie-breaks.
</details>

---

## Lesson 3 — Noisy labels (breast cancer with 15% flipped labels)
**Predict:** we flip the label of 15% of the **training** rows (58 of 398), at random, and keep the validation labels clean. Which tree will do best on the clean validation rows: the full tree, `min_samples_leaf = 20`, or depth 3?

```python
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from tree_tools import cancer_split

X, y, X_val, y_val = cancer_split()
flip = np.random.default_rng(0).random(len(y)) < 0.15
noisy = np.where(flip, 1 - y, y)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print(f"{flip.sum()} training labels flipped (made-up noise)")
print("tree           leaves  train (noisy labels)  CV (noisy labels)  validation (clean labels)")
for name, options in [("full", {}), ("min_leaf 10", {"min_samples_leaf": 10}), ("min_leaf 20", {"min_samples_leaf": 20}), ("depth 3", {"max_depth": 3})]:
    tree = DecisionTreeClassifier(random_state=0, **options).fit(X, noisy)
    folds = cross_val_score(DecisionTreeClassifier(random_state=0, **options), X, noisy, cv=cv)
    print(f"{name:14s} {tree.get_n_leaves():5d}   {tree.score(X, noisy):15.4f}   {folds.mean():17.4f}   {tree.score(X_val, y_val):.4f}")
```

<details><summary>Check after you try</summary>

The **full tree** is the worst: it grows **55 leaves**, gets **1.0** on the noisy training labels (it memorised the flipped ones), but only **0.7765** on the clean validation rows, and its CV score is **0.6858**. `min_leaf 20` gives **0.8706** and depth 3 gives **0.8471**, with only 15 and 7 leaves. This is the case where a leaf-size rule helps a lot: with noisy labels, a leaf with few rows is a leaf that has learned a mistake. Also see that the CV score on the **noisy** labels (0.80 at best) is lower than the score on the clean validation rows: CV sees the noise in its test folds too.
</details>

---

## Lesson 4 — Useless columns (breast cancer plus random columns)
**Predict:** we add 30, then 100, columns of random numbers (made-up noise, no link to the label). Does the full tree get worse? Does the depth-3 tree?

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from tree_tools import cancer_split

X, y, X_val, y_val = cancer_split()
rng = np.random.default_rng(1)
print("random columns   full tree: leaves, validation | depth 3: leaves, validation")
for extra in [0, 30, 100]:
    X_more = np.hstack([X, rng.normal(size=(len(X), extra))])
    X_val_more = np.hstack([X_val, rng.normal(size=(len(X_val), extra))])
    full = DecisionTreeClassifier(random_state=0).fit(X_more, y)
    small = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_more, y)
    print(f"{extra:9d}        {full.get_n_leaves():10d}, {full.score(X_val_more, y_val):.4f} | {small.get_n_leaves():14d}, {small.score(X_val_more, y_val):.4f}")
```

<details><summary>Check after you try</summary>

The full tree loses a little: **0.8824** with no extra column, **0.8588** with 30 and **0.8353** with 100. The depth-3 tree stays at **0.8824** or **0.8706**. The effect is real but small (2 to 4 rows of 85, and the numbers move with the random columns you draw) because this data has a few very strong columns, and the tree uses them first. The random columns win only deep in the tree, where few rows are left. Expect a bigger damage on a harder, noisier problem.
</details>

---

## Lesson 5 — Cost-complexity pruning (breast cancer)
**Predict:** how many leaves will the tree with the best CV alpha have: close to 17 (the full tree) or much smaller?

```python
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from tree_tools import cancer_split

X, y, X_val, y_val = cancer_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
alphas = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X, y).ccp_alphas[:-1]
means = [cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=0), X, y, cv=cv).mean() for a in alphas]
best = int(np.argmax(means))
print(f"{len(alphas)} alphas on the path")
print("alpha     leaves  train   CV      validation")
for i in sorted({0, 3, best, len(alphas) - 1}):
    tree = DecisionTreeClassifier(ccp_alpha=alphas[i], random_state=0).fit(X, y)
    note = "  <- best CV" if i == best else ""
    print(f"{alphas[i]:.6f}  {tree.get_n_leaves():5d}  {tree.score(X, y):.4f}  {means[i]:.4f}  {tree.score(X_val, y_val):.4f}{note}")
```

<details><summary>Check after you try</summary>

Much smaller: the best alpha (**0.00848**) leaves a tree of **4 leaves**, with CV **0.9472**, against **0.9446** for the full tree with 17 leaves. That is a tie in CV (0.26 points), but the pruned tree is **4 times smaller** and easier to read. The validation score is 0.8824 for both. On clean data, pruning mostly gives you a simpler tree, not a more accurate one. Compare with the spam data, where pruning also gained accuracy.
</details>

---

## Final task — advise a team
A team trained a tree on 3,000 rows. It gets 100% on the training rows and 78% on new rows. They ask: "Should we get more data, or make the tree smaller?"

Write 4 sentences:
1. What is the problem called, and how do you know?
2. Name two ways to make the tree smaller, and say when each is best.
3. How do you choose the size, without using the test rows?
4. What would you check if the score on new rows stays low after pruning?

Put your answer in [results_log.md](results_log.md).
