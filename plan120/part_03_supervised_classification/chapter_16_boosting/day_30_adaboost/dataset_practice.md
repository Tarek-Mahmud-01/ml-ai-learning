# Day 30 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The test rows are **not used**.

| Dataset | One row is... | From |
|---|---|---|
| breast cancer | one tumour sample, 30 measurements. **1 = malignant** is the positive class (we turn the scikit-learn labels around) | built into scikit-learn (`load_breast_cancer`), UCI, CC BY 4.0. Day 1 split: 398 training rows, 85 validation rows |
| `spambase.csv` | one e-mail (positive = spam) | UCI, CC BY 4.0. Same file as Day 26. Day 1 split: 2,947 training rows, 631 validation rows |
| eight points on a line (lesson 1) | — | **made up for practice** |

---

## Lesson 1 — Four rounds on eight points (made up)
**Predict:** the points are x = 1 to 8 and the classes `+ + − − + + − +`. The last point (x = 8) is **odd**: it is `+`, but its neighbour x = 7 is `−`. What will happen to the weight of x = 8 over the rounds? Will the model get x = 8 right after four rounds?

```python
import numpy as np
from boost_tools import adaboost_fit, adaboost_predict

x = np.arange(1, 9, dtype=float).reshape(-1, 1)             # eight made-up points
y = np.array([1, 1, -1, -1, 1, 1, -1, 1])
model, history, final = adaboost_fit(x, y, 4, record_weights=True)
for t, ((column, cut, polarity, alpha), w) in enumerate(zip(model, history), start=1):
    pred = np.where(x[:, 0] > cut, polarity, -polarity)
    print(f"round {t}: says {polarity:+d} when x > {cut}, eps {w[pred != y].sum():.4f}, alpha {alpha:.4f}, wrong rows x = {x[pred != y, 0].astype(int).tolist()}")
    print(f"   weights used: {w.round(3).tolist()}")
    print(f"   classes after {t} round(s): {adaboost_predict(model[:t], x).tolist()}")
print("truth:", y.tolist())
```

<details><summary>Check after you try</summary>

The weight of x = 8 is **0.125** in round 1. It falls to **0.100** (round 2) because the stump of round 1 was right for it. Then it is wrong in rounds 2 and 3, and it jumps to **0.167** (round 3) and **0.269** (round 4). After four rounds, the classes are `+ + − − + + − −`: **seven points are right and x = 8 is still wrong**. The model keeps the odd point wrong and does **not** bend to fit it, because a stump cannot make a cut that isolates one point at the edge without breaking the others. With more rounds, or with deeper trees, it could. This is the way an outlier or a wrong label pulls AdaBoost: first its weight grows, then the model starts to bend.
</details>

---

## Lesson 2 — My AdaBoost against scikit-learn (breast cancer)
**Predict:** will the two give the same training accuracy after 1 round? After 400 rounds?

```python
import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from boost_tools import adaboost_fit, adaboost_predict, cancer_split, to_signed

X, y01, X_val, yv01, names = cancer_split()
y, y_val = to_signed(y01), to_signed(yv01)
print(f"{len(y)} training rows, {len(y_val)} validation rows, 1 = malignant")
print("rounds | mine: train, validation | scikit-learn: train, validation")
for rounds in [1, 5, 20, 100, 400]:
    mine = adaboost_fit(X, y, rounds)
    theirs = AdaBoostClassifier(n_estimators=rounds, random_state=0).fit(X, y01)
    print(f"{rounds:6d} | {(adaboost_predict(mine, X) == y).mean():.4f}, {(adaboost_predict(mine, X_val) == y_val).mean():.4f} | {theirs.score(X, y01):.4f}, {theirs.score(X_val, yv01):.4f}")
```

<details><summary>Check after you try</summary>

After **1 round** the two are **identical** (0.9322 training, 0.8471 validation): both choose the same first stump. After 5 rounds they differ a little (0.9623 and 0.9673 on the training rows; 0.9294 and 0.9059 on the validation rows, which is 2 rows), because scikit-learn chooses its stump by the Gini score and not by the weighted error. After **20 rounds** both reach a training accuracy of **1.0000**, and the two validation scores are equal at 100 rounds (0.9529) and one row apart at 400 rounds (0.9647 against 0.9529). With 85 validation rows, one row is 1.2 points.
</details>

---

## Lesson 3 — How many rounds? (`staged_score`)
**Predict:** the training accuracy reaches 1.0. Does the validation accuracy fall after that, like the validation curve of a tree that overfits?

```python
import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from boost_tools import cancer_split

X, y, X_val, y_val, names = cancer_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
model = AdaBoostClassifier(n_estimators=300, random_state=0).fit(X, y)
train = list(model.staged_score(X, y))
valid = list(model.staged_score(X_val, y_val))
for r in [1, 2, 5, 10, 25, 50, 100, 200, 300]:
    print(f"{r:4d} rounds: train {train[r - 1]:.4f} | validation {valid[r - 1]:.4f}")
print("best validation:", round(max(valid), 4), "first reached at round", int(np.argmax(valid)) + 1, "(of 300)")
for r in [25, 100, 300]:
    print(r, "rounds CV", cross_val_score(AdaBoostClassifier(n_estimators=r, random_state=0), X, y, cv=cv).mean().round(4))
```

<details><summary>Check after you try</summary>

**No, it does not fall.** The training accuracy is **1.0000** from round 25, and the validation accuracy stays at **0.9529** from round 25 to round 300 (81 of 85 rows). AdaBoost on clean data often keeps the test score flat after the training error is 0: the weights keep growing on the hard rows, and the **margins** (the size of the weighted vote) keep growing. The best validation score (0.9647) is at round 16, but this is a gap of one row, so **do not** choose the number of rounds by it. CV is steadier: **0.9547** at 25 rounds, **0.9672** at 100 and 300. A flat curve like this means that you can use 100 rounds and save the time. With noisy labels it is different (lesson 4).
</details>

---

## Lesson 4 — Noisy labels (breast cancer)
**Predict:** we flip 15% and 30% of the **training** labels (made-up noise), and test on **clean** validation rows. Which model loses most: AdaBoost with stumps, AdaBoost with depth-3 trees, a forest or one tree?

```python
import numpy as np
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from boost_tools import cancer_split

X, y, X_val, y_val, names = cancer_split()
print("flipped | AdaBoost stumps | AdaBoost depth 3 | forest | one tree   (validation accuracy, clean labels)")
for share in [0.0, 0.15, 0.30]:
    flip = np.random.default_rng(0).random(len(y)) < share
    noisy = np.where(flip, 1 - y, y)
    scores = [AdaBoostClassifier(n_estimators=200, random_state=0).fit(X, noisy).score(X_val, y_val),
              AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=200, random_state=0).fit(X, noisy).score(X_val, y_val),
              RandomForestClassifier(200, random_state=0, n_jobs=-1).fit(X, noisy).score(X_val, y_val),
              DecisionTreeClassifier(random_state=0).fit(X, noisy).score(X_val, y_val)]
    print(f"{share:6.0%}  {flip.sum():3d} rows | " + " | ".join(f"{s:.4f}" for s in scores))
```

<details><summary>Check after you try</summary>

At **30% noise** the **forest** is the most robust (0.9059, a loss of 3.5 points). The two AdaBoosts fall to **0.8118** (stumps) and **0.8000** (depth 3): a loss of **14 and 16 points**. One tree falls to 0.7059. At 15% noise: stumps 0.9059, depth 3 0.9294, forest 0.9412, tree 0.7765. So here **both AdaBoosts are less robust than the forest**, as the usual story says. In the spam data (lesson section 6) the stumps resisted better. With only 398 rows, even stumps follow the noise when 30% of the labels are wrong. The robust choice is **bagging** or a **smaller learning rate with early stopping**, or cleaning the labels. 85 validation rows: one row is 1.2 points.
</details>

---

## Lesson 5 — How deep should the base tree be? (spam)
**Predict:** AdaBoost with 100 rounds. Is a deeper base tree always better?

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from boost_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("depth of the base tree | CV accuracy with 100 rounds | validation")
for depth in [1, 2, 3, 5]:
    model = AdaBoostClassifier(DecisionTreeClassifier(max_depth=depth), n_estimators=100, random_state=0)
    folds = cross_val_score(model, X, y, cv=cv, n_jobs=-1)
    print(f"{depth:22d} | {folds.mean():.4f} ± {folds.std():.4f} | {model.fit(X, y).score(X_val, y_val):.4f}")
```

<details><summary>Check after you try</summary>

**No.** The CV accuracy rises from **0.9294** (stumps) to **0.9382** (depth 2) and **0.9403** (depth 3), and then it does **not** rise any more: **0.9372** at depth 5. The gain from depth 1 to 2 and 3 is about 1 point, with a standard deviation of 1.2 points over the folds, so the differences between depth 2, 3 and 5 are inside the noise. A shallow tree (depth 2 or 3) is the usual best choice for a weak learner: each tree is simple, but not as poor as a stump. A depth-5 tree is a stronger learner and starts to leave the idea of "weak". (The validation scores 0.946 to 0.951 cannot separate them.)
</details>

---

## Final task — report to a manager
A manager says: **"We have a random forest with 94% accuracy. A colleague says that AdaBoost is 'the same, only newer'. Should we switch?"**

Write 4 sentences:
1. How is AdaBoost different from a random forest in how the models are trained?
2. Which one reduces variance and which reduces bias?
3. What would you check first about our labels before you try AdaBoost? Why?
4. How would you compare the two fairly?

Put your answer in [results_log.md](results_log.md).
