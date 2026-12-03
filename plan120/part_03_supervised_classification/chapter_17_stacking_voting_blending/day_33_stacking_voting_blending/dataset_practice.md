# Day 33 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The code imports [ens_tools.py](ens_tools.py).

| Data | One row is... | From |
|---|---|---|
| independent and linked voters (lesson 1) | one made-up example | **a simulation made for practice**, fixed seed |
| `datasets/spambase.csv` (lessons 2, 3, 4 and 6) | one e-mail | UCI Spambase, CC BY 4.0; 391 duplicate rows removed; Day 1 split (2,947 training and 631 validation rows). Spam = 1 is the positive class |
| breast cancer (lesson 5) | one tumour sample | built into scikit-learn (UCI, CC BY 4.0); Day 1 split (398 training rows). **1 = malignant** is the positive class (in scikit-learn, 0 means malignant, so we turn the labels round) |

The **test rows are not used** in any lesson.

---

## Lesson 1 — Voters whose mistakes are linked
**Predict:** three voters are each right 70% of the time. In section 1 the majority was right 78.4% of the time **if the errors were independent**. We now make the errors **linked**: each example has a hidden "difficulty" that all three voters share, and each voter adds its own noise. Will the majority be right less than 78.4% when the voters share more?

```python
import numpy as np
from scipy.stats import norm

rng = np.random.default_rng(0)
n = 200_000
cut = norm.ppf(0.7)                                         # a voter is right when its score is below this cut: 70% of the time
print("shared share | error correlation | one voter right | majority of 3 right")
for shared in (0.0, 0.3, 0.6, 0.9):
    difficulty = rng.normal(size=n)                          # the same for the three voters (made up)
    scores = np.sqrt(shared) * difficulty[:, None] + np.sqrt(1 - shared) * rng.normal(size=(n, 3))
    right = scores < cut                                     # one column for each voter
    correlation = np.corrcoef(~right[:, 0], ~right[:, 1])[0, 1]
    print(f"{shared:12.1f} | {correlation:17.2f} | {right.mean():15.3f} | {(right.sum(axis=1) >= 2).mean():.3f}")
```

<details><summary>Check after you try</summary>

**Yes, less.** With no shared difficulty the error correlation is 0.00 and the majority of three is right **0.784** of the time (the formula of section 1). When the voters share more, the correlation grows (0.18, 0.40, 0.70) and the majority falls to 0.749, 0.722 and 0.706. Each voter stays right about 70% of the time (0.699 to 0.702). So with a strong link (0.70) the vote is only 0.6 points better than one voter. The error correlation of the real spam models was 0.61 to 0.78 (section 3): they sit in the last rows of this table, where voting gives little.
</details>

---

## Lesson 2 — Weights in a soft vote
**Predict:** the soft vote of SVM, extra trees and LightGBM gave 0.9540 on the validation rows with equal weights. Extra trees has the worst probabilities (log loss 0.2471 in CV). If we give it a small weight, will the validation log loss get better?

```python
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import log_loss
from ens_tools import base_models, spam_split

X, y, X_val, y_val, _ = spam_split()
print("weights (svm, extra trees, lightgbm)   validation accuracy   log loss")
for weights in ([1, 1, 1], [1, 0.5, 1], [1, 0.25, 1], [1, 0, 1], [1, 2, 1]):
    vote = VotingClassifier(base_models(), voting="soft", weights=weights).fit(X, y)
    p = vote.predict_proba(X_val)[:, 1]
    print(f"{str(weights):38s} {((p > 0.5) == y_val).mean():.4f}               {log_loss(y_val, p):.4f}")
```

<details><summary>Check after you try</summary>

Slightly, but not by much. The log loss is 0.1329 with equal weights, 0.1300 with weight 0.5 for extra trees and **0.1290** with weight 0.25, then 0.1333 with weight 0 (extra trees removed) and 0.1381 with weight 2. So a small weight for the model with the worst probabilities helps a little, and a big one hurts. The validation accuracy moves between 0.9525 and 0.9556, which is 2 rows of 631: no meaning. The weights were looked at on the validation rows here, to show the idea. In a project you choose weights with CV or a hold-out part (section 5), not with the rows that you use to report the score.
</details>

---

## Lesson 3 — A stronger meta-learner, or the original columns
**Predict:** in stacking the meta-learner is a logistic regression with 3 inputs. Will a **gradient boosting** meta-learner do better? Will `passthrough=True` (the meta-learner also sees the 57 original columns) help? Compare the 5-fold CV accuracy and the log loss.

```python
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate
from ens_tools import base_models, folds, spam_split

X, y, X_val, y_val, _ = spam_split()
options = [("logistic meta-learner", dict(final_estimator=LogisticRegression())),
           ("gradient boosting meta-learner", dict(final_estimator=GradientBoostingClassifier(random_state=0))),
           ("logistic + the original columns (passthrough)", dict(final_estimator=LogisticRegression(max_iter=5000), passthrough=True))]
print("meta-learner                                    CV accuracy       CV log loss")
for name, extra in options:
    stack = StackingClassifier(base_models(), cv=folds(), stack_method="predict_proba", **extra)
    r = cross_validate(stack, X, y, cv=folds(), scoring=["accuracy", "neg_log_loss"])
    print(f"{name:46s} {r['test_accuracy'].mean():.4f} ± {r['test_accuracy'].std():.4f}   {-r['test_neg_log_loss'].mean():.4f}")
```

<details><summary>Check after you try</summary>

**No.** The logistic meta-learner is best: CV accuracy 0.9488 and log loss 0.1502. The gradient boosting meta-learner is worse (0.9450 and 0.1621), and passthrough does not help either (0.9467 and 0.1531). The meta-learner has only 2,947 rows and 3 informative columns to learn from, so a flexible model has nothing to gain and can only overfit. The spread between folds is 0.009 to 0.014, so the differences in accuracy are noise, but the log loss (a more sensitive number) goes the same way. Keep the meta-learner simple.
</details>

---

## Lesson 4 — An ensemble of near copies
**Predict:** we vote three logistic regressions with `C` = 0.1, 1 and 10. They are three different settings of the same model. Will the vote be better than the best of the three? What will the error correlation be?

```python
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, cross_validate
from ens_tools import folds, scaled, spam_split

X, y, _, _, _ = spam_split()
members = [(f"C={c}", scaled(LogisticRegression(C=c, max_iter=5000))) for c in (0.1, 1, 10)]
wrong = {}
for name, model in members:
    score = cross_validate(model, X, y, cv=folds(), scoring="accuracy")["test_score"].mean()
    wrong[name] = cross_val_predict(model, X, y, cv=folds()) != y
    print(f"{name:7s} CV accuracy {score:.4f}")
print(f"error correlation C=0.1 / C=10: {np.corrcoef(wrong['C=0.1'], wrong['C=10'])[0, 1]:.2f}, C=1 / C=10: {np.corrcoef(wrong['C=1'], wrong['C=10'])[0, 1]:.2f}")
vote = cross_validate(VotingClassifier(members, voting="soft"), X, y, cv=folds(), scoring="accuracy")["test_score"].mean()
print(f"soft vote of the three: CV accuracy {vote:.4f}")
```

<details><summary>Check after you try</summary>

The vote is **not better in a way that matters**: 0.9365 against 0.9359 for the best of the three (`C = 1`), which is 2 rows of 2,947. The error correlation is **0.89** between `C = 0.1` and `C = 10`, and **0.97** between `C = 1` and `C = 10`: the three models are nearly copies. An ensemble of the same model with other settings is a waste. Use members of different families.
</details>

---

## Lesson 5 — The same benchmark on the breast-cancer data
**Predict:** on spam, the top group was forests, boosting and the ensembles, and one tree was far behind. On the breast-cancer data (398 training rows, 30 measurements) will the order be the same? Which family will lead?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from ens_tools import benchmark_models, score_model, split_rows

data = load_breast_cancer()
print("scikit-learn: 0 =", data.target_names[0], "| 1 =", data.target_names[1])
y_all = (data.target == 0).astype(int)                  # 1 = malignant, the positive class
train, _, _ = split_rows(len(y_all))
X, y = data.data[train], y_all[train]
print(f"{len(y)} training rows, {y.mean():.1%} malignant")
scores = {}
for name, day, model in benchmark_models():
    if name.startswith("QDA") or name.startswith("always"):
        continue
    scores[name] = score_model(model, X, y)["test_accuracy"]
for name in sorted(scores, key=lambda n: -scores[n].mean()):
    print(f"{name:42s} {scores[name].mean():.4f} ± {scores[name].std():.4f}")
```

<details><summary>Check after you try</summary>

The picture is **similar, not the same**. The top of the table is again the ensembles (hard voting 0.9799, stacking 0.9774, soft voting 0.9749), but the next ones are LightGBM (0.9724) and **logistic regression (0.9723)**, which is far above its place on the spam table. The single decision tree (0.9421) and naive Bayes (0.9422) are last, as before. The differences between the top 15 models are 0.02 or less, and the spread between folds is 0.014 to 0.030, so most of the order is noise. A simple model with 398 rows and 30 smooth measurements is hard to beat. This is the "no free lunch" of Day 26: **a ranking from one dataset is only a hint**.
</details>

---

## Lesson 6 — How noisy are blending weights?
**Predict:** we blend extra trees and LightGBM, and choose the weight with the lowest log loss on a hold-out part B of the training rows. We repeat this with 10 different random splits. Will the chosen weight be the same each time when part B is 30% of the rows? And when it is only 5%?

```python
import numpy as np
from sklearn.base import clone
from sklearn.metrics import log_loss
from ens_tools import base_models, spam_split

X, y, _, _, _ = spam_split()
extra, lightgbm = base_models()[1][1], base_models()[2][1]
grid = np.linspace(0, 1, 11)
print("part B share | best weight of extra trees in 10 repeats | mean, standard deviation")
for share in (0.30, 0.05):
    weights = []
    for seed in range(10):
        order = np.random.default_rng(seed).permutation(len(y))
        cut = int((1 - share) * len(y))
        a, b = order[:cut], order[cut:]
        p_extra = clone(extra).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        p_light = clone(lightgbm).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        losses = [log_loss(y[b], w * p_extra + (1 - w) * p_light) for w in grid]
        weights.append(round(float(grid[int(np.argmin(losses))]), 1))
    print(f"{share:12.0%} | {weights} | {np.mean(weights):.2f}, {np.std(weights):.2f}")
```

<details><summary>Check after you try</summary>

**No.** With part B at 30% of the rows (884 rows) the best weight of extra trees was between 0.1 and 0.4 (mean 0.26, standard deviation 0.09). With part B at 5% (148 rows) it was between 0.0 and 0.6 (mean 0.29, standard deviation 0.20): more than twice as noisy. The mean is almost the same, but one split can send you to 0.0 or 0.6. This is the price of blending (section 5): a small hold-out part gives noisy weights. Stacking with out-of-fold predictions uses all rows for the weights.
</details>

---

## Final task — a benchmark report
Your manager gives you a new table with 30,000 rows, 40 numeric columns and a yes/no target (about 8% yes). She wants "the best model, and proof".

Write 4 sentences:
1. Which steps do you do before the first model (split, positive class, metric, baseline)?
2. Which 6 to 8 models do you put in the benchmark, and why these?
3. How do you decide between models that are within noise, and what do you write down in advance?
4. What do you give the manager besides the table (the API, the test, and one limit of the data)?

Put your answer in [results_log.md](results_log.md).
