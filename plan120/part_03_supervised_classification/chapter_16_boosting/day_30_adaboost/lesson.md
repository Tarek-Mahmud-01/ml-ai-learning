# Day 30 — AdaBoost: learn from the mistakes of the last model

[← Day page](README.md)

On Day 29 the trees were trained **side by side**, and they voted. Today the models are trained **one after another**. Each new model pays more attention to the rows that the last models got **wrong**. This idea is called **boosting**, and AdaBoost is the first and simplest boosting method.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. The AdaBoost code of section 4 is saved in [boost_tools.py](boost_tools.py), with the data split.

**The data** is the spam table of Days 26, 28 and 29 (**spam = 1 is the positive class**): 2,947 training rows and 631 validation rows after the 391 exact duplicates are removed, with the Day 1 split (seed 42). We choose with **5-fold stratified CV on the training rows**. The test rows are **not used** today. Section 5 uses the breast-cancer data of scikit-learn (**1 = malignant**).

---

## 1. The idea: many weak learners, each one after the last

**A story.** A student does a practice test. She marks the questions she got wrong. For the next test she spends **more time on those**. After each test she looks again at what is still wrong. After ten tests, she knows the hard questions very well. Boosting trains a model like this.

**Definitions.**
- A **weak learner** is a model that is only a **little better than guessing**. Here it is a **decision stump**: a tree with **one question** (Day 27), such as "`char_freq_dollar` > 0.0445?".
- **Boosting** trains weak learners **in order**. Each one is trained on the same rows, but the rows have **weights**: rows that the earlier models got wrong have **bigger** weights. The final answer is a **weighted vote** of all the learners.
- **AdaBoost** (adaptive boosting, Freund and Schapire, 1995) is the first practical boosting method. "Adaptive" means that it adapts the row weights to the mistakes.

A stump is a very **weak** model: it has high **bias** (it can only draw one straight cut) and low variance. Boosting fights the **bias**. This is the opposite of bagging (Day 29), which fights **variance** with deep trees.

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from boost_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print(f"{len(y)} training rows, {len(y_val)} validation rows, {X.shape[1]} columns; spam is {y.mean():.1%} of the training rows")
for name, model in [("always 'not spam'", None), ("one stump", DecisionTreeClassifier(max_depth=1)),
                    ("AdaBoost, 200 stumps", AdaBoostClassifier(n_estimators=200, random_state=0))]:
    if model is None:
        print(f"{name:21s} accuracy {1 - y.mean():.4f} on the training rows")
        continue
    folds = cross_val_score(model, X, y, cv=cv)
    print(f"{name:21s} CV {folds.mean():.4f} ± {folds.std():.4f} | validation {model.fit(X, y).score(X_val, y_val):.4f}")
```
```output
2947 training rows, 631 validation rows, 57 columns; spam is 40.0% of the training rows
always 'not spam'     accuracy 0.5996 on the training rows
one stump             CV 0.7899 ± 0.0180 | validation 0.7845
AdaBoost, 200 stumps  CV 0.9328 ± 0.0122 | validation 0.9540
```

A single stump is weak: 0.79, against 0.60 for "always not spam". **200 stumps**, each one trained on re-weighted rows, reach **0.93** in CV. The rest of the day shows how.

| | **Bagging** (Day 29) | **Boosting** (today) |
|---|---|---|
| order | the trees are independent: **parallel** | each model depends on the last ones: **sequential** |
| rows | a random bootstrap sample for each tree | **all** rows, with **weights** that change |
| base model | deep tree: low bias, high variance | stump: high bias, low variance |
| what it reduces | **variance** | **bias** (and some variance) |
| final answer | equal vote | **weighted** vote |

**Quick check:** why would boosting 200 *deep* trees be a different (and riskier) idea than boosting 200 stumps?

**Interview answer:**
> "Boosting trains weak learners one after another. Each one is trained on re-weighted rows, so the rows that were wrong get more attention, and the final answer is a weighted vote. It reduces bias, and bagging reduces variance."

---

## 2. The algorithm and its equations

We write the two classes as **−1** and **+1** (spam is +1). There are `n` rows. The weight of row `i` in round `t` is `wᵢ`, and the weights add up to 1.

| Symbol | Meaning |
|---|---|
| `hₜ(x)` | the stump of round `t`: its answer is −1 or +1 |
| `εₜ = Σ wᵢ · 1[hₜ(xᵢ) ≠ yᵢ]` | its **weighted error**: the total weight of the rows it gets wrong (`1[...]` is 1 when true, 0 when false) |
| `αₜ = ½ ln((1 − εₜ) ÷ εₜ)` | its **vote**: how much we trust it |
| `wᵢ ← wᵢ · exp(−αₜ · yᵢ · hₜ(xᵢ))`, then divide by the sum | the **new weights** |
| `H(x) = sign(Σ αₜ · hₜ(x))` | the **final answer** |

| Step | What happens | Who | How |
|---|---|---|---|
| 1 | all rows start with the same weight `1/n` | your code | `np.full(n, 1/n)` |
| 2 | find the stump with the smallest **weighted** error `εₜ` | your code | the best of all columns and cuts |
| 3 | compute its vote `αₜ` | your code | the formula above |
| 4 | **raise** the weights of the wrong rows, **lower** the others, then rescale to sum 1 | your code | the update rule |
| 5 | repeat steps 2 to 4 for `T` rounds | your code | a loop |
| 6 | the answer is the **sign of the weighted vote** | your code | `np.sign(Σ α h)` |

**Why is the update right?** `yᵢ · hₜ(xᵢ)` is **+1** when the stump is right and **−1** when it is wrong. So `exp(−α · (+1)) = e^(−α)` is **smaller than 1** (the weight goes **down**), and `exp(−α · (−1)) = e^(α)` is **bigger than 1** (the weight goes **up**).

### By hand: ten points, three rounds
Ten made-up points on a line: x = 1 to 10, and the classes `+ + + − − − + + + −`. No single stump can be right for all of them. Start: every weight is **0.1**.

**Round 1.** The best stump says **+1 when x ≤ 3.5, else −1**. It is wrong for x = 7, 8, 9: `ε₁ = 0.1 + 0.1 + 0.1 = 0.3`.
```text
α₁ = ½ ln(0.7 ÷ 0.3) = ½ × 0.8473 = 0.4236
wrong rows: 0.1 × e^(+0.4236) = 0.1 × 1.5275 = 0.15275      right rows: 0.1 × e^(−0.4236) = 0.1 × 0.6547 = 0.06547
sum = 3 × 0.15275 + 7 × 0.06547 = 0.4583 + 0.4583 = 0.9165      divide by it:
wrong rows: 0.1667       right rows: 0.0714
```
**Round 2.** The weights are 0.0714 (x = 1 to 6 and 10) and 0.1667 (x = 7, 8, 9). The best stump says **+1 when x ≤ 9.5, else −1**. It is wrong for x = 4, 5, 6: `ε₂ = 3 × 0.0714 = 0.2143`, `α₂ = ½ ln(0.7857 ÷ 0.2143) = 0.6496`. After the update, x = 4, 5, 6 have weight **0.1667**, x = 7, 8, 9 have **0.1061**, and the rest **0.0455**.

**Round 3.** The best stump says **+1 when x > 6.5, else −1**. It is wrong for x = 1, 2, 3 and 10: `ε₃ = 4 × 0.0455 = 0.1818`, `α₃ = ½ ln(0.8182 ÷ 0.1818) = 0.7520`.

**The final answer** is `H(x) = sign(0.4236 h₁ + 0.6496 h₂ + 0.7520 h₃)`:

| x | h₁ | h₂ | h₃ | 0.4236 h₁ + 0.6496 h₂ + 0.7520 h₃ | H | true |
|---|---|---|---|---|---|---|
| 1 | +1 | +1 | −1 | 0.4236 + 0.6496 − 0.7520 = **+0.3212** | + | + |
| 4 | −1 | +1 | −1 | −0.4236 + 0.6496 − 0.7520 = **−0.5260** | − | − |
| 7 | −1 | +1 | +1 | −0.4236 + 0.6496 + 0.7520 = **+0.9780** | + | + |
| 10 | −1 | −1 | +1 | −0.4236 − 0.6496 + 0.7520 = **−0.3212** | − | − |

(x = 2, 3 are like x = 1; x = 5, 6 like x = 4; x = 8, 9 like x = 7. The program of section 4 prints 0.3213 and −0.3213 for x = 1 and x = 10, because it keeps more decimals than the four we use by hand.) **All ten points are right**, but each stump was wrong for three or four of them. Three weak learners together made a strong one.

**Look at the weights after round 1:** the wrong rows have a **total weight of 3 × 0.1667 = 0.5**. This is not luck, and section 3 shows why.

**Quick check:** after a round with `ε = 0.2`, what is `α`? Do the wrong rows go up or down?

**Interview answer:**
> "AdaBoost starts with equal row weights. In each round it fits a stump on the weighted rows, computes its weighted error, gives it a vote of half the log of the odds of being right, and multiplies the weight of each row by e to the minus alpha y h: wrong rows go up, right rows go down. The answer is the sign of the weighted vote."

---

## 3. New maths: where does α come from?

We want the best vote `α` for a stump `h`. We choose the one that makes the **exponential loss** smallest: `Σ wᵢ · exp(−α · yᵢ · hᵢ)`. The rows that `h` gets right have `y·h = +1`, and they have a total weight of `1 − ε`. The wrong rows have `y·h = −1` and a total weight of `ε`. So the loss is:

```text
L(α) = (1 − ε) · e^(−α) + ε · e^(α)
slope: dL/dα = −(1 − ε) · e^(−α) + ε · e^(α) = 0     →     e^(2α) = (1 − ε) ÷ ε     →     α = ½ · ln((1 − ε) ÷ ε)
```
At this α the loss is `Z = 2 · √(ε · (1 − ε))`. For `ε = 0.3`: `Z = 2 × √0.21 = 0.9165`: this is exactly the number we divided by in round 1. **Four facts follow.**

| ε | α | What it says |
|---|---|---|
| 0.1 | **+1.099** | very good stump: a big vote |
| 0.3 | **+0.424** | a modest vote |
| 0.5 | **0** | no better than a coin: **no vote** |
| 0.7 | **−0.424** | worse than a coin: its vote is **turned around** |

1. **A stump with `ε = 0.5` gets no vote.** A stump with `ε > 0.5` is useful too: a negative `α` flips it.
2. **After the update, the wrong rows hold exactly half of the weight.** Their share is `ε·e^α ÷ Z = ε·√((1−ε)/ε) ÷ (2√(ε(1−ε))) = ½`. So **the stump we just used has a weighted error of 0.5 on the new weights**. It cannot be chosen again: the next stump must ask a **different** question. This is how AdaBoost forces diversity.
3. **The training error falls fast.** The training error of `H` is at most `Z₁ × Z₂ × ... × Z_T`. Every `Z` is below 1 when `ε < 0.5`, so the bound falls like a product. For our ten points it is `0.9165 × 0.8207 × 0.7714 = 0.58` after three rounds (loose: the real error is 0).
4. **The deeper idea.** Each round adds one stump to the sum `F(x) = Σ αₜ hₜ(x)` so that the exponential loss `Σ exp(−y · F(x))` of the whole sum falls as much as possible. This step-by-step improvement of a sum of models is the bridge to gradient boosting (Day 31), which does the same with other losses.

**Quick check:** `ε = 0.25`. Compute α and Z.

**Interview answer:**
> "Alpha comes from minimising the exponential loss of the weighted stump. The loss is (1 − ε)e^(−α) + εe^(α), and setting its slope to zero gives α = ½ ln((1 − ε)/ε). A stump at 50% error gets no vote, and after the update the wrong rows hold exactly half of the weight, so the next stump has to be different."

---

## 4. AdaBoost from scratch, and the check against scikit-learn

The only hard part is step 2: **finding the best stump for the weighted rows, over all columns and all cuts**. We do it once for all cuts with cumulative sums, as on Day 28. For one column, sorted:

- the weight of the `+1` rows and of the `−1` rows **left** of each cut is a running sum (`np.cumsum`);
- a stump with polarity `+1` (it says +1 on the right of the cut) is wrong for the `+1` rows on the left and for the `−1` rows on the right: `error = left(+1) + [all(−1) − left(−1)]`;
- polarity `−1` is the opposite.

```python
import numpy as np


def fit_stump(X, y, w, order):
    """The stump (column, cut, polarity) with the smallest weighted error. y is -1 / +1, the weights add up to 1."""
    xs = np.take_along_axis(X, order, axis=0)                       # every column, sorted
    ys, ws = y[order], w[order]                                      # labels and weights in the same order
    left_pos = np.cumsum(ws * (ys == 1), axis=0)[:-1]                # weight of the +1 rows left of each cut
    left_neg = np.cumsum(ws * (ys == -1), axis=0)[:-1]
    all_pos, all_neg = (w * (y == 1)).sum(), (w * (y == -1)).sum()
    errors = {1: left_pos + (all_neg - left_neg),                    # polarity +1: left says -1, right says +1
              -1: left_neg + (all_pos - left_pos)}                   # polarity -1: the opposite
    best = None
    for polarity, err in errors.items():
        err = np.where(xs[1:] != xs[:-1], err, np.inf)               # a cut must fall between two different values
        i, j = np.unravel_index(np.argmin(err), err.shape)
        if best is None or err[i, j] < best[3] - 1e-12:
            best = (j, (xs[i, j] + xs[i + 1, j]) / 2, polarity, err[i, j])
    return best


def adaboost(X, y, rounds, show=False):
    w, order, model = np.full(len(y), 1 / len(y)), np.argsort(X, axis=0, kind="stable"), []
    for t in range(rounds):
        column, cut, polarity, eps = fit_stump(X, y, w, order)
        alpha = 0.5 * np.log((1 - eps) / eps)                        # the vote of this stump
        pred = np.where(X[:, column] > cut, polarity, -polarity)
        w = w * np.exp(-alpha * y * pred)                            # wrong rows up, right rows down
        w = w / w.sum()                                              # back to a total of 1
        model.append((column, cut, polarity, alpha))
        if show:
            print(f"round {t + 1}: cut {cut}, polarity {polarity:+d}, eps {eps:.4f}, alpha {alpha:.4f}, new weights {w.round(4).tolist()}")
    return model


def score(model, X):
    return sum(alpha * np.where(X[:, c] > cut, pol, -pol) for c, cut, pol, alpha in model)


x = np.arange(1, 11, dtype=float).reshape(-1, 1)                     # the ten made-up points
y_toy = np.array([1, 1, 1, -1, -1, -1, 1, 1, 1, -1])
toy = adaboost(x, y_toy, 3, show=True)
print("weighted vote of each x:", score(toy, x).round(4).tolist())
print("classes:", np.where(score(toy, x) >= 0, 1, -1).tolist(), "| truth:", y_toy.tolist())
```
```output
round 1: cut 3.5, polarity -1, eps 0.3000, alpha 0.4236, new weights [0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.0714, 0.1667, 0.1667, 0.1667, 0.0714]
round 2: cut 9.5, polarity -1, eps 0.2143, alpha 0.6496, new weights [0.0455, 0.0455, 0.0455, 0.1667, 0.1667, 0.1667, 0.1061, 0.1061, 0.1061, 0.0455]
round 3: cut 6.5, polarity +1, eps 0.1818, alpha 0.7520, new weights [0.125, 0.125, 0.125, 0.1019, 0.1019, 0.1019, 0.0648, 0.0648, 0.0648, 0.125]
weighted vote of each x: [0.3213, 0.3213, 0.3213, -0.526, -0.526, -0.526, 0.978, 0.978, 0.978, -0.3213]
classes: [1, 1, 1, -1, -1, -1, 1, 1, 1, -1] | truth: [1, 1, 1, -1, -1, -1, 1, 1, 1, -1]
```

The program gives the numbers of the hand calculation: the same cuts, the same `ε`, `α` and weights, and all ten classes right. (If `ε` is exactly 0, `α` would be infinite. The saved version in `boost_tools.py` keeps `ε` inside a tiny range.)

Now the spam rows. The saved code is the same, with a cut, an `order` computed once, and an option for the learning rate (section 7). We compare with `AdaBoostClassifier`. Its default is a stump, but its `α` is **twice ours** (`ln` instead of `½ ln`), and it picks the stump with the Gini score and not the weighted error. The vote of the two is the same, but the stumps can differ a little. (For `K` classes, scikit-learn uses the SAMME rule `α = ln((1 − ε)/ε) + ln(K − 1)`. For `K = 2` the last term is 0, so its `α` is `ln((1 − ε)/ε)`: twice ours.)

```python
import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from boost_tools import adaboost_fit, adaboost_predict, spam_split, to_signed

X, y01, X_val, yv01, names = spam_split()
y, y_val = to_signed(y01), to_signed(yv01)
print("rounds | mine: train, validation | scikit-learn: train, validation | same answer on validation")
for rounds in [1, 10, 50, 200, 500]:
    mine = adaboost_fit(X, y, rounds)
    theirs = AdaBoostClassifier(n_estimators=rounds, random_state=0).fit(X, y01)
    a, b = adaboost_predict(mine, X_val), to_signed(theirs.predict(X_val))
    print(f"{rounds:6d} | {(adaboost_predict(mine, X) == y).mean():.4f}, {(a == y_val).mean():.4f} | {theirs.score(X, y01):.4f}, {(b == y_val).mean():.4f} | {(a == b).mean():.4f}")
```
```output
rounds | mine: train, validation | scikit-learn: train, validation | same answer on validation
     1 | 0.7917, 0.7829 | 0.7910, 0.7845 | 0.9826
    10 | 0.9108, 0.9287 | 0.9046, 0.9128 | 0.9493
    50 | 0.9416, 0.9477 | 0.9328, 0.9414 | 0.9746
   200 | 0.9525, 0.9477 | 0.9413, 0.9540 | 0.9842
   500 | 0.9603, 0.9493 | 0.9481, 0.9540 | 0.9857
```

My AdaBoost and scikit-learn's are **within 1.6 points** on the validation rows for every number of rounds (the biggest gap is at 10 rounds), and they give the same answer for 95% to 99% of the rows. Both are at about 0.95 after 200 rounds. This is the "done when" of the map: the from-scratch accuracy is about equal to the library. (631 validation rows: one row is 0.16 points, so the gaps are a few rows.)

**Quick check:** the best stump of a round has `ε = 0.5` exactly. What is its vote? Why would AdaBoost stop here?

**Interview answer:**
> "I search all columns and all cuts for the stump with the smallest weighted error, using cumulative sums of the weights. Then I compute its vote, update the weights and repeat. My version matches scikit-learn, whose alpha is twice mine but has the same sign of the sum."

---

## 5. The sample weights, round by round

How do the weights move? We train on the breast-cancer rows (398 training rows, **1 = malignant**) with only two columns, so that we can **draw** them: `worst concave points` (up) and `mean texture` (right). The size of each dot is its weight in that round.

![The weights of the rows in rounds 1, 2, 5 and 25](plots/sample_weights.png)

- **Round 1:** all dots have the same size. The stump (the dashed line) cuts the table in two.
- **Round 2:** the rows on the wrong side of the first line are **bigger**. The new stump moves to a new place to catch them.
- **Round 5 and 25:** a few dots are **huge**: they sit among the other class. The stump gives them a lot of attention, and it is now only a **little** better than a coin for the whole table.

The same thing in numbers, for the spam rows (all 57 columns, 200 rounds, with the code of section 4). `n × max weight` says how many times bigger the biggest weight is than the start weight `1/n`.

```python
import numpy as np
from boost_tools import adaboost_fit, spam_split, to_signed

X, y01, X_val, yv01, names = spam_split()
y = to_signed(y01)
model, history, final = adaboost_fit(X, y, 200, record_weights=True)
print("round  eps (weighted error)  alpha  n x max weight  weight of the 5% heaviest rows")
for t in [1, 2, 5, 10, 50, 200]:
    alpha, w = model[t - 1][3], history[t - 1]                  # history[t - 1] = the weights used in round t
    print(f"{t:5d}  {1 / (1 + np.exp(2 * alpha)):20.3f}  {alpha:5.3f}  {len(y) * w.max():14.1f}  {np.sort(w)[::-1][:int(0.05 * len(y))].sum():30.3f}")
```
```output
round  eps (weighted error)  alpha  n x max weight  weight of the 5% heaviest rows
    1                 0.208  0.667             1.0                           0.050
    2                 0.246  0.560             2.4                           0.120
    5                 0.337  0.338            15.3                           0.319
   10                 0.392  0.220            43.3                           0.371
   50                 0.456  0.089            46.4                           0.392
  200                 0.476  0.047            41.2                           0.437
```

In round 1 the best stump is wrong for 20.8% of the rows. In later rounds the best stump has a weighted error of 0.25 (round 2), 0.34 (round 5), 0.39 (round 10), and at round 200 it is **0.476**: barely better than a coin, with a vote `α` of only 0.047. The heaviest 5% of the rows hold **44%** of the total weight, and the heaviest row weighs **41 times** its start weight. The later learners spend almost all their effort on the **hard rows**. This is the reason for the good result (hard rows get solved), and also the reason for the danger in section 6.

**Quick check:** in round 200 the weighted error is 0.476. Does a stump with ε = 0.476 still add something to the vote?

**Interview answer:**
> "After each round, the rows that were wrong carry more weight, so the next stump has to focus on them. Weighted errors move towards 0.5 and the heaviest few percent of rows hold a large part of the weight. AdaBoost spends its effort on the hard rows."

---

## 6. Noisy labels: the weak point

If some labels are **wrong**, the model can never get those rows right, so their weights grow and grow. We flip the label of 10% and 20% of the **training** rows (at random, made-up noise) and keep the validation rows clean. We compare AdaBoost with 200 stumps (my code), AdaBoost with 200 trees of depth 3, a random forest (Day 29) and one tree.

```python
import numpy as np
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from boost_tools import adaboost_fit, adaboost_predict, spam_split, to_signed

X, y01, X_val, yv01, names = spam_split()
y, y_val = to_signed(y01), to_signed(yv01)
print("flipped labels | validation accuracy: AdaBoost stumps, AdaBoost depth 3, forest, one tree | weight on the flipped rows (their share)")
for share in [0.0, 0.10, 0.20]:
    flip = np.random.default_rng(0).random(len(y)) < share
    noisy = np.where(flip, 1 - y01, y01)
    model, history, weights = adaboost_fit(X, to_signed(noisy), 200, record_weights=True)
    stumps = (adaboost_predict(model, X_val) == y_val).mean()
    deeper = AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=200, random_state=0).fit(X, noisy).score(X_val, yv01)
    forest = RandomForestClassifier(200, random_state=0, n_jobs=-1).fit(X, noisy).score(X_val, yv01)
    tree = DecisionTreeClassifier(random_state=0).fit(X, noisy).score(X_val, yv01)
    print(f"{share:13.0%} | {stumps:21.4f} {deeper:17.4f} {forest:7.4f} {tree:9.4f} | {weights[flip].sum():.3f} ({flip.mean():.3f})")
```
```output
flipped labels | validation accuracy: AdaBoost stumps, AdaBoost depth 3, forest, one tree | weight on the flipped rows (their share)
           0% |                0.9477            0.9509  0.9477    0.8954 | 0.000 (0.000)
          10% |                0.9398            0.9002  0.9208    0.8193 | 0.345 (0.106)
          20% |                0.9208            0.8986  0.9033    0.7417 | 0.405 (0.207)
```

- **The weights go to the wrong labels.** With 20% flipped rows, they hold **40.5%** of the total weight after 200 rounds (against their share of 20.7%). The learners try to fit labels that are wrong.
- **The deeper AdaBoost loses more than the stumps.** AdaBoost with depth-3 trees falls from **0.951** (clean) to about **0.90** at both 10% and 20% noise: it loses **5 points**. At 10% it ends **below** the random forest (0.900 against 0.921), and at 20% they are equal (0.899 against 0.903). One full tree loses much more (0.895 to 0.742).
- **On this table, stumps resist better than the usual story says.** AdaBoost with stumps loses only **2.7 points** (0.948 to 0.921) at 20%, less than the forest (4.4 points). A stump is too simple to **memorise** noisy rows. So "AdaBoost is sensitive to noisy labels and outliers" is true **when the base learner can fit them** (deep trees, many rounds). It is not a law: on the small breast-cancer table the stumps also fell a lot (`dataset_practice.md`, lesson 4). We used one random draw of the flipped labels and 631 validation rows, so treat gaps of 1 to 2 points as ties.

**Why outliers hurt:** a mislabeled row is wrong in almost every round, so its weight is multiplied by `e^α > 1` again and again, while the weight of the others falls. After 10 to 50 rounds, one row can weigh 40 times more than at the start (section 5), and the learners bend to fit it. Two cures: **early stopping** or a **smaller learning rate** (section 7), and **cleaning** the labels.

**Quick check:** why does a tree of depth 3 suffer more from noisy labels than a stump?

**Interview answer:**
> "AdaBoost keeps raising the weight of rows it gets wrong. A mislabeled row is wrong again and again, so it gets a huge weight and the learners bend to fit it. This hurts most when the base learner is flexible. Bagging averages equal-weight models, so it is more robust."

---

## 7. The learning rate and the number of rounds

**Shrinkage:** we can multiply every vote `αₜ` by a number `ν` between 0 and 1, the **learning rate**. A small `ν` takes **smaller steps**, so we need **more rounds**, but the result is often smoother and less sensitive to noise. In scikit-learn it is `learning_rate`. (The weight update uses the same shrunken `α`.)

The grid below shows the CV accuracy of AdaBoost with stumps, for three learning rates and three numbers of rounds (the stump search of scikit-learn, 5 folds):

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from boost_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
print("learning rate   50 rounds   200 rounds   500 rounds")
for nu in [1.0, 0.5, 0.1]:
    scores = [cross_val_score(AdaBoostClassifier(n_estimators=r, learning_rate=nu, random_state=0), X, y, cv=cv, n_jobs=-1).mean() for r in [50, 200, 500]]
    print(f"{nu:13.1f}   " + "   ".join(f"{s:9.4f}" for s in scores))
```
```output
learning rate   50 rounds   200 rounds   500 rounds
          1.0      0.9250      0.9328      0.9355
          0.5      0.9243      0.9332      0.9372
          0.1      0.9060      0.9236      0.9301
```

![Accuracy against the number of rounds, for my AdaBoost with stumps](plots/rounds_curve.png)

- The accuracy rises fast for the first 50 rounds and then **slowly**. There is **no sharp turn up of the error**, even after 500 rounds. (AdaBoost with stumps is known to overfit slowly. With noisy labels or deep trees, it overfits sooner, section 6.)
- `ν = 0.1` is **behind** after 500 rounds (0.9301 against 0.9355): it needs more rounds. `ν = 0.5` is a **tie** with `ν = 1` (0.9372 against 0.9355; one standard error is about 0.5 points). So **tuning the learning rate gains nothing here**, and we say so. The learning rate is much more important for gradient boosting (Day 31 and Day 32).

**Quick check:** with `ν = 0.1`, do you need more or fewer rounds than with `ν = 1`?

**Interview answer:**
> "The learning rate shrinks every learner's vote. A small rate takes smaller steps, so it needs more rounds, and it can be more robust. There is a trade-off between the learning rate and the number of rounds. I choose both with cross-validation."

---

## 8. The improve ladder: one stump → 50 → 200 → tuned

Every version is scored by 5-fold CV on the training rows (the choice rule) and once on the validation rows (the check). V4 changes the learning rate and the number of rounds. V5 changes the **base learner**: trees of depth 3.

```python
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from boost_tools import spam_split

X, y, X_val, y_val, names = spam_split()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
rows = [("V1 one stump", DecisionTreeClassifier(max_depth=1)),
        ("V2 AdaBoost, 50 stumps", AdaBoostClassifier(n_estimators=50, random_state=0)),
        ("V3 AdaBoost, 200 stumps", AdaBoostClassifier(n_estimators=200, random_state=0)),
        ("V4 500 stumps, learning rate 0.5", AdaBoostClassifier(n_estimators=500, learning_rate=0.5, random_state=0)),
        ("V5 500 depth-3 trees, rate 0.5", AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=500, learning_rate=0.5, random_state=0)),
        ("(Day 29) random forest, 200 trees", RandomForestClassifier(200, random_state=0, n_jobs=-1))]
print("version                              CV accuracy     validation")
for name, model in rows:
    folds = cross_val_score(model, X, y, cv=cv, n_jobs=-1)
    print(f"{name:35s} {folds.mean():.4f} ± {folds.std():.4f}   {model.fit(X, y).score(X_val, y_val):.4f}")
```
```output
version                              CV accuracy     validation
V1 one stump                        0.7899 ± 0.0180   0.7845
V2 AdaBoost, 50 stumps              0.9250 ± 0.0143   0.9414
V3 AdaBoost, 200 stumps             0.9328 ± 0.0122   0.9540
V4 500 stumps, learning rate 0.5    0.9372 ± 0.0138   0.9493
V5 500 depth-3 trees, rate 0.5      0.9457 ± 0.0101   0.9651
(Day 29) random forest, 200 trees   0.9426 ± 0.0108   0.9477
```

**Read it honestly.**
- **V1 to V3** is the big climb: 0.790 (one stump), 0.925 (50 rounds), 0.933 (200 rounds). Most of the gain comes in the first 50 rounds.
- **V4** gains 0.4 points in CV over V3 (0.9372 against 0.9328), which is **inside the noise**. Tuning the learning rate did not help much.
- **V5** (depth-3 trees) gives the best CV score of the table, **0.9457**, 1.3 points over V3. The better base learner helped more than the learning rate, as long as the labels are clean (section 6 shows the cost when they are not).
- **AdaBoost against the forest.** The random forest of Day 29 has a CV of 0.9426 and V5 has 0.9457: a **tie**. On the validation rows the forest has 0.9477 and the V5 has 0.9651, a gap of 11 rows that we do **not** trust as a ranking: we chose V5 as the best of a few tries, so its number is a little optimistic (Day 26).

**Quick check:** V5 has a better CV than V3, but section 6 warned about deep base learners. What would you check before you use V5 on a new data set?

**Interview answer:**
> "I climb a ladder: one stump, then 50 and 200 rounds, then the learning rate and the number of rounds, then a stronger base learner. I compare with CV and note which gains are inside the noise. On clean data deeper base trees helped most, but they are more sensitive to noisy labels."

---

## 9. Error analysis: which rows end up heavy?

We take my AdaBoost with 200 stumps and look at the weights at the end, on the training rows, and at the mistakes on the validation rows.

```python
import numpy as np
from sklearn.metrics import confusion_matrix
from boost_tools import adaboost_fit, adaboost_predict, spam_split, to_signed

X, y01, X_val, yv01, names = spam_split()
y, y_val = to_signed(y01), to_signed(yv01)
model, history, weights = adaboost_fit(X, y, 200, record_weights=True)
wrong_train = adaboost_predict(model, X) != y
top = np.argsort(-weights)[:int(0.05 * len(y))]
print(f"the 5% heaviest rows hold {weights[top].sum():.3f} of the weight; the model is wrong for {wrong_train[top].mean():.1%} of them and for {wrong_train.mean():.1%} of all rows")
print(f"spam share: {(y[top] == 1).mean():.1%} of the heavy rows, {(y == 1).mean():.1%} of all rows")
tn, fp, fn, tp = confusion_matrix(y_val, adaboost_predict(model, X_val)).ravel()
print(f"validation: real mail passed {tn}, false alarms {fp}, spam missed {fn}, spam caught {tp}   (Day 29, forest: 364, 11, 22, 234)")
counts = np.bincount([c for c, _, _, _ in model], minlength=len(names))
print("the columns used most often as a stump question:", [(names[j], int(counts[j])) for j in np.argsort(-counts)[:4]])
```
```output
the 5% heaviest rows hold 0.430 of the weight; the model is wrong for 95.2% of them and for 4.8% of all rows
spam share: 61.9% of the heavy rows, 40.0% of all rows
validation: real mail passed 365, false alarms 10, spam missed 23, spam caught 233   (Day 29, forest: 364, 11, 22, 234)
the columns used most often as a stump question: [('char_freq_dollar', 14), ('capital_run_length_total', 11), ('word_freq_over', 10), ('word_freq_free', 10)]
```

- The **heaviest 5% of the rows** hold 43% of the weight, and the model is **wrong for 95%** of them. These are the rows that look like the other class: spam mails that look normal (62% of the heavy rows are spam, against 40% of all rows). A row may also be mislabeled, which we cannot know here.
- On the validation rows, AdaBoost makes **10 false alarms and 23 missed spam**, almost the same as the forest of Day 29 (11 and 22).
- The stumps ask about many columns: the four most used columns share only 14, 11, 10 and 10 of the 200 questions. A boosted model spreads its questions, and it is not easy to read: **200 stumps are not an explanation**.

**Quick check:** the model is wrong for 95% of the heaviest rows. Is that a sign of a bug?

**Interview answer:**
> "At the end, the heaviest rows are the ones the model still gets wrong, so they are the hard or mislabeled rows. Looking at them is a good error analysis, and it can find label errors. They can also show that the ensemble is bending to noise."

---

## 10. Bagging or boosting? Libraries and summary

| | Bagging / random forest | AdaBoost |
|---|---|---|
| training | parallel, easy to speed up | sequential |
| goal | less variance | less bias |
| base learner | deep, unpruned tree | **weak** learner: stump or a shallow tree |
| noisy labels | robust | **sensitive**, most with flexible base learners |
| tuning | few settings, safe defaults | rounds, learning rate, depth: more care |
| accuracy on our spam | 0.9426 (CV) | 0.9328 (stumps) to 0.9457 (depth 3) |

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `AdaBoostClassifier` | AdaBoost for classes | a first boosting model, small data | `n_estimators` and `learning_rate` go together; default base is a stump |
| `estimator=DecisionTreeClassifier(max_depth=k)` | the base learner | a stump is too weak | deeper = more sensitive to noise |
| `sample_weight` in `fit` | the row weights | any weighted model, also by hand | the weights should add up to a fixed number |
| `estimator_weights_`, `estimator_errors_` | the votes `α` and errors `ε` of each round | to look inside | scikit-learn's `α` is twice the classic one |
| `staged_score`, `staged_predict` | the score after each round | a rounds curve, a choice of rounds | use validation rows or CV, not the training rows |
| `AdaBoostRegressor` | AdaBoost for numbers | rarely: gradient boosting is usually better (Day 31) | |

```text
equal weights → fit a stump on the weights → its error ε → its vote α = ½ ln((1−ε)/ε)
→ weights of wrong rows up, of right rows down → repeat → answer = sign of the weighted vote
```

| Idea | One line |
|---|---|
| Weak learner | a stump: one question, a little better than a coin |
| Weighted error | `ε = Σ w · 1[wrong]` |
| Vote | `α = ½ ln((1 − ε)/ε)`: 0 at ε = 0.5, big when ε is small |
| Update | `w ← w · exp(−α y h)`, rescaled: wrong rows hold half of the weight |
| Final answer | `sign(Σ α h)` |
| Strength | reduces bias; fast gain from weak learners |
| Weakness | noisy labels and outliers; sequential |

**Done when:** your AdaBoost from scratch gets about the same validation accuracy as scikit-learn's (section 4), you can do three rounds by hand on a small table, and you can explain why mislabeled rows hurt AdaBoost.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
