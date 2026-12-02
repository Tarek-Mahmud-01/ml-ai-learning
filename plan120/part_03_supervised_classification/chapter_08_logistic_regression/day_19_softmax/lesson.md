# Day 19 — Many classes: softmax

[← Day page](README.md)

Days 16 to 18 answered **yes or no** questions. Today the question has **many possible answers**, for example: which digit is in this picture?

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

**The data.** Both tables are built into scikit-learn. The split is the Day 1 split (seed 42): 70% train, 15% validation, 15% test.

| Data | One row is... | Classes | Rows: train / validation / test |
|---|---|---|---|
| `digits` | a hand-written digit as an 8×8 grey picture: 64 pixel values from 0 (white) to 16 (black) | 10 | 1,257 / 269 / 271 |
| `wine` | one wine, with 13 chemical measurements | 3 (three grape types, named 0, 1, 2) | 124 / 26 / 28 |

Today we do **not** use the test rows.

---

## 1. The idea: one score for each class

**A story.** A post office machine reads one hand-written digit. There are ten possible answers. A useful machine does not only say "it is a 3". It says "3: 92%, 8: 6%, 5: 2%". Then a person can check the unsure ones.

**Definition:** In **multi-class classification**, each example belongs to **exactly one** of **K** classes, with K of 3 or more.

```text
features x ──► K scores z (any numbers) ──► softmax ──► K probabilities (add to 1) ──► pick the largest
               z_k = w_k · x + b_k
```

| Symbol | Meaning |
|---|---|
| `K` | the number of classes |
| `z_k` | the **score** for class k. Any number. Higher means "more like class k". Also called a **logit** |
| `w_k`, `b_k` | the weights and the intercept **of class k** |
| `p_k` | the probability of class k |

| Step | What happens | When | Who | How |
|---|---|---|---|---|
| 1 Score | calculate K scores | every prediction | model | one linear formula for each class |
| 2 Softmax | turn scores into probabilities | every prediction | model | section 2 |
| 3 Decide | pick the class with the largest probability | when you need one label | your code | `argmax` ("which position is largest?") |
| (Training) | find good `w` and `b` | once | computer | gradient descent (sections 6 and 7) |

Each class has its **own** weights. For `wine` that is 3 × 13 = 39 weights and 3 intercepts.

**Quick check 1:** A model reads pictures of 784 pixels and has 10 classes. How many weights and intercepts does it have?

**Interview answer:**
> "For K classes the model computes one linear score per class. Softmax turns the K scores into probabilities that add to one, and I predict the class with the highest probability."

---

## 2. New maths 1: the softmax function

**Definition:** **Softmax** turns a list of scores into positive numbers that **add to 1**.

```text
                    e^(z_k)
p_k  =  ───────────────────────────────          (j goes over all K classes)
         e^(z_1) + e^(z_2) + ... + e^(z_K)
```

`e` is the number 2.718... (you met it in the sigmoid, Day 17). `e^z` is **always positive**, and a bigger score gives a bigger number. Dividing by the sum makes the total 1.

### By hand, scores 2, 1, 0 (made up for practice)

| Class | score z | e^z | p = e^z ÷ sum |
|---|---|---|---|
| A | 2 | 7.389 | 7.389 ÷ 11.107 = **0.665** |
| B | 1 | 2.718 | 2.718 ÷ 11.107 = **0.245** |
| C | 0 | 1.000 | 1.000 ÷ 11.107 = **0.090** |
| sum | | 11.107 | 1.000 |

Look at A and B: 0.665 ÷ 0.245 is about **2.7** (2.718 before rounding). Their scores differ by 1, and e¹ = 2.718. In general, `p_A ÷ p_B = e^(z_A − z_B)`. **Only the gaps between scores matter.**

```python
import numpy as np
from scipy.special import softmax

z = np.array([2.0, 1.0, 0.0])
mine = np.exp(z) / np.exp(z).sum()
print("from scratch:     ", mine.round(3))
print("SciPy:            ", softmax(z).round(3), "| same:", np.allclose(mine, softmax(z)))
print("add 10 to all:    ", softmax(z + 10).round(3))
print("multiply by 3:    ", softmax(z * 3).round(3))
```
```output
from scratch:      [0.665 0.245 0.09 ]
SciPy:             [0.665 0.245 0.09 ] | same: True
add 10 to all:     [0.665 0.245 0.09 ]
multiply by 3:     [0.95  0.047 0.002]
```

**Adding** the same number to every score changes nothing. **Multiplying** the scores by 3 makes the gaps bigger, so the model looks **more sure**.

| Use softmax when... | It is a bad choice when... |
|---|---|
| **exactly one** class is true (one digit, one grape type) | **several** labels can be true at once (section 4) |
| you need probabilities that add to 1 | the input may be **none** of the classes. A picture of a cat still gets digit probabilities that add to 1, maybe with a high one |

**Quick check 2:** What does softmax give for the scores 5, 5, 5, 5?

**Interview answer:**
> "Softmax exponentiates each score and divides by the sum, so every output is positive and they add to one. It depends only on the differences between the scores."

---

## 3. Why we subtract the largest score

**A story.** Type e^1000 into a calculator: it shows an error. A computer has the same limit. Its largest ordinary number is about 1.8 × 10^308, and e^710 is already bigger. It becomes `inf` (infinity). Then `inf ÷ inf` gives **`nan`**, which means "not a number". This problem is called **overflow**.

**The fix:** subtract the largest score `m` from every score first. Section 2 showed that this changes nothing:

```text
 e^(z_k − m)          e^(z_k) · e^(−m)             e^(z_k)
─────────────   =   ───────────────────────   =   ─────────      (e^(−m) cancels)
 Σ e^(z_j − m)        e^(−m) · Σ e^(z_j)           Σ e^(z_j)
```

**By hand:** z = (1000, 999, 998). Subtract 1000: (0, −1, −2). Then e^z = 1, 0.368, 0.135. The sum is 1.503, so p = **0.665, 0.245, 0.090**. The gaps are the same as in (2, 1, 0), so the answer is the same.

After subtracting, the largest score is 0. So every `e^(...)` is between 0 and 1, and nothing can overflow.

The loss in section 5 needs `ln p`. A very small p can be stored as exactly 0, and ln 0 is minus infinity. So calculate the logarithm **directly from the scores**:

```text
ln p_k = (z_k − m) − ln( Σ e^(z_j − m) )
```

```python
import numpy as np

z = np.array([1000.0, 999.0, 998.0])
with np.errstate(over="ignore", invalid="ignore"):        # hide the warnings
    print("naive:", np.exp(z) / np.exp(z).sum())

shifted = z - z.max()
print("safe: ", (np.exp(shifted) / np.exp(shifted).sum()).round(3))

z = np.array([0.0, -800.0])
with np.errstate(divide="ignore"):
    print("log of softmax, naive:", np.log(np.exp(z) / np.exp(z).sum()))
print("log of softmax, safe: ", (z - z.max()) - np.log(np.exp(z - z.max()).sum()))
```
```output
naive: [nan nan nan]
safe:  [0.665 0.245 0.09 ]
log of softmax, naive: [  0. -inf]
log of softmax, safe:  [   0. -800.]
```

**Quick check 3:** After you subtract the largest score, what is the largest value inside `e^(...)`?

**Interview answer:**
> "Large scores make the exponential overflow and give nan. Subtracting the maximum score gives exactly the same probabilities in exact arithmetic, and keeps every exponent at zero or below. For the loss I compute log-softmax directly."

---

## 4. Softmax and sigmoid

**With 2 classes, softmax is the sigmoid.** Take two scores `z_0` and `z_1`. Divide the top and bottom of softmax by `e^(z_1)`:

```text
p_1 = e^(z_1) ÷ (e^(z_0) + e^(z_1)) = 1 ÷ (1 + e^(−(z_1 − z_0))) = σ(z_1 − z_0)
```

`σ` (sigma) is the **sigmoid** of Day 17.

**By hand:** z_0 = 0 and z_1 = 2. Softmax: 7.389 ÷ (1 + 7.389) = **0.881**. Sigmoid: σ(2) = **0.881**.

So binary logistic regression is the 2-class case of softmax.

**Many yes/no questions need many sigmoids.** A holiday photo can have the tags "dog", "beach" and "car" **at the same time**. This is **multi-label** classification: each label has its own yes/no answer. Use one sigmoid **for each label**.

Made-up scores 2, 1, −1:

| | dog | beach | car | sum |
|---|---|---|---|---|
| **softmax** (the labels compete) | 0.705 | 0.259 | 0.035 | 1.000 |
| **3 sigmoids** (each on its own) | 0.881 | 0.731 | 0.269 | 1.881 |

With softmax, "dog" going up **must** push the others down. With sigmoids, "dog" and "beach" can both be likely. So: **2 classes** → one sigmoid; **K classes, exactly one true** → softmax; **K labels, any number true** → K sigmoids.

**Quick check 4:** A news article can have several topics. Softmax or sigmoids?

**Interview answer:**
> "Softmax is for mutually exclusive classes, and the probabilities add to one. For multi-label problems I use one sigmoid per label. With two classes, softmax reduces to the sigmoid of the score difference."

---

## 5. Cross-entropy for many classes

Day 18 gave **cross-entropy**, the loss of a classifier. For K classes, first write the true answer in **one-hot** form (Day 10): a list with a 1 for the true class and 0 for the others.

```text
L = − Σ_k  y_k · ln p_k          (one example)
```

`y_k` is 1 only for the true class. So all other terms are zero, and:

```text
L = − ln (probability that the model gave to the TRUE class)
```

`ln` is the natural logarithm. For a whole table, take the **mean** over the rows. This is the **log loss** of Day 18.

### By hand, with p = (0.665, 0.245, 0.090)

| True class | one-hot y | L |
|---|---|---|
| A | (1, 0, 0) | −ln 0.665 = **0.408** |
| B | (0, 1, 0) | −ln 0.245 = **1.408** |
| C | (0, 0, 1) | −ln 0.090 = **2.408** |

**Numbers to remember:** if the true class gets probability 1.0, the loss is 0. A model that says 1/10 for each of 10 digits has loss ln 10 = **2.303**. Sure and wrong (the true class gets 0.001) gives **6.908**.

A loss far above ln K means that the model is, in a sense, **worse than knowing nothing**: it is sure about wrong answers.

**Quick check 5:** What is the loss of one example when the true class gets probability 1.0?

**Interview answer:**
> "With one-hot labels, cross-entropy is minus the log of the probability of the true class, averaged over the examples. It punishes confident wrong answers heavily."

---

## 6. New maths 2: the gradient is p − y

Training needs one thing: **how does the loss change when a score changes?** That is a derivative (Day 5).

**The short derivation.** Let `c` be the true class. Put softmax into the loss:

```text
L = − ln p_c = − z_c + ln( Σ_j e^(z_j) )
```

Take the derivative with respect to one score `z_k`. Two rules help: the derivative of `ln u` is `1/u` times the derivative of `u` (chain rule), and the derivative of `e^z` is `e^z`.

```text
∂L/∂z_k = (−1 if k = c, else 0)  +  e^(z_k) ÷ Σ_j e^(z_j)
        =          −y_k           +          p_k
        =  p_k − y_k
```

**The gradient for the scores is "predicted minus true".** For two classes you saw the same shape on Day 18.

### By hand: scores (2, 1, 0), the true class is A

| | A | B | C |
|---|---|---|---|
| p | 0.665 | 0.245 | 0.090 |
| y | 1 | 0 | 0 |
| **p − y** | **−0.335** | **0.245** | **0.090** |

The three numbers add to 0. Gradient descent moves **against** the gradient (Day 6). So the score of A goes **up**, and the scores of B and C go **down**. The class that took more wrong probability (B) is pushed down more.

```python
import numpy as np
from scipy.special import softmax

z, y = np.array([2.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])      # true class: A
loss = lambda s: -np.sum(y * np.log(softmax(s)))
grad = softmax(z) - y

h = 1e-6                                        # check: change one score a tiny bit
numeric = [(loss(z + h * step) - loss(z - h * step)) / (2 * h) for step in np.eye(3)]
print("p - y:        ", grad.round(4), "| sum:", abs(grad.sum()).round(10))
print("numeric check:", np.round(numeric, 4))

new = z - 1.0 * grad                            # one step with learning rate 1
print("new scores:", new.round(3), "-> new p:", softmax(new).round(3))
print("loss before", round(loss(z), 3), "| after", round(loss(new), 3))
```
```output
p - y:         [-0.3348  0.2447  0.09  ] | sum: 0.0
numeric check: [-0.3348  0.2447  0.09  ]
new scores: [ 2.335  0.755 -0.09 ] -> new p: [0.772 0.159 0.068]
loss before 0.408 | after 0.258
```

### From scores to weights
Put all rows in matrices (Day 7). `X` has n rows and d features. `W` is d × K (one column per class) and `b` has K numbers. The scores `Z = XW + b`, the probabilities `P` (softmax of each **row**) and the one-hot labels `Y` are all n × K. The chain rule adds one factor, the features:

```text
grad_W = Xᵀ (P − Y) ÷ n  +  W ÷ (C·n)           grad_b = mean of (P − Y), column by column
```

The first part has the same shape as Day 18, `(1/n) Xᵀ(p − y)`. The second part is the **L2 penalty**: it pulls weights toward 0. This is how scikit-learn writes it: it minimizes `mean cross-entropy + sum of W² ÷ (2·C·n)`. A **small C** means a **strong** penalty. The intercepts are not penalized.

**Quick check 6:** The model gives the true class probability 1. What is the gradient for the scores?

**Interview answer:**
> "The derivative of softmax cross-entropy with respect to the scores is simply p minus y. By the chain rule, the gradient for the weights is X transpose times (P minus Y), divided by n, plus the penalty term."

---

## 7. Softmax regression from scratch

**Softmax regression** (also called **multinomial logistic regression**) is: linear scores, softmax, cross-entropy.

| Step | What | How |
|---|---|---|
| 1 | scale the features | learn the numbers from **training** rows only |
| 2 | start with W = 0 and b = 0 | all classes get probability 1/K |
| 3 | scores → safe softmax → P | sections 2 and 3 |
| 4 | gradients | section 6 |
| 5 | update, then go back to step 3 | gradient descent (Day 6) |

In `wine`, `proline` runs from 278 to 1,680 and `nonflavanoid_phenols` from 0.13 to 0.63 (training rows). So we **standardize** (Day 11). Without it, one learning rate cannot suit both.

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression

X, y = load_wine(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:124], order[124:150]
X = (X - X[train].mean(axis=0)) / X[train].std(axis=0)

def softmax(Z):                                      # one row of scores per example
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

n, K, C = len(train), 3, 1.0
W, b = np.zeros((13, K)), np.zeros(K)
Y = np.eye(K)[y[train]]                              # one-hot labels
for step in range(5001):
    P = softmax(X[train] @ W + b)
    if step in (0, 1, 10, 100, 1000, 5000):
        print(f"step {step:>5}: mean cross-entropy {-np.mean(np.log(P[Y == 1])):.4f}")
    W = W - 0.5 * (X[train].T @ (P - Y) / n + W / (C * n))
    b = b - 0.5 * (P - Y).mean(axis=0)

library = LogisticRegression(C=C, max_iter=10000, tol=1e-10).fit(X[train], y[train])
mine = softmax(X[val] @ W + b)
print("largest difference from scikit-learn:", f"{np.abs(mine - library.predict_proba(X[val])).max():.5f}")
print("validation correct:", int((mine.argmax(axis=1) == y[val]).sum()), "of", len(val))
```
```output
step     0: mean cross-entropy 1.0986
step     1: mean cross-entropy 0.4991
step    10: mean cross-entropy 0.1512
step   100: mean cross-entropy 0.0516
step  1000: mean cross-entropy 0.0416
step  5000: mean cross-entropy 0.0415
largest difference from scikit-learn: 0.00000
validation correct: 26 of 26
```

At step 0 the loss is ln 3 = 1.0986: the model knows nothing. After 5,000 steps our probabilities match scikit-learn to 5 decimals. All 26 validation wines are right. With so few rows and such a clear task, this does **not** mean the model will never be wrong.

The same code also works on the 10-class digits (650 weights and intercepts). There we divide the pixels by 16, the largest possible value, which learns nothing from the data, and we add **momentum** (Day 6). After 3,000 steps it predicts the same digit as scikit-learn on all 269 validation pictures. Run it in [dataset practice](dataset_practice.md), lesson 4.

**Quick check 7:** Why is the loss at step 0 equal to ln 3 for `wine`?

**Interview answer:**
> "I implement softmax regression with a numerically safe softmax, the gradient X transpose (P minus Y) over n plus the L2 term, and gradient descent. I check it against scikit-learn with the same penalty."

---

## 8. One model or many: multinomial, One-vs-Rest, One-vs-One

Some models can only answer yes/no. Two tricks turn them into multi-class models.

```text
multinomial        1 model: K scores trained TOGETHER, then softmax
One-vs-Rest (OvR)  K yes/no models:  "is it a 0, or not?"  "is it a 1, or not?" ...   pick the strongest
One-vs-One (OvO)   K(K−1)/2 models:  "0 or 1?"  "0 or 2?" ... "8 or 9?"               they vote
```

**Counting:** for 3 classes, OvO has 3 × 2 ÷ 2 = 3 models. For 10 classes it has 10 × 9 ÷ 2 = **45**, while OvR has 10.

**OvR by hand:** the three yes/no models say 0.9, 0.6 and 0.1. The sum is 1.6, **not** 1, because each model was trained alone. scikit-learn divides by the sum: 0.5625, 0.375, 0.0625.

Here is the comparison on the digits with the default `C=1`. **CV** is 5-fold cross-validation on the training rows (used on Day 14, taught fully on Day 40): train on 4 parts, score on the 5th, 5 times, then take the mean.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:1257], order[1257:1526]
cv = KFold(5, shuffle=True, random_state=42)
base = LogisticRegression(max_iter=10000)

for name, model in [("multinomial", base), ("One-vs-Rest", OneVsRestClassifier(base)),
                    ("One-vs-One", OneVsOneClassifier(base))]:
    scores = cross_val_score(model, X[train], y[train], cv=cv)
    model.fit(X[train], y[train])
    models = len(getattr(model, "estimators_", [model]))
    print(f"{name:<12} models {models:>2} | CV accuracy {scores.mean():.3f} | "
          f"validation wrong {(model.predict(X[val]) != y[val]).sum():>2} of {len(val)}")

ovr = OneVsRestClassifier(base).fit(X[train], y[train])
raw = np.column_stack([m.predict_proba(X[val])[:, 1] for m in ovr.estimators_])
print(f"OvR before dividing: the 10 numbers add to between {raw.sum(1).min():.3f} and {raw.sum(1).max():.3f}")
```
```output
multinomial  models  1 | CV accuracy 0.963 | validation wrong  8 of 269
One-vs-Rest  models 10 | CV accuracy 0.956 | validation wrong 11 of 269
One-vs-One   models 45 | CV accuracy 0.982 | validation wrong  5 of 269
OvR before dividing: the 10 numbers add to between 0.001 and 1.983
```

- **OvO has the best CV accuracy here** (0.982). It also has the fewest validation errors, but 5, 8 and 11 errors out of 269 are small counts. A likely reason: each small model only has to separate **two** digits, so together 45 lines can cut the space in more ways than 10 scores.
- `OneVsOneClassifier` gives **no** `predict_proba`, only votes and scores. OvR's own numbers are not a probability list until they are divided by their sum.

| Choose | When |
|---|---|
| **multinomial** | you want one set of probabilities that add to 1; the usual first choice for logistic regression |
| **OvR** | the base model is binary only, or you want one separate, readable model per class |
| **OvO** | the model is slow on many rows (each pair uses few rows), for example some SVMs (Day 25); the number of models grows fast with K |

In this version of scikit-learn (1.8), `LogisticRegression` has no `multi_class` setting. With 3 or more classes it trains the **multinomial** model. For OvR, wrap it as above.

**Quick check 8:** How many models does OvO train for 5 classes?

**Interview answer:**
> "Multinomial trains all class scores jointly with softmax. One-vs-Rest trains K binary models, and One-vs-One trains K times K minus one over two models that vote. Which is more accurate depends on the data, so I compare them with cross-validation."

---

## 9. The improve ladder: raw → scaled → penalized → tuned

One change at a time. All models are multinomial. They learn from the training rows. `C = np.inf` means **no penalty**. The two tuned rows choose C with 5-fold CV on the training rows, by the **smallest log loss**.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:1257], order[1257:1526]
cv = KFold(5, shuffle=True, random_state=42)

def show(name, probs):
    wrong = int((probs.argmax(1) != y[val]).sum())
    print(f"{name:<30}{wrong:>4} wrong | accuracy {1 - wrong / len(val):.3f} | log loss {log_loss(y[val], probs):.2f}")

share = np.bincount(y[train]) / len(train)                   # baseline: the class shares in training
show("V0 most common digit", np.tile(share, (len(val), 1)))
def model(C, scale):
    steps = [StandardScaler()] if scale else []
    return make_pipeline(*steps, LogisticRegression(C=C, max_iter=10000))

for name, m in [("V1 raw pixels, no penalty", model(np.inf, False)),
                ("V2 scaled, no penalty", model(np.inf, True)),
                ("V3 scaled, penalty C=1", model(1.0, True))]:
    show(name, m.fit(X[train], y[train]).predict_proba(X[val]))

for name, scale in [("V4 scaled, C chosen by CV", True), ("V4r raw, C chosen by CV", False)]:
    key = "logisticregression__C"
    search = GridSearchCV(model(1.0, scale), {key: [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
                          cv=cv, scoring="neg_log_loss").fit(X[train], y[train])
    show(name, search.predict_proba(X[val]))
    print(f"{'':<30}best C = {search.best_params_[key]}, CV log loss {-search.best_score_:.4f}")
```
```output
V0 most common digit           248 wrong | accuracy 0.078 | log loss 2.31
V1 raw pixels, no penalty        9 wrong | accuracy 0.967 | log loss 0.46
V2 scaled, no penalty           12 wrong | accuracy 0.955 | log loss 0.22
V3 scaled, penalty C=1           8 wrong | accuracy 0.970 | log loss 0.10
V4 scaled, C chosen by CV        7 wrong | accuracy 0.974 | log loss 0.09
                              best C = 3, CV log loss 0.1036
V4r raw, C chosen by CV          7 wrong | accuracy 0.974 | log loss 0.08
                              best C = 0.1, CV log loss 0.1049
```

**Read it honestly:**
- **V2 is not clearly better than V1.** Scaling gave 12 errors instead of 9, but a lower log loss (0.22 instead of 0.46). Both have no penalty, so their numbers depend on when the solver stops (the solver is the routine in scikit-learn that searches for the weights; see the warning below). We cannot say that scaling helped or hurt here.
- **The penalty (V3) is a big step** compared with V2: the log loss falls from 0.22 to 0.10.
- **Tuning C** changed 8 errors into 7. One picture is within chance.
- **V4r, with no scaler, is as good as V4.** The CV log losses are 0.1049 and 0.1036. This gap is much smaller than the difference between single folds (about 0.08 to 0.13 for both models), so we call it a **tie** and keep the **simpler** model. (In honesty: the mean CV *accuracy* of V4 is a little higher, 0.972 against 0.967. We chose log loss as the measure.)

**Our final model: raw pixels, `C=0.1`.** The grid for the scaled model gave a different C (3), because **C means something different on another scale**.

### Why did standardizing give no gain?
This is a likely reason, not a proof. All pixels already have the **same unit** and the same range. Standardizing divides each pixel by its own spread, so a pixel that is almost always empty becomes **huge** when it has ink. The bottom-left pixel (row 7, column 0) is not empty in only 1 of the 1,257 training pictures; there its value, 1 of 16, becomes 35.4 after standardizing. [Dataset practice](dataset_practice.md), lesson 12, shows the code.

### A warning about "no penalty"
When a model can separate the training rows **perfectly**, no best weights exist without a penalty: bigger weights always make the training loss a little smaller. So the result of V1 and V2 depends on **when the solver stops**, and it can differ a little on another computer. With `C=0.1` the weights settle. [Dataset practice](dataset_practice.md), lesson 11, shows it.

**Quick check 9:** Why can you not copy the best `C` from the scaled model to the raw model?

**Interview answer:**
> "I change one thing at a time. On these pixel features, standardizing gave no gain, probably because they already share one scale. The L2 penalty mattered much more, and I tuned C with cross-validation on the training data."

---

## 10. Measure: precision and recall for each class

**Accuracy** is one number for all classes. It can hide that one class is much worse than the others. A **confusion matrix** counts every pair (true class, predicted class). **Rows are the truth, columns are the prediction.**

### By hand (made-up counts, 3 classes)

| | predicted A | predicted B | predicted C |
|---|---|---|---|
| **true A** | **8** | 2 | 0 |
| **true B** | 1 | **6** | 1 |
| **true C** | 0 | 2 | **5** |

The diagonal (bold) is correct. For **class B**:

| Number | Question | Calculation |
|---|---|---|
| **precision** | of all rows **predicted** B, how many really are B? (read the **column**) | 6 ÷ (2 + 6 + 2) = **0.60** |
| **recall** | of all rows that **really** are B, how many did we find? (read the **row**) | 6 ÷ (1 + 6 + 1) = **0.75** |

**Day 20** teaches these measures fully, with **F1** and the averages. Here we only need to read the report.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:1257], order[1257:1526]
final = LogisticRegression(C=0.1, max_iter=10000).fit(X[train], y[train])
precision, recall, _, support = precision_recall_fscore_support(y[val], final.predict(X[val]))
print("digit    ", " ".join(f"{d:>4}" for d in range(10)))
for name, values in [("precision", precision), ("recall   ", recall)]:
    print(name, " ".join(f"{v:.2f}" for v in values))
print("support  ", " ".join(f"{s:>4}" for s in support))
```
```output
digit        0    1    2    3    4    5    6    7    8    9
precision 1.00 0.96 0.96 0.96 0.92 1.00 1.00 0.97 0.96 1.00
recall    1.00 0.96 1.00 0.96 0.92 1.00 1.00 0.95 0.96 1.00
support     21   28   27   25   25   32   23   37   27   24
```

- The baseline (V0) was right on only 0.078 of the validation pictures. The final model is right on 0.974.
- `support` is the number of true rows of that class. It is only 21 to 37, so **one picture** moves a recall by about 3 to 5 points.
- Class 4 has both the lowest precision and the lowest recall (0.92 each, 25 rows). With so few errors, this is not proof that 4 is hard.
- `classification_report(y_true, y_pred)` prints the same numbers, with F1 and the averages (Day 20).

**Quick check 10:** In the 3-class table, what is the recall of class A?

**Interview answer:**
> "For multi-class problems I look at the confusion matrix and at precision and recall for each class, because overall accuracy can hide a weak class."

---

## 11. Error analysis: which digits are confused, and why

The validation set has only **7** errors. That is too few to see a pattern, and we must not use test rows. So we use **out-of-fold predictions** on the 1,257 training rows: `cross_val_predict` splits them into 5 parts, and each row is predicted by a model that **did not learn from it**.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, cross_val_predict

X, y = load_digits(return_X_y=True)
train = np.random.default_rng(42).permutation(len(y))[:1257]
final = LogisticRegression(C=0.1, max_iter=10000)
probs = cross_val_predict(final, X[train], y[train], method="predict_proba",
                          cv=KFold(5, shuffle=True, random_state=42))
pred, truth = probs.argmax(axis=1), y[train]
cm = confusion_matrix(truth, pred)
print("wrong:", int((pred != truth).sum()), "of", len(train))

pairs = sorted([(cm[a, b] + cm[b, a], a, b) for a in range(10) for b in range(a + 1, 10)], reverse=True)
for total, a, b in pairs[:3]:
    print(f"{a} and {b}: {total} errors ({a} read as {b}: {cm[a, b]}, {b} read as {a}: {cm[b, a]})")

top, right = probs.max(axis=1), pred == truth
print(f"mean top probability: right {top[right].mean():.2f} | wrong {top[~right].mean():.2f}")
print("wrong with top probability 0.90 or more:", int((~right & (top >= 0.9)).sum()))
```
```output
wrong: 42 of 1257
1 and 8: 7 errors (1 read as 8: 2, 8 read as 1: 5)
5 and 9: 4 errors (5 read as 9: 3, 9 read as 5: 1)
4 and 8: 4 errors (4 read as 8: 2, 8 read as 4: 2)
mean top probability: right 0.97 | wrong 0.67
wrong with top probability 0.90 or more: 7
```

![Confusion matrix of the out-of-fold predictions](plots/confusion_digits.png)

**How to explain this matrix:**
1. Most counts are on the diagonal: 1,215 of 1,257 are correct.
2. The most confused pair is **1 and 8** (7 errors). It is mostly a true **8 read as 1** (5).
3. Next come 5 and 9, and 4 and 8 (4 errors each).
4. **8 has the lowest recall:** 114 of 124.

![The seven pictures confused between 1 and 8, next to the average 1 and the average 8](plots/mistakes_1_8.png)

**Why?** This is what I see and measure. A **dark pixel** is a pixel with a value of 8 or more (out of 16).
- The five **8 → 1** pictures have little ink: 17, 18, 20, 20 and 27 dark pixels, while the middle training 8 has 22. Two of them (17 and 18) have less ink than almost every training 8. So the holes of the 8 are tiny, faint or filled in, and the 8 looks like a bar. The picture with 27 does not fit this story.
- The two **1 → 8** pictures: one is an unusually thick bar (3.0 dark pixels per row, against 2.55 on average for the training 1s). The other has a normal thickness (2.4). Two pictures are too few to find a rule.

The model also has a **limit**. A class score is only `pixel × weight`, added over 64 pixels. It cannot ask "are there two holes?". A pixel counts the same, whatever its neighbours show.

![The 64 weights of each class, drawn as 8x8 pictures](plots/weights.png)

In each small picture, **blue** pixels raise the score of that digit when they have ink, and **red** pixels lower it. The 0 picture has a red centre: ink in the middle speaks **against** 0.

**A warning about easy explanations.** Compare the **average** pictures of the digits: the closest pair is 3 and 9 ([dataset practice](dataset_practice.md), lesson 8). But here the model makes no 3 and 9 mistake in either direction (0 errors in the out-of-fold predictions). A model can put its weights on the few pixels that **separate** two classes, so "they look alike on average" is not enough.

**Confidence helps, but not fully.** Wrong answers have a lower top probability on average (0.67 against 0.97). Still, 7 wrong answers had 0.90 or more. Using probabilities to make decisions is the topic of **Day 22**.

**Quick check 11:** Why did we not use `final.predict(X[train])` after fitting on all training rows?

**Interview answer:**
> "I read the confusion matrix by rows to see where each true class goes. On the digits, the main confusion was between 1 and 8. Then I look at the actual misclassified images before I explain the reason."

---

## 12. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `LogisticRegression` | softmax regression for 3+ classes | the usual linear baseline | penalized by default (`C=1`); raise `max_iter` if it warns; `liblinear` cannot do 3+ classes |
| `OneVsRestClassifier`, `OneVsOneClassifier` | build K, or K(K−1)/2, binary models | binary-only models, or to compare | OvO has no `predict_proba` here |
| `scipy.special.softmax`, `log_softmax` | safe softmax and its log | your own NumPy code | give `axis=1` for a table, or the whole table is one list |
| `confusion_matrix`, `ConfusionMatrixDisplay` | count (true, predicted) pairs | every multi-class model | rows are the truth in scikit-learn |
| `classification_report` | precision, recall, F1 per class | a quick full view | check `support`: few rows give unstable numbers |
| `cross_val_predict` | out-of-fold predictions | error analysis on training rows | do not use its single pooled score in place of `cross_val_score` |
| `torch.nn.CrossEntropyLoss` | cross-entropy in PyTorch | neural networks (Part VI) | give it the **raw scores**. It applies log-softmax itself |

---

## 13. The workflow and day summary

```text
exactly one class true? → split → baseline (most common class) → softmax regression
→ tune with CV on training rows → report per class → read the confusion matrix → look at the errors
```

| Idea | One line |
|---|---|
| Scores | one linear score per class |
| Softmax | positive numbers that add to 1; only gaps matter |
| Subtract the max | the same answer, no overflow |
| 2 classes | softmax = sigmoid of the score difference |
| Cross-entropy | −ln of the true class's probability |
| Gradient | for scores: p − y. For weights: Xᵀ(P − Y) ÷ n + penalty |
| OvR, OvO | K, or K(K−1)/2, binary models |
| Digits | 1 ↔ 8 was the most confused pair |

**Done when:** you can show someone the digits confusion matrix and **explain it**: which pairs are confused, in which direction, what the wrong pictures look like, and why a linear model has this limit.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
