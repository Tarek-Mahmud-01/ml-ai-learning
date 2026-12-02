# Day 24 — Naive Bayes, LDA and QDA: learn how each class looks

[← Chapter page](../README.md)

Logistic regression (Days 17 and 18) learns **where the boundary is**. Today's models learn **what each class looks
like**, then use Bayes' rule (Day 16) to answer "which class does this row look most like?"

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

| Symbol | Meaning |
|---|---|
| `P(c)`, `P(x\|c)`, `P(c\|x)` | the **prior** (share of rows in class c); the **likelihood** (how likely a row like x is inside c); the **posterior** |
| `μ_c`, `Σ_c`, `Σ` | the mean row of class c; its covariance matrix; the covariance shared by all classes |
| `α`, `V` | the smoothing number; the number of different words (the vocabulary) |

---

## 1. The idea: discriminative or generative?

**A story.** To tell cats from dogs, one person learns a rule: "pointy ears and a thin face mean cat". Another learns a
**picture of a typical cat** and a **picture of a typical dog**, and asks "which picture fits this animal better?"

**Definition:** a **discriminative** model learns `P(c|x)` directly: the boundary (logistic regression). A **generative**
model learns how each class **generates** its rows, `P(x|c)`, and the class shares `P(c)`. Then **Bayes' rule** gives `P(c|x)`.

| Model | Assumption about the rows of one class | Boundary |
|---|---|---|
| **Naive Bayes** | every column is independent of the others, given the class | straight or curved |
| **LDA** (linear discriminant analysis) | a normal cloud; **one shape shared** by all classes | **straight** |
| **QDA** (quadratic discriminant analysis) | a normal cloud; **its own shape** for each class | **curved** |

**Good choice** when rows are few, columns are very many (words), or the classes look like normal clouds. **Bad choice**
when the classes have odd, non-normal shapes, or you need exact probabilities and the columns are strongly linked (NB).

**Quick check 1:** Which kind is logistic regression, and which kind is Naive Bayes?

**Interview answer:**
> "A discriminative model learns the boundary, P of the class given the features. A generative model learns how each class produces its features and then applies Bayes' rule. Naive Bayes, LDA and QDA are generative."

---

## 2. Bayes' rule in use, and the "naive" step

**Bayes' rule:** `P(c|x) = P(x|c) × P(c) ÷ P(x)`. `P(x)` is the same number for every class, so we compare
**`P(c) × P(x|c)`** for each class and divide by their **sum** at the end.

**The problem:** we never saw this exact list of words before. **The naive step:** assume the words are
**independent given the class**, so `P(x|c)` is a product of simple parts (`∝` means "proportional to"):

```text
P(c | x)  ∝  P(c) × P(word 1 | c) × P(word 2 | c) × ...
```

This is **not true** ("free" and "prize" come together), hence "naive". It often still works, because only the **ranking** of the classes must be right.

**By hand: a toy corpus (made for practice).** Each word is a column, and we **count** it.

| Class | Messages | Word counts | Words |
|---|---|---|---|
| spam, `P = 2/5` | "free prize now", "win free cash" | free 2, prize 1, now 1, win 1, cash 1 | **6** |
| ham, `P = 3/5` | "see you now", "call you later", "lunch now you" | you 3, now 2, see 1, call 1, later 1, lunch 1 | **9** |

The vocabulary has **V = 10** words. **Laplace smoothing** adds `α` to every count:
`P(word|c) = (count + α) ÷ (N_c + α·V)`, with `N_c` the words in class c. New message: **"free now you"**.

```text
α = 0:  P(free|ham) = 0/9 and P(you|spam) = 0/6. Both classes score 0, so the answer is 0 ÷ 0: no answer.
α = 1:  spam = 2/5 × (2+1)/(6+10) × (1+1)/(6+10) × (0+1)/(6+10) = 0.4 × 3/16 × 2/16 × 1/16 = 0.000586
        ham  = 3/5 × (0+1)/(9+10) × (2+1)/(9+10) × (3+1)/(9+10) = 0.6 × 1/19 × 3/19 × 4/19 = 0.001050
        P(spam | message) = 0.000586 ÷ (0.000586 + 0.001050) = 0.358          so the answer is ham
```

```python
import numpy as np

spam = ["free prize now", "win free cash"]            # made for practice
ham = ["see you now", "call you later", "lunch now you"]
vocab = sorted({w for m in spam + ham for w in m.split()})
count = {c: {w: " ".join(msgs).split().count(w) for w in vocab} for c, msgs in [("spam", spam), ("ham", ham)]}
total = {c: sum(count[c].values()) for c in count}
prior = {"spam": 2 / 5, "ham": 3 / 5}
print("V =", len(vocab), "  words in spam:", total["spam"], "  words in ham:", total["ham"])
for alpha in [0, 1]:
    score = {c: prior[c] * np.prod([(count[c][w] + alpha) / (total[c] + alpha * len(vocab)) for w in "free now you".split()])
             for c in count}
    share = f"{score['spam'] / (score['spam'] + score['ham']):.3f}" if alpha else "0 / 0"
    print(f"alpha = {alpha}:  spam {score['spam']:.6f}   ham {score['ham']:.6f}   P(spam) = {share}")
print("product of 200 numbers of 0.01:", np.prod(np.full(200, 0.01)), "  sum of their logs:", round(200 * np.log(0.01), 1))
```
```output
V = 10   words in spam: 6   words in ham: 9
alpha = 0:  spam 0.000000   ham 0.000000   P(spam) = 0 / 0
alpha = 1:  spam 0.000586   ham 0.001050   P(spam) = 0.358
product of 200 numbers of 0.01: 0.0   sum of their logs: -921.0
```

**Use logs.** A real message has dozens of words, and a product of many small numbers becomes `0.0` on a computer
(last line). So we add **logs**: `log P(c) + Σ log P(word|c)`. The class with the larger sum wins.

**Quick check 2:** Why do we not need `P(x)` to compare two classes?

**Interview answer:**
> "Naive Bayes applies Bayes' rule and assumes the features are independent given the class, so the likelihood is a product of simple terms. The assumption is rarely true, but the ranking of classes is often still good. I add log-probabilities to avoid underflow."

---

## 3. Real data: SMS spam, the baseline and the bag of words

We use the **SMS Spam Collection**: real text messages, labelled `ham` (normal) or `spam`. The **positive class is
spam** (`y = 1`). The file has **403 exact copies** of earlier rows. A copy in validation of a message in training is a
small **leak**, so we remove the copies first, then split like Day 1 (seed 42). Only training and validation rows are used.
**CountVectorizer** makes **one column per word** and counts it in each message. The order of words is lost: a **bag of
words**. A word is 2 or more letters or digits, in lower case.

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

df = pd.read_csv("datasets/sms_spam.csv")
print("rows in the file:", len(df), "  exact copies of an earlier row:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
text, y = df["text"].to_numpy(), (df["label"] == "spam").astype(int).to_numpy()   # 1 = spam = positive class
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]                                  # the other rows are the test set: not used
print("rows:", n, " train:", len(train), " validation:", len(val), " test:", n - b)
print("spam in train:", y[train].sum(), " in validation:", y[val].sum())
print(f"baseline 'always ham', validation accuracy: {np.mean(y[val] == 0):.3f}   spam found: 0 of {y[val].sum()}")
tiny = CountVectorizer().fit(["I love machine learning", "I love deep learning"])     # two tiny documents
print(tiny.get_feature_names_out(), tiny.transform(["I love deep learning"]).toarray().tolist())
cv = CountVectorizer().fit(text[train])                            # the vocabulary comes from TRAINING messages only
Xtr = cv.transform(text[train])
print("training table:", Xtr.shape, f"  cells that are not 0: {Xtr.nnz / (Xtr.shape[0] * Xtr.shape[1]):.2%}")
```
```output
rows in the file: 5574   exact copies of an earlier row: 403
rows: 5171  train: 3619  validation: 775  test: 777
spam in train: 452  in validation: 96
baseline 'always ham', validation accuracy: 0.876   spam found: 0 of 96
['deep' 'learning' 'love' 'machine'] [[1, 1, 1, 0]]
training table: (3619, 7000)   cells that are not 0: 0.19%
```

The baseline has high accuracy but finds **no spam**. With 775 validation rows, **one row is 0.13 points**. Spam is 1 message
in 8, so we also watch **spam found** (recall), **false alarms** and **log loss** (Day 18). The table is **sparse**: almost
every cell is 0. Words only in validation have **no column**: learning the vocabulary on all rows would be leakage.

**Quick check 3:** A message says "free free free". What number goes in its `free` column?

**Interview answer:**
> "I name the positive class first and measure a majority-class baseline. I remove exact duplicates before splitting, and I learn the vocabulary on the training messages only. A bag of words turns each message into word counts and ignores the order."

---

## 4. Naive Bayes from scratch, then the library

For a message with word counts `x_w`, the **multinomial** model scores each class with

```text
log P(c) + Σ over words  x_w × log θ_cw          θ_cw = (count of w in class c + α) ÷ (all words in class c + α·V)
```

`θ` (theta) is the chance of word `w` inside class `c`. A `softmax` turns the two scores into probabilities. We
subtract the larger score first, so `exp` cannot overflow.

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("datasets/sms_spam.csv").drop_duplicates().reset_index(drop=True)
text, y = df["text"].to_numpy(), (df["label"] == "spam").astype(int).to_numpy()
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
cv = CountVectorizer().fit(text[train])
Xtr, Xva = cv.transform(text[train]), cv.transform(text[val])
def fit_nb(X, y, alpha):
    counts = np.vstack([np.asarray(X[y == c].sum(axis=0)).ravel() for c in (0, 1)])    # word counts per class
    theta = (counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * X.shape[1])
    return np.log([np.mean(y == 0), np.mean(y == 1)]), np.log(theta)
def predict_proba_nb(X, log_prior, log_theta):
    score = X @ log_theta.T + log_prior                  # log P(c) + sum of (count x log theta)
    p = np.exp(score - score.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)
mine = predict_proba_nb(Xva, *fit_nb(Xtr, y[train], 1.0))
library = MultinomialNB(alpha=1.0).fit(Xtr, y[train]).predict_proba(Xva)
print("same probabilities as MultinomialNB (difference below 1e-10):", bool(np.abs(mine - library).max() < 1e-10))
tn, fp, fn, tp = confusion_matrix(y[val], mine.argmax(axis=1)).ravel()
print(f"TP {tp}  FN {fn}  FP {fp}  TN {tn}   errors {fn + fp}   precision {tp / (tp + fp):.3f}   recall {tp / (tp + fn):.3f}")
print(f"log loss {log_loss(y[val], mine[:, 1]):.3f}   (the baseline 'always ham' makes {y[val].sum()} errors)")
```
```output
same probabilities as MultinomialNB (difference below 1e-10): True
TP 90  FN 6  FP 6  TN 673   errors 12   precision 0.938   recall 0.938
log loss 0.084   (the baseline 'always ham' makes 96 errors)
```

Scratch and library give the **same probabilities**. Training was **one pass of counting**: no gradient descent, no epochs.
So Naive Bayes is fast, works with little data, and can take new data without starting again.

**Quick check 4:** A message repeats "claim" 3 times. How many times does `log θ_spam,claim` enter its spam score?

**Interview answer:**
> "Training multinomial Naive Bayes is counting words per class and turning the counts into probabilities. For a new message I add the log prior and the log word probabilities for each class and take the larger sum. It has no iterative training, so it is fast."

---

## 5. What breaks when a word was never seen: Laplace smoothing

With `α = 0`, a word that never appeared in the spam training messages has `θ = 0` for spam, and `log 0 = −∞`: **one unseen
word kills the whole class**. We count how often this happens, and then we try several `α`.

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import log_loss

df = pd.read_csv("datasets/sms_spam.csv").drop_duplicates().reset_index(drop=True)
text, y = df["text"].to_numpy(), (df["label"] == "spam").astype(int).to_numpy()
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
cv = CountVectorizer().fit(text[train])
Xtr, Xva = cv.transform(text[train]), cv.transform(text[val])
counts = np.vstack([np.asarray(Xtr[y[train] == c].sum(axis=0)).ravel() for c in (0, 1)])
log_prior = np.log([np.mean(y[train] == 0), np.mean(y[train] == 1)])
veto = (Xva > 0).astype(int) @ (counts == 0).T.astype(int) > 0      # the message has a word this class never saw
print("validation messages with a word never seen in ham training:", veto[:, 0].sum(), "  in spam training:", veto[:, 1].sum())
print("both at once (0 / 0):", veto.all(axis=1).sum(), "  neither:", (~veto).all(axis=1).sum(), "  of", len(val))
print("\nalpha   errors  spam found  false alarms  log loss")
for alpha in [0, 0.01, 0.1, 1, 5]:
    theta = (counts + alpha) / (counts.sum(axis=1, keepdims=True) + alpha * counts.shape[1])
    score = Xva @ np.log(np.where(theta > 0, theta, 1)).T + log_prior   # the 1 is never used: see veto
    if alpha == 0:
        score[veto] = -np.inf                                           # log 0 = minus infinity
    pred, loss = score.argmax(axis=1), "  inf"                         # a tie (0 / 0) gives class 0, ham
    if alpha:
        p = np.exp(score - score.max(axis=1, keepdims=True))
        loss = f"{log_loss(y[val], (p / p.sum(axis=1, keepdims=True))[:, 1]):.3f}"
    print(f"{alpha:<7}{np.sum(pred != y[val]):>6}{np.sum((pred == 1) & (y[val] == 1)):>9}{np.sum((pred == 1) & (y[val] == 0)):>14}{loss:>11}")
```
```output
validation messages with a word never seen in ham training: 136   in spam training: 645
both at once (0 / 0): 72   neither: 66   of 775

alpha   errors  spam found  false alarms  log loss
0          39       63             6        inf
0.01       12       92             8      0.104
0.1        10       92             6      0.083
1          12       90             6      0.084
5          21       75             0      0.181
```

- **α = 0** is a disaster: most messages hold a word that spam training never saw, so spam gets probability 0.
- **α from 0.01 to 1** works well. Laplace smoothing means "pretend every word was seen α more times".
- **α = 5** drowns the evidence: all words look alike in both classes, and the model says "ham" more often.
  So **α is a setting to tune** on validation data.

**Quick check 5:** Why is `α = 5` worse than `α = 1` here? Look at the "spam found" column.

**Interview answer:**
> "Without smoothing, a word never seen in a class gives probability zero and wipes out the whole product. Laplace smoothing adds a small count alpha to every word. Too small leaves the problem, too large hides the evidence, so I tune it on validation data."

---

## 6. Gaussian Naive Bayes: numbers instead of words

For a numeric column, `P(x_i|c)` is a **normal curve** with the mean and variance of that column **inside class c**:

```text
P(x_i | c) = 1 ÷ √(2π σ²) × exp( −(x_i − μ)² ÷ (2 σ²) )          (μ = class mean, σ² = class variance)
```

**By hand, one column:** `mean radius` of breast cancer tumours. The positive class is **malignant**. In scikit-learn
target 0 is malignant, so we make `y = (target == 0)`. A new tumour has radius **15.0**.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.naive_bayes import GaussianNB

data = load_breast_cancer()
print("scikit-learn's classes 0 and 1:", data.target_names)
X, y = data.data, (data.target == 0).astype(int)                       # 1 = malignant = positive class
order = np.random.default_rng(42).permutation(len(y))
train = order[:398]
radius = X[train, list(data.feature_names).index("mean radius")]
score = {}
for c, name in [(0, "benign"), (1, "malignant")]:
    r = radius[y[train] == c]
    mean, var, prior = r.mean(), r.var(), len(r) / len(radius)
    pdf = np.exp(-(15.0 - mean) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)
    score[name] = prior * pdf
    print(f"{name:<10} rows {len(r):>3}  mean {mean:6.3f}  std {np.sqrt(var):5.3f}  prior {prior:.3f}  pdf at 15 {pdf:.4f}  prior x pdf {prior * pdf:.5f}")
print("by hand: P(malignant | radius = 15) =", round(score["malignant"] / sum(score.values()), 3))
one = GaussianNB(var_smoothing=0).fit(radius.reshape(-1, 1), y[train])
print("GaussianNB: P(malignant | radius = 15) =", round(one.predict_proba([[15.0]])[0, 1], 3))
```
```output
scikit-learn's classes 0 and 1: ['malignant' 'benign']
benign     rows 246  mean 12.054  std 1.748  prior 0.618  pdf at 15 0.0551  prior x pdf 0.03407
malignant  rows 152  mean 17.376  std 3.084  prior 0.382  pdf at 15 0.0961  prior x pdf 0.03671
by hand: P(malignant | radius = 15) = 0.519
GaussianNB: P(malignant | radius = 15) = 0.519
```

The malignant curve is wider and sits further right. At 15.0 the curves and priors nearly balance (0.519). `GaussianNB`
gives the same answer for this one column. With 30 columns it **multiplies** 30 such curves (adds their logs): the same
naive step. You will write that version in `practice.py`.

`var_smoothing` adds a small number to every variance, so a column that is constant inside a class cannot give `σ² = 0`.
It is **Laplace smoothing for numbers** (see [dataset practice, lesson 6](dataset_practice.md)).

**Quick check 6:** In Gaussian Naive Bayes, what numbers does training store?

**Interview answer:**
> "Gaussian Naive Bayes models each numeric column in each class as a normal curve. Training stores one mean and one variance per column per class, plus the class priors. The prediction multiplies the curves and the prior, which I do with logs."

---

## 7. New maths: the covariance matrix of a class, and LDA by hand

Naive Bayes keeps each column **alone**, but columns are often linked (Day 3). A **covariance matrix** `Σ` is a table of
**all** covariances of one class: the **variances** on the diagonal, and the covariance of each pair outside it.

```text
Σ = [ var(x1)      cov(x1, x2) ]        A big off-diagonal number means the cloud is tilted:
    [ cov(x1, x2)  var(x2)     ]        the two columns move together.
```

**The LDA score.** The log of a normal curve in many columns contains `−½ (x − μ)ᵀ Σ⁻¹ (x − μ)`: a **distance** from the
class mean, in units of the class's own spread and tilt (the squared **Mahalanobis** distance; `Σ⁻¹` is the inverse matrix, and
with `Σ = identity` it is the squared Euclidean distance of Day 23). **LDA assumes all classes share one `Σ`.** Then the terms
`xᵀΣ⁻¹x` and `ln|Σ|` are equal for every class and cancel. What is left is **straight** in `x`:

```text
δ_c(x) = xᵀ Σ⁻¹ μ_c  −  ½ μ_cᵀ Σ⁻¹ μ_c  +  ln P(c)           the class with the largest δ_c(x) wins
shared Σ = Σ over classes of (rows − class mean)ᵀ(rows − class mean)  ÷  (n − number of classes)
```

With two classes the log-odds are linear in `x`: the **same form as logistic regression** (Day 17), but LDA finds it by
**formulas** (means and one covariance), logistic regression by **iterations**, and it assumes less about `x`.

**By hand (made for practice).** Class 0: (1,1), (2,3), (3,2), mean (2,2). Class 1: (5,5), (6,7), (7,6), mean (6,6).
Both have the differences from the mean (−1,−1), (0,1), (1,0). New row **x = (4, 3)**.

```text
sums: x1: 1+0+1 = 2     x2: 1+1+0 = 2     cross: (−1)(−1) + 0·1 + 1·0 = 1          (in each class)
shared Σ = 2 × [[2, 1], [1, 2]] ÷ (6 − 2) = [[1, 0.5], [0.5, 1]]       det = 1 − 0.25 = 0.75
Σ⁻¹ = (1 ÷ 0.75) × [[1, −0.5], [−0.5, 1]] = [[1.3333, −0.6667], [−0.6667, 1.3333]]
Σ⁻¹μ_0 = (1.3333, 1.3333)     Σ⁻¹μ_1 = (4, 4)         ln P(c) = ln 0.5 = −0.6931 for both
δ_0 = 4×1.3333 + 3×1.3333 − ½ (2×1.3333 + 2×1.3333) − 0.6931 = 9.3333 − 2.6667 − 0.6931 = 5.9735
δ_1 = 4×4 + 3×4 − ½ (6×4 + 6×4) − 0.6931                  = 28 − 24 − 0.6931          = 3.3069
δ_0 is larger, so the answer is class 0: the row is nearer to the class-0 mean.
```

```python
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

A = np.array([[1, 1], [2, 3], [3, 2]], float)                 # class 0, made for practice
B = np.array([[5, 5], [6, 7], [7, 6]], float)                 # class 1
x = np.array([4.0, 3.0])
shared = (2 * np.cov(A.T) + 2 * np.cov(B.T)) / (6 - 2)
inverse = np.linalg.inv(shared)
print("covariance matrix of class 0:", np.cov(A.T).tolist(), "\ninverse of the shared one:", inverse.round(4).tolist())
delta = [x @ inverse @ m - 0.5 * m @ inverse @ m + np.log(0.5) for m in (A.mean(axis=0), B.mean(axis=0))]
print("delta_0 =", round(delta[0], 4), "  delta_1 =", round(delta[1], 4))
lda = LinearDiscriminantAnalysis().fit(np.vstack([A, B]), [0, 0, 0, 1, 1, 1])
print("sklearn decision_function:", round(lda.decision_function([x])[0], 4), "  delta_1 - delta_0 =", round(delta[1] - delta[0], 4),
      "  answer:", lda.predict([x])[0])
```
```output
covariance matrix of class 0: [[1.0, 0.5], [0.5, 1.0]]
inverse of the shared one: [[1.3333, -0.6667], [-0.6667, 1.3333]]
delta_0 = 5.9735   delta_1 = 3.3069
sklearn decision_function: -2.6667   delta_1 - delta_0 = -2.6667   answer: 0
```

**Quick check 7:** In a covariance matrix, what do the numbers on the diagonal mean?

**Interview answer:**
> "LDA models each class as a normal cloud with its own mean but one covariance matrix shared by all classes. Because the covariance is shared, the quadratic terms cancel, and the score is linear in the features, so the boundary is a straight line or plane. For two classes it has the same form as logistic regression, but it is fitted by formulas."

---

## 8. LDA and QDA on real data

**QDA** gives each class **its own** `Σ_c`. The terms `ln|Σ_c|` and `xᵀΣ_c⁻¹x` do **not** cancel any more. The score has
squares of `x`: the boundary is a **curve**.

```text
δ_c(x) = −½ ln|Σ_c|  −  ½ (x − μ_c)ᵀ Σ_c⁻¹ (x − μ_c)  +  ln P(c)
```

The price is the **number of values to estimate**. With d = 30 columns, a covariance matrix has 30 × 31 ÷ 2 = **465**
different numbers. Gaussian NB stores 2 × 30 means + 2 × 30 variances = **120** numbers. LDA stores 60 means + **465** (shared)
= **525**. QDA stores 60 + 2 × 465 = **990**, from only 152 malignant rows. We check our QDA formula on the scaled
breast cancer data (scaling does not change plain LDA or QDA answers, but it helps the numerics, and `reg_param` below needs it).

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)                                       # 1 = malignant
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
scaler = StandardScaler().fit(X[train])
Ztr, Zva, ytr = scaler.transform(X[train]), scaler.transform(X[val]), y[train]
mu = [Ztr[ytr == c].mean(axis=0) for c in (0, 1)]
log_prior = np.log([np.mean(ytr == 0), np.mean(ytr == 1)])
def softmax(s):
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)
def my_qda(Z, r):                                                   # r pulls each covariance toward the identity matrix
    scores = []
    for c in (0, 1):
        S = (1 - r) * np.cov(Ztr[ytr == c].T) + r * np.eye(30)
        diff = Z - mu[c]
        scores.append(-0.5 * np.linalg.slogdet(S)[1] - 0.5 * np.einsum("ij,jk,ik->i", diff, np.linalg.inv(S), diff) + log_prior[c])
    return softmax(np.column_stack(scores))
print("my QDA = sklearn QDA (reg_param 0.1):",
      bool(np.abs(my_qda(Zva, 0.1) - QuadraticDiscriminantAnalysis(reg_param=0.1).fit(Ztr, ytr).predict_proba(Zva)).max() < 1e-8))
try:
    QuadraticDiscriminantAnalysis().fit(Ztr, ytr)
except Exception as problem:
    print("plain QDA:", type(problem).__name__, "- smallest variance in the benign class:",
          f"{np.linalg.eigvalsh(np.cov(Ztr[ytr == 0].T)).min():.1e}", "(sklearn's tol is 1e-4)")
models = [("Gaussian NB", GaussianNB()), ("LDA", LinearDiscriminantAnalysis()),
          ("QDA, tol=1e-8", QuadraticDiscriminantAnalysis(tol=1e-8)),
          ("QDA, reg_param=0.1", QuadraticDiscriminantAnalysis(reg_param=0.1)),
          ("logistic regression", LogisticRegression(max_iter=1000))]
print(f"\n{'model':<22}{'train errors':>13}{'val errors':>11}{'malignant found':>17}{'false alarms':>13}{'log loss':>9}")
for name, model in models:
    model.fit(Ztr, ytr)
    pred, p = model.predict(Zva), model.predict_proba(Zva)[:, 1]
    print(f"{name:<22}{np.sum(model.predict(Ztr) != ytr):>13}{np.sum(pred != y[val]):>11}"
          f"{np.sum((pred == 1) & (y[val] == 1)):>13} of {y[val].sum()}{np.sum((pred == 1) & (y[val] == 0)):>11}"
          f"{log_loss(y[val], np.clip(p, 1e-15, 1 - 1e-15)):>11.3f}")
```
```output
my QDA = sklearn QDA (reg_param 0.1): True
plain QDA: LinAlgError - smallest variance in the benign class: 2.9e-05 (sklearn's tol is 1e-4)

model                  train errors val errors  malignant found false alarms log loss
Gaussian NB                      23          4           27 of 29          2      0.528
LDA                              12          5           25 of 29          1      0.162
QDA, tol=1e-8                     9          5           28 of 29          4      0.645
QDA, reg_param=0.1               11          3           27 of 29          1      0.082
logistic regression               5          2           27 of 29          0      0.111
```

- Our QDA **equals** scikit-learn's. `reg_param = r` means `Σ_c → (1 − r)·Σ_c + r·I`.
- **Plain QDA stops.** `radius`, `perimeter` and `area` are almost copies of each other, so one direction in the benign
  class has a tiny variance (below `tol`): `Σ_c` is nearly **singular** and cannot be inverted safely. We lowered `tol` for
  one row of the table, and we shrink toward the identity with `reg_param`.
- **QDA with no shrinking** has the fewest training errors of the generative models (9) but the **worst log loss** (0.645):
  with 990 numbers to estimate it is sure and wrong. **Shrinking** (`reg_param = 0.1`) gives the best log loss in the table (0.082).
- On 85 validation rows the error counts are close (one row is 1.2 points): do not rank by 1 or 2 rows. Logistic regression (Day 18) is in the table for comparison.

![Decision boundaries of Gaussian NB, LDA and QDA on two features](plots/boundaries.png)

The picture uses two columns (`worst area`, `worst concave points`). LDA draws **one straight line**. Gaussian NB and QDA
draw a curve, because the malignant class is **wider** than the benign class.

**Quick check 8:** Why does QDA need more training rows than LDA?

**Interview answer:**
> "QDA estimates a separate covariance matrix for each class, so it has many more parameters than LDA. With few rows or many correlated columns the matrices are unstable, so I use regularization such as reg_param, or I choose LDA."

---

## 9. When does LDA beat QDA?

A **simulation** (made for practice) answers it, because we know the true recipe and can draw 100 new training sets. Two
classes, 4 columns. In test 1 both classes have the **same** shape. In test 2, class 1 has different variances (3, 0.3,
3, 0.3). We measure the error on 40,000 new rows.

```python
import warnings

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
warnings.filterwarnings("ignore")
shift = np.array([1.2, 1.2, 0.0, 0.0])
def draw(rng, n, same):
    other = np.eye(4) if same else np.diag([3.0, 0.3, 3.0, 0.3])
    return (np.vstack([rng.multivariate_normal(np.zeros(4), np.eye(4), n), rng.multivariate_normal(shift, other, n)]),
            np.r_[np.zeros(n), np.ones(n)])
print("shapes     rows per class   LDA error   QDA error")
for same in (True, False):
    Xnew, ynew = draw(np.random.default_rng(999), 20000, same)
    for n in [8, 20, 100, 1000]:
        error = {"lda": [], "qda": []}
        for run in range(100):
            X, y = draw(np.random.default_rng(1000 + run), n, same)
            error["lda"].append(np.mean(LinearDiscriminantAnalysis().fit(X, y).predict(Xnew) != ynew))
            error["qda"].append(np.mean(QuadraticDiscriminantAnalysis().fit(X, y).predict(Xnew) != ynew))
        print(f"{'same' if same else 'different':<11}{n:>10}{np.mean(error['lda']):>14.3f}{np.mean(error['qda']):>12.3f}")
```
```output
shapes     rows per class   LDA error   QDA error
same                8         0.262       0.329
same               20         0.223       0.250
same              100         0.203       0.208
same             1000         0.198       0.198
different           8         0.254       0.250
different          20         0.213       0.173
different         100         0.192       0.144
different        1000         0.188       0.138
```

![Error of LDA and QDA against the number of training rows, for same and different class shapes](plots/lda_vs_qda.png)

- **Same shape:** LDA is **better with few rows** (0.262 against 0.329 with 8 rows per class). With 1,000 rows they are equal.
- **Different shapes:** QDA wins once there are enough rows (0.173 against 0.213 with 20; 0.138 against 0.188 with 1,000).
  LDA stops improving because a straight boundary **cannot** be right: that is **bias** (Day 13). With 8 rows they are equal.
- So: **LDA** with few rows or alike shapes; **QDA** with many rows and clearly different spreads. Check the class covariance matrices.

**Quick check 9:** With 8 rows per class and different shapes, which is better: LDA or QDA? (See the table.)

**Interview answer:**
> "LDA has fewer parameters, so it has lower variance and wins with little data or when the classes share a similar shape. QDA has lower bias when the classes have different covariances, so it wins when there is enough data. It is the bias and variance trade-off again."

---

## 10. The improve ladder (SMS spam)

One change at a time, on the same 775 validation rows. For each rung we try `α` in 0.01, 0.03, 0.1, 0.3, 1, 3 and keep
the one with the **lowest validation log loss**. We also pick the final model by log loss, and we say so before the
table is shown: log loss uses the whole probability, so it is less noisy than counting 775 answers.

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import average_precision_score, log_loss
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("datasets/sms_spam.csv").drop_duplicates().reset_index(drop=True)
text, y = df["text"].to_numpy(), (df["label"] == "spam").astype(int).to_numpy()
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
def score(vectorizer, model_class, alpha):
    vectorizer.fit(text[train])
    model = model_class(alpha=alpha).fit(vectorizer.transform(text[train]), y[train])
    p = model.predict_proba(vectorizer.transform(text[val]))[:, 1]
    pred = (p > 0.5).astype(int)
    return (alpha, int(np.sum(pred != y[val])), int(np.sum((pred == 1) & (y[val] == 1))), log_loss(y[val], p),
            average_precision_score(y[val], p))
grid = [0.01, 0.03, 0.1, 0.3, 1, 3]
print(f"{'rung':<32}{'alpha':>6}{'errors':>7}{'spam found':>11}{'log loss':>9}{'PR-AUC':>8}")
print(f"{'V0 always ham':<32}{'-':>6}{y[val].sum():>7}{0:>8}/{y[val].sum()}")
rungs = [("V2 counts, Laplace alpha = 1", CountVectorizer(), MultinomialNB, [1]),
         ("V3 counts, tuned alpha", CountVectorizer(), MultinomialNB, grid),
         ("V4 TF-IDF, alpha = 1", TfidfVectorizer(), MultinomialNB, [1]),
         ("V5 TF-IDF, tuned alpha", TfidfVectorizer(), MultinomialNB, grid)]
for name, vectorizer, model_class, alphas in rungs:
    alpha, errors, found, loss, ap = min((score(vectorizer, model_class, al) for al in alphas), key=lambda r: r[3])
    print(f"{name:<32}{alpha:>6}{errors:>7}{found:>8}/{y[val].sum()}{loss:>9.3f}{ap:>8.3f}")
```
```output
rung                             alpha errors spam found log loss  PR-AUC
V0 always ham                        -     96       0/96
V2 counts, Laplace alpha = 1         1     12      90/96    0.084   0.963
V3 counts, tuned alpha             0.3     11      91/96    0.079   0.971
V4 TF-IDF, alpha = 1                 1     39      57/96    0.128   0.942
V5 TF-IDF, tuned alpha            0.03      9      89/96    0.050   0.973
```

V1 ("no smoothing") was section 5; its log loss is infinite, so it is not in this table. TF-IDF at α = 1 is worse because
its numbers are much smaller than counts, so the same α smooths far more ([dataset practice, lesson 2](dataset_practice.md)
measures it). **V5** has the best log loss. Between V2, V3 and V5 the error counts differ by 1 to 3 messages: noise-sized.

**Quick check 10:** TF-IDF at α = 1 is much worse than counts at α = 1. Why does tuning α fix it?

**Interview answer:**
> "I change one thing at a time and score it on the same validation set. Smoothing was essential, TF-IDF helped the log loss once I retuned alpha, and the other differences were a few messages. I pick the final model by a rule I set before looking, here the lowest log loss."

---

## 11. Measure and error analysis

Our final model is **V5: TF-IDF and `MultinomialNB`, α = 0.03**. **TF-IDF** (term frequency times inverse document frequency) replaces a count by a weight: a word counts
**more** when it is **rare** (`IDF` = log of N ÷ the number of messages with the word, plus small extra terms in
scikit-learn), and each message has length 1. We measure with the Day 20 tools, then look at **every wrong message**. A word adds
`weight × log(θ_spam ÷ θ_ham)` to the log-odds of spam. (Phone numbers are hidden.)

```python
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import MultinomialNB
df = pd.read_csv("datasets/sms_spam.csv").drop_duplicates().reset_index(drop=True)
text, y = df["text"].to_numpy(), (df["label"] == "spam").astype(int).to_numpy()
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
vec = TfidfVectorizer().fit(text[train])
model = MultinomialNB(alpha=0.03).fit(vec.transform(text[train]), y[train])
Xva = vec.transform(text[val])
p = model.predict_proba(Xva)[:, 1]
pred = (p > 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y[val], pred).ravel()
print(f"TP {tp}  FN {fn}  FP {fp}  TN {tn}   accuracy {(tp + tn) / len(val):.3f}   recall {tp / (tp + fn):.3f}   precision {tp / (tp + fp):.3f}")
words = np.array(vec.get_feature_names_out())
ratio = model.feature_log_prob_[1] - model.feature_log_prob_[0]
print("log prior ratio, ln P(spam) - ln P(ham):", round(model.class_log_prior_[1] - model.class_log_prior_[0], 2))
for i in np.flatnonzero(pred != y[val]):
    row = Xva[i].toarray().ravel()
    here = np.flatnonzero(row)                                       # the words that are in this message
    push = (row * ratio)[here]                                       # what each word adds to the log-odds of spam
    up = [words[here[j]] for j in np.argsort(push)[::-1][:2] if push[j] > 0]
    down = [words[here[j]] for j in np.argsort(push)[:2] if push[j] < 0]
    shown = re.sub(r"\d{7,}", "<number>", text[val[i]])[:46]
    print(f"{'spam' if y[val][i] else 'ham ':<5}P(spam) {p[i]:.3f}  spam-ward {up}  ham-ward {down}  | {shown}")
```
```output
TP 89  FN 7  FP 2  TN 677   accuracy 0.988   recall 0.927   precision 0.978
log prior ratio, ln P(spam) - ln P(ham): -1.95
spam P(spam) 0.277  spam-ward ['club', 'reply']  ham-ward ['leave', 'met']  | Am new 2 club & dont fink we met yet Will B gr
spam P(spam) 0.002  spam-ward ['call', 'your']  ham-ward ['missed', 'let']  | Sorry I missed your call let's talk when you h
ham  P(spam) 0.970  spam-ward ['july', '26th']  ham-ward ['of']  | 26th OF JULY
spam P(spam) 0.017  spam-ward ['won', 'number']  ham-ward ['wot', 'do']  | Money i have won wining number 946 wot do i do
spam P(spam) 0.159  spam-ward ['150p', 'com']  ham-ward ['home', 'its']  | Hi babe its Jordan, how r u? Im home from abro
spam P(spam) 0.158  spam-ward ['minmobsmorelkpobox177hp51fl', 'hubby']  ham-ward ['leave', 'hotel']  | Hi its LUCY Hubby at meetins all day Fri & I w
ham  P(spam) 0.516  spam-ward ['sms', 'chat']  ham-ward ['me']  | K k:) sms chat with me.
spam P(spam) 0.002  spam-ward ['user', 'asap']  ham-ward ['down', 'put']  | Hello. We need some posh birds and chaps to us
spam P(spam) 0.437  spam-ward ['voucher', 'claim']  ham-ward ['class', 'when']  | Dear Voucher Holder 2 claim your 1st class air
```

![The words with the strongest evidence for spam or for ham](plots/spam_words.png)

- **7 spam messages were missed.** Most read like **chat between friends** ("Hi babe ...", "Hi its ..."), so their words
  are mostly ham words. The model cannot see the intent.
- **2 false alarms.** One is **12 characters long** ("26th OF JULY"): its two words point to spam and decide everything.
  With **very few words**, one or two words carry all the evidence.
- The log prior ratio is **−1.95**: before any word, the model leans to ham (spam is 1 message in 8).
- In the picture, `claim`, `prize` and `www` point to spam. `lt` and `gt` point to ham only because many ham messages contain
  the HTML code `&lt;#&gt;`: a **habit of this data**, not a meaning.

**Quick check 11:** Why is a false alarm on a 12-character message not a surprise?

**Interview answer:**
> "I look at the wrong messages and the words that pushed the score. Missed spam looks like normal chat, and false alarms are very short messages where one or two words decide. The model cannot understand meaning, so more data, other features or another model would be needed."

---

## 12. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `MultinomialNB` | word counts per class | text counts, TF-IDF | tune `alpha`; features must not be negative |
| `BernoulliNB` | word there or not | short texts, yes/no columns | it also learns from **absent** words |
| `GaussianNB` | a normal curve per column per class | numeric columns | `var_smoothing` is relative to the largest variance |
| `LinearDiscriminantAnalysis` | LDA, also reduces dimensions | few rows, normal-like classes | one shared covariance |
| `QuadraticDiscriminantAnalysis` | QDA | many rows, different spreads | stops on a singular covariance: use `reg_param` |
| `CountVectorizer`, `TfidfVectorizer` | text to a sparse table | text | fit on **training** messages only |

---

## 13. Common mistakes, summary and "Done when"

**Common mistakes:** no smoothing; a vocabulary learned on all rows; duplicate messages on both sides of the split; reading
Naive Bayes probabilities as exact; LDA when the class shapes clearly differ; QDA with few rows or near-copy columns.

| Idea | One line |
|---|---|
| Generative model | learn `P(x\|c)` and `P(c)`, then use Bayes' rule |
| Naive Bayes | features independent given the class; train by counting; add logs |
| Laplace smoothing | `(count + α) ÷ (N + α·V)`; no word gets probability 0; tune α |
| Gaussian NB, covariance matrix | one normal curve per column per class; variances on the diagonal, covariances outside it |
| LDA | one shared covariance; straight boundary; few parameters |
| QDA | one covariance per class; curved boundary; needs more rows |
| LDA vs QDA | few rows or alike shapes: LDA. Many rows and different shapes: QDA |

**Done when:** you can compute a spam probability by hand with and without smoothing, and say when LDA beats QDA,
without notes.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
Day 25 draws the boundary with the widest margin.
