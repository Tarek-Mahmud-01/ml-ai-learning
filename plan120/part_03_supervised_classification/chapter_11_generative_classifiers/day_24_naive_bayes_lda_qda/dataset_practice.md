# Day 24 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. All choices use **training and validation** rows only.

| Data | One row is... | From |
|---|---|---|
| `datasets/sms_spam.csv` | one text message, `ham` or `spam` (positive class = spam). 5,574 rows, 5,171 after removing exact copies | SMS Spam Collection, UCI (CC BY 4.0) |
| breast cancer | one tumour sample (positive class = malignant) | built into scikit-learn |
| wine | one wine, 3 grape types | built into scikit-learn |

---

## Lesson 1 — A word that is there, or a word that is counted (Bernoulli)
`BernoulliNB` looks only at "is the word in the message, yes or no", and it also learns from the words that are **absent**.
**Predict:** with the same `α`, does it do better or worse than `MultinomialNB` on counts?

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import log_loss
from sklearn.naive_bayes import BernoulliNB, MultinomialNB

df = pd.read_csv("datasets/sms_spam.csv").drop_duplicates().reset_index(drop=True)
text, y = df["text"].to_numpy(), (df["label"] == "spam").astype(int).to_numpy()
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
binary = CountVectorizer(binary=True).fit(text[train])             # 1 if the word is there, 0 if not
Xtr, Xva = binary.transform(text[train]), binary.transform(text[val])
counts = CountVectorizer().fit(text[train])
print("model                 alpha  errors  spam found  false alarms  log loss")
for name, model, A, B in [("MultinomialNB counts", MultinomialNB, counts.transform(text[train]), counts.transform(text[val])),
                          ("BernoulliNB present", BernoulliNB, Xtr, Xva)]:
    for alpha in [0.03, 0.1, 1]:
        p = model(alpha=alpha).fit(A, y[train]).predict_proba(B)[:, 1]
        pred = (p > 0.5).astype(int)
        print(f"{name:<22}{alpha:<7}{np.sum(pred != y[val]):>5}{np.sum((pred == 1) & (y[val] == 1)):>10}"
              f"{np.sum((pred == 1) & (y[val] == 0)):>14}{log_loss(y[val], p):>11.3f}")
```

<details><summary>Check after you try</summary>

| Model | α | Errors | Spam found (of 96) | False alarms | Log loss |
|---|---|---|---|---|---|
| Multinomial, counts | 0.03 | 12 | 92 | 8 | 0.092 |
| Multinomial, counts | 0.1 | 10 | 92 | 6 | 0.083 |
| Multinomial, counts | 1 | 12 | 90 | 6 | 0.084 |
| Bernoulli, word there or not | 0.03 | 6 | 92 | 2 | 0.080 |
| Bernoulli, word there or not | 0.1 | 8 | 89 | 1 | 0.080 |
| Bernoulli, word there or not | 1 | 18 | 79 | 1 | 0.228 |

The best Bernoulli model (α = 0.03) makes **6** errors, the best Multinomial model (α = 0.1) makes **10**. Bernoulli has
fewer false alarms (2 against 6) and the same log loss (0.080 against 0.083). For short messages, "is the word there" works
as well as counting. But 4 messages in 775 is a small difference. Bernoulli reacts more to `α`: at α = 1 it finds only 79 spam.
</details>

---

## Lesson 2 — TF-IDF changes the size of the numbers
In the lesson, TF-IDF at `α = 1` was much worse than counts at `α = 1`. **Predict:** the numbers in a TF-IDF table are
about how many times smaller than counts? Then, which `α` on TF-IDF smooths about as much as `α = 1` on counts?

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import log_loss
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("datasets/sms_spam.csv").drop_duplicates().reset_index(drop=True)
text, y = df["text"].to_numpy(), (df["label"] == "spam").astype(int).to_numpy()
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
spam_rows = text[train][y[train] == 1]
total_counts = CountVectorizer().fit(text[train]).transform(spam_rows).sum()
total_tfidf = TfidfVectorizer().fit(text[train]).transform(spam_rows).sum()
print(f"spam training messages: sum of counts {total_counts}, sum of TF-IDF values {total_tfidf:.1f}, ratio {total_counts / total_tfidf:.2f}")
tfidf = TfidfVectorizer().fit(text[train])
Xtr, Xva = tfidf.transform(text[train]), tfidf.transform(text[val])
print("TF-IDF alpha   errors  spam found  log loss")
for alpha in [1, 0.5, 0.19, 0.1, 0.03]:
    p = MultinomialNB(alpha=alpha).fit(Xtr, y[train]).predict_proba(Xva)[:, 1]
    pred = (p > 0.5).astype(int)
    print(f"{alpha:<14}{np.sum(pred != y[val]):>6}{np.sum((pred == 1) & (y[val] == 1)):>10}{log_loss(y[val], p):>11.3f}")
```

<details><summary>Check after you try</summary>

The sum of the counts is **10,440** and the sum of the TF-IDF values is **1,968.1**: the TF-IDF numbers are **5.3 times
smaller**. So `α = 1 ÷ 5.3 = 0.19` on TF-IDF smooths about as much as `α = 1` on counts. At 0.19 the model finds 83 spam
(14 errors), much nearer to counts at `α = 1` (90 found, 12 errors) than TF-IDF at `α = 1` is. At `α = 1` the TF-IDF model finds only **57** of 96. The best
results are at 0.03 and 0.1 (9 errors, log loss 0.050 and 0.054). **`α` is relative to the size of the numbers: when you
change the features, tune `α` again.**
</details>

---

## Lesson 3 — LDA or logistic regression when rows are few?
LDA must estimate a covariance matrix. **Predict:** with few rows, is plain LDA better or worse than logistic regression?
We use the 10 `mean ...` columns of the breast cancer data (scaled with the rows we use). We repeat 100 times: pick `m` random
training rows (at least 3 of each class), fit the models, count the errors on the 85 validation rows. `shrinkage="auto"` pulls
the covariance estimate toward a simpler one (like `reg_param` for QDA). Scikit-learn's logistic regression has an L2 penalty by default.

```python
import warnings

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
data = load_breast_cancer()
X, y = data.data[:, :10], (data.target == 0).astype(int)              # the 10 "mean ..." columns; 1 = malignant
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
print("training rows m   LDA   LDA with shrinkage   logistic regression   (mean errors of 100 runs, 85 validation rows)")
for m in [15, 30, 60, 120, 398]:
    errors = {"lda": [], "shrunk": [], "lr": []}
    for run in range(100):
        pick = np.random.default_rng(run).choice(train, m, replace=False)
        if min(np.sum(y[pick] == 0), np.sum(y[pick] == 1)) < 3:
            continue
        scaler = StandardScaler().fit(X[pick])
        A, B = scaler.transform(X[pick]), scaler.transform(X[val])
        errors["lda"].append(np.sum(LinearDiscriminantAnalysis().fit(A, y[pick]).predict(B) != y[val]))
        shrunk = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(A, y[pick])
        errors["shrunk"].append(np.sum(shrunk.predict(B) != y[val]))
        errors["lr"].append(np.sum(LogisticRegression(max_iter=1000).fit(A, y[pick]).predict(B) != y[val]))
    print(f"{m:>15}{np.mean(errors['lda']):>8.2f}{np.mean(errors['shrunk']):>15.2f}{np.mean(errors['lr']):>22.2f}")
```

<details><summary>Check after you try</summary>

With 15 training rows, plain LDA makes **17.83** errors on the 85 validation rows, and logistic regression **7.55**. LDA is
worse at every `m` below 398. The reason: 10 columns need a 10 × 10 covariance matrix (55 different numbers), and 15 rows
estimate it badly. **LDA with shrinkage** falls to 7.75, close to logistic regression. With all 398 rows the three models make
the same 4 errors. So "LDA needs less data" is **not** true for plain LDA here: the covariance estimate is its weak point.
(Logistic regression also has an L2 penalty by default, which helps it with few rows.)
</details>

---

## Lesson 4 — Three classes: wine
All the models work with more than two classes. **Predict:** do Gaussian NB, LDA and QDA make many mistakes on wine? Which has the
smallest log loss?

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
scaler = StandardScaler().fit(X[train])
Xtr, Xva = scaler.transform(X[train]), scaler.transform(X[val])
print("rows:", n, " train:", len(train), " validation:", len(val), " class counts in train:", np.bincount(y[train]))
for name, model in [("Gaussian NB", GaussianNB()), ("LDA", LinearDiscriminantAnalysis()), ("QDA", QuadraticDiscriminantAnalysis()),
                    ("QDA reg_param=0.3", QuadraticDiscriminantAnalysis(reg_param=0.3)), ("logistic regression", LogisticRegression(max_iter=1000))]:
    model.fit(Xtr, y[train])
    p = np.clip(model.predict_proba(Xva), 1e-15, 1)
    print(f"{name:<20} train errors {np.sum(model.predict(Xtr) != y[train])}  validation errors {np.sum(model.predict(Xva) != y[val])}  log loss {log_loss(y[val], p):.3f}")
```

<details><summary>Check after you try</summary>

| Model | Train errors | Validation errors | Log loss |
|---|---|---|---|
| Gaussian NB | 2 | 1 | 0.106 |
| LDA | 0 | 2 | 0.103 |
| QDA | 0 | 1 | 0.097 |
| QDA, reg_param = 0.3 | 1 | 0 | 0.042 |
| logistic regression | 0 | 0 | 0.045 |

Wine is easy: every model makes 0 to 2 errors on the 26 validation rows (**one row is 3.8 points**), so the differences in
errors are not evidence. The log loss is lowest for QDA with `reg_param = 0.3` (0.042), then logistic regression (0.045).
Plain LDA and QDA are close (0.103 and 0.097). With only 32 to 57 rows per class and 13 columns, a little shrinking helps QDA.
</details>

---

## Lesson 5 — The prior is a dial
Spam is 1 message in 8, so the model starts with a prior that leans to ham. We can change it with `class_prior`.
**Predict:** if we set the prior to 50 % spam and 50 % ham, what happens to the spam found and to the false alarms?

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

df = pd.read_csv("datasets/sms_spam.csv").drop_duplicates().reset_index(drop=True)
text, y = df["text"].to_numpy(), (df["label"] == "spam").astype(int).to_numpy()
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
vec = TfidfVectorizer().fit(text[train])
Xtr, Xva = vec.transform(text[train]), vec.transform(text[val])
print("share of spam in the prior   errors  spam found (of 96)  false alarms")
for share in [0.05, 0.12, 0.25, 0.5, 0.7]:
    model = MultinomialNB(alpha=0.03, class_prior=[1 - share, share]).fit(Xtr, y[train])
    pred = model.predict(Xva)
    print(f"{share:<29}{np.sum(pred != y[val]):>6}{np.sum((pred == 1) & (y[val] == 1)):>14}{np.sum((pred == 1) & (y[val] == 0)):>14}")
print("share of spam in the training rows:", round(y[train].mean(), 3))
```

<details><summary>Check after you try</summary>

| Prior of spam | Errors | Spam found (of 96) | False alarms |
|---|---|---|---|
| 0.05 | 11 | 86 | 1 |
| 0.12 | 9 | 89 | 2 |
| 0.25 | 13 | 90 | 7 |
| 0.5 | 19 | 93 | 16 |
| 0.7 | 34 | 93 | 31 |

The share in the training rows is 0.125. A prior of 0.5 finds only **4** more spam (93 against 89) and adds **14** false alarms.
Up to 0.7, at least 3 spam messages are never found: their words look like ham. The prior works like a **threshold**
(Day 22): choose it from the cost of the two mistakes, on validation data.
</details>

---

## Lesson 6 — `var_smoothing` in Gaussian Naive Bayes
`GaussianNB` adds `var_smoothing × (the largest variance of any column)` to every variance. In breast cancer, one column
(`area`) has a huge variance, so the added number is big for the small columns. **Predict:** does a larger `var_smoothing` help or hurt?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import log_loss
from sklearn.naive_bayes import GaussianNB

X, target = load_breast_cancer(return_X_y=True)
y = (target == 0).astype(int)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
print("largest variance of a column (training rows):", round(X[train].var(axis=0).max(), 1),
      "  smallest:", f"{X[train].var(axis=0).min():.1e}")
print("var_smoothing   errors  log loss")
for smoothing in [0, 1e-9, 1e-6, 1e-4, 1e-2, 1]:
    p = GaussianNB(var_smoothing=smoothing).fit(X[train], y[train]).predict_proba(X[val])[:, 1]
    print(f"{smoothing:<16g}{np.sum((p > 0.5).astype(int) != y[val]):>5}{log_loss(y[val], np.clip(p, 1e-15, 1 - 1e-15)):>10.3f}")
```

<details><summary>Check after you try</summary>

The largest variance is 339,779 (a column with big numbers, `area`) and the smallest is 7.5e-06. The default
`1e-9` adds 1e-9 × 339,779 = **0.00034** to every variance. That is about **45 times** the smallest variance. The default
(3 errors, log loss 0.366) is better than no smoothing (4 errors, 0.528), but 1e-6 is already much worse (10 errors, 0.845),
and big values stay bad (1: 15 errors, 0.399). So `var_smoothing` matters, and it depends on the scale of your columns.
On scaled columns the largest variance is about 1, so the default adds almost nothing (the Gaussian NB row in lesson
section 8 equals `var_smoothing = 0`).
</details>

---

## Lesson 7 — Too sure, and the copies we removed
Naive Bayes multiplies many evidence terms that are **not** really independent, so its probabilities are often too
extreme. **Predict:** among the validation messages that get a spam probability below 0.0001 ("almost impossible"), how many
are really spam? Then: if we had **not** removed the exact copies, how many validation messages would have a copy in the training set?

```python
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

raw = pd.read_csv("datasets/sms_spam.csv")
df = raw.drop_duplicates().reset_index(drop=True)
text, y = df["text"].to_numpy(), (df["label"] == "spam").astype(int).to_numpy()
n, order = len(y), np.random.default_rng(42).permutation(len(y))
a, b = int(0.70 * n), int(0.70 * n) + int(0.15 * n)
train, val = order[:a], order[a:b]
cv = CountVectorizer().fit(text[train])
p = MultinomialNB(alpha=1).fit(cv.transform(text[train]), y[train]).predict_proba(cv.transform(text[val]))[:, 1]
print("P(spam) from ... to ...   messages   really spam   mean P(spam)")
edges = [0, 1e-4, 0.01, 0.1, 0.5, 0.9, 0.99, 0.9999, 1.0001]
for low, high in zip(edges[:-1], edges[1:]):
    inside = (p >= low) & (p < high)
    print(f"{low:>9g} to {min(high, 1):<9g}{inside.sum():>8}{y[val][inside].sum():>14}{p[inside].mean():>14.4f}")

# the same split on the file WITH the copies
m, order2 = len(raw), np.random.default_rng(42).permutation(len(raw))
tr2, va2 = order2[:int(0.70 * m)], order2[int(0.70 * m):int(0.70 * m) + int(0.15 * m)]
in_train = set(raw["text"].iloc[tr2])
print("with the copies kept: validation messages", len(va2), " whose exact text is also in training:", sum(t in in_train for t in raw["text"].iloc[va2]))
```

<details><summary>Check after you try</summary>

| P(spam) from ... to ... | Messages | Really spam | Mean P(spam) |
|---|---|---|---|
| 0 to 0.0001 | 440 | 3 | 0.0000 |
| 0.0001 to 0.01 | 180 | 1 | 0.0017 |
| 0.01 to 0.1 | 44 | 1 | 0.0297 |
| 0.1 to 0.5 | 15 | 1 | 0.1719 |
| 0.5 to 0.9 | 11 | 5 | 0.7124 |
| 0.9 to 0.99 | 3 | 3 | 0.9409 |
| 0.99 to 0.9999 | 5 | 5 | 0.9993 |
| 0.9999 to 1 | 77 | 77 | 1.0000 |

The first row is "less than 1 in 10,000", but **3 of 440** messages (0.7 %) are spam. The second row says 0.17 % on average
and 1 of 180 (0.6 %) is spam. So the extreme probabilities are **too extreme**. In the high rows every message is spam.
The groups are small, so do not read too much from one row. Calibration is the topic of Day 22.
**The copies:** with the copies kept, **67 of the 836** validation messages (8 %) have an exact copy in the training rows.
The model would get them right by memory, and the score would look better than it is.
</details>

---

## Final task — advise a manager
A manager says: **"Naive Bayes got 98.8 % on the SMS data. Put it in our phone app: it will move spam to a hidden folder."**

Write 4 sentences:
1. What does the 98.8 % tell us? Compare it with the baseline, and use the number of spam messages found.
2. What is worse here: a missed spam or a good message in the hidden folder? What would you change?
3. Why might the real accuracy be lower than on our validation rows? (Think about who wrote the messages and when.)
4. What would you check or try next?

Put your answer in [results_log.md](results_log.md).
