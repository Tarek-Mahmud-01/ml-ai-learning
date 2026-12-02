# Day 16 — Practice by topic with real datasets

[← Chapter page](../README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder. The blocks use **training rows only**, except lessons 8 and 10, which also use
validation rows. The test rows are not used.

| Dataset | One row is... | From |
|---|---|---|
| `datasets/spambase.csv` | one email, described by word and character counts | Spambase (UCI) |

A `word_freq_...` column is the **percent of the words** in the email that are that word. Here we only ask
"is it there?" (`> 0`).

---

## Lesson 1 — The "or" rule on real emails
**Predict:** P(free) is about 0.27 and P(money) is about 0.16. Is P(free **or** money) about 0.43?

```python
import numpy as np
import pandas as pd

mail = pd.read_csv("datasets/spambase.csv")
train = mail.iloc[np.random.default_rng(42).permutation(len(mail))[:3220]]
free, money = train["word_freq_free"] > 0, train["word_freq_money"] > 0
both = (free & money).mean()
print(round(free.mean(), 4), round(money.mean(), 4), round(both, 4))
print("rule:    ", round(free.mean() + money.mean() - both, 4))
print("counting:", round((free | money).mean(), 4))
```

<details><summary>Check after you try</summary>

No. It is **0.3342**. The simple sum 0.2739 + 0.1599 = 0.4338 counts the emails with **both** words twice.
Subtract P(both) = 0.0997, and the rule agrees with counting.
</details>

---

## Lesson 2 — Two different questions
**Predict:** how large are P("george" | spam) and P(spam | "george")?

```python
import numpy as np
import pandas as pd

mail = pd.read_csv("datasets/spambase.csv")
train = mail.iloc[np.random.default_rng(42).permutation(len(mail))[:3220]]
george, spam = train["word_freq_george"] > 0, train["class"] == 1
print("emails with george:", george.sum(), " spam among them:", (george & spam).sum())
print("P(george | spam)     =", round(george[spam].mean(), 4))
print("P(george | not spam) =", round(george[~spam].mean(), 4))
print("P(spam | george)     =", round(spam[george].mean(), 4))
```

<details><summary>Check after you try</summary>

556 training emails contain "george", and only 6 of them are spam. So P(george | spam) = **0.0048** and
P(spam | george) = **0.0108**. Both are small here, but they are different numbers with different bottoms
(1,262 spam emails and 556 emails with the word). In not-spam emails the word appears in **28%**.
</details>

---

## Lesson 3 — Are two words independent?
**Predict:** do "free" and "money" appear together as often as independence says? Also check **inside** each class.

```python
import numpy as np
import pandas as pd

mail = pd.read_csv("datasets/spambase.csv")
train = mail.iloc[np.random.default_rng(42).permutation(len(mail))[:3220]]
groups = [("all emails", train), ("spam only", train[train["class"] == 1]),
          ("real only", train[train["class"] == 0])]
for name, g in groups:
    free, money = g["word_freq_free"] > 0, g["word_freq_money"] > 0
    print(f"{name:<11} if independent: {free.mean() * money.mean():.4f}   really together: {(free & money).mean():.4f}")
```

<details><summary>Check after you try</summary>

| Group | If independent | Really together |
|---|---|---|
| all emails | 0.0438 | 0.0997 (about 2 times more) |
| spam only | 0.2123 | 0.2441 (a little more) |
| real only | 0.0017 | 0.0066 (about 4 times more) |

The words are **not** independent, even inside a class. The Bayes filter of the lesson assumes that they are.
</details>

---

## Lesson 4 — Bayes with another word, and another prior
**Predict:** the word is "remove". With a prior of only 5% spam, is an email with "remove" still probably spam?

```python
import numpy as np
import pandas as pd

mail = pd.read_csv("datasets/spambase.csv")
train = mail.iloc[np.random.default_rng(42).permutation(len(mail))[:3220]]
has, spam = train["word_freq_remove"] > 0, train["class"] == 1
if_spam, if_not = has[spam].mean(), has[~spam].mean()
print("likelihoods:", round(if_spam, 4), round(if_not, 4))
for prior in [spam.mean(), 0.05]:
    posterior = if_spam * prior / (if_spam * prior + if_not * (1 - prior))
    print(f"prior {prior:.3f} -> posterior {posterior:.4f}")
print("check by counting:", round(spam[has].mean(), 4))
```

<details><summary>Check after you try</summary>

"remove" is in 41.4% of spam and 1.7% of real mail. With the training prior the posterior is **0.9405**, the same
as counting. With a 5% prior it is **0.5636**: still more than half, but much less sure. A strong clue (a large
ratio of the two likelihoods, here about 24) can win against a small prior.
</details>

---

## Lesson 5 — Expected cost
**Predict:** deleting a real email costs 10 and keeping spam costs 1. At P(spam) = 0.95, what is better?

```python
for p in [0.50, 0.80, 0.90, 0.95, 0.99]:
    delete = (1 - p) * 10
    keep = p * 1
    print(f"P(spam) {p:.2f}   delete {delete:.2f}   keep {keep:.2f}   better: {'delete' if delete < keep else 'keep'}")
```

<details><summary>Check after you try</summary>

At 0.95, **delete** is better (delete costs 0.50, keep costs 0.95). At 0.90, keep is still a little better
(keep costs 0.90, delete costs 1.00). With these costs, the point where you change is 10 / 11 = 0.909: between
0.90 and 0.95, **not** at 0.5. Day 22 finds such points.
</details>

---

## Lesson 6 — Uncorrelated, but fully dependent
**Predict:** X is uniform from −1 to 1, and Y = X². What is r?

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, 100_000)
y = x ** 2
print("r of x and y:     ", round(float(np.corrcoef(x, y)[0, 1]), 3))
print("r of |x| and y:   ", round(float(np.corrcoef(np.abs(x), y)[0, 1]), 3))
print("mean y if |x|<0.5:", round(float(y[np.abs(x) < 0.5].mean()), 3))
print("mean y if |x|>0.5:", round(float(y[np.abs(x) > 0.5].mean()), 3))
```

<details><summary>Check after you try</summary>

r is **−0.006**, almost 0, although y is calculated **from** x. After we use `|x|`, r is large (0.968). Knowing x
changes the mean of y a lot (0.083 against 0.583). So they are dependent.
</details>

---

## Lesson 7 — Is a count really Binomial?
Cut the training emails into groups of 10 (they are in random order). Count how many in each group contain "free".
**Predict:** will the shares look like Binomial(10, p)?

```python
import numpy as np
import pandas as pd
from scipy import stats

mail = pd.read_csv("datasets/spambase.csv")
train = mail.iloc[np.random.default_rng(42).permutation(len(mail))[:3220]]
has = (train["word_freq_free"] > 0).to_numpy()
counts = has.reshape(-1, 10).sum(axis=1)            # 322 groups of 10
p = has.mean()
print("groups:", len(counts), " p:", round(p, 4))
for k in range(8):
    print(f"k = {k}   real share {np.mean(counts == k):.3f}   Binomial {stats.binom.pmf(k, 10, p):.3f}")
print(f"variance: real {counts.var():.2f}   Binomial n p (1 - p) = {10 * p * (1 - p):.2f}")
```

<details><summary>Check after you try</summary>

They are **close**, but not exactly equal (for example k = 2: 0.227 against 0.261). With only 322 groups, such
gaps are expected from chance. The variances are also close: 2.11 and 1.99. The random order of the rows makes
the "independent trials" story reasonable. In an inbox sorted by time, spam can come in waves, and then the
Binomial may fit badly.
</details>

---

## Lesson 8 — All 48 words
**Predict:** will 48 clues be better than 15? Can anything go wrong?

```python
import numpy as np
import pandas as pd

mail = pd.read_csv("datasets/spambase.csv")
order = np.random.default_rng(42).permutation(len(mail))
train, val = mail.iloc[order[:3220]], mail.iloc[order[3220:3910]]
y = train["class"].to_numpy()
p = np.full(len(val), y.mean())
never_in_spam = []
for column in [c for c in mail.columns if c.startswith("word_freq_")]:
    has_train = train[column].to_numpy() > 0
    if_spam, if_not = has_train[y == 1].mean(), has_train[y == 0].mean()
    if if_spam == 0:
        never_in_spam.append(column)
    has = val[column].to_numpy() > 0
    l1, l0 = np.where(has, if_spam, 1 - if_spam), np.where(has, if_not, 1 - if_not)
    p = l1 * p / (l1 * p + l0 * (1 - p))
truth = val["class"].to_numpy()
print("right:", ((p > 0.5) == truth).sum(), "of", len(val))
print("words never in training spam:", never_in_spam)
cs = val["word_freq_cs"].to_numpy() > 0
print("validation emails with 'cs':", cs.sum(), " posteriors exactly 0:", (p == 0).sum())
```

<details><summary>Check after you try</summary>

**597** right, which is **more** than the 590 of the 15-word filter. More clues helped here.
But "cs" never appears in training spam, so `P(cs | spam) = 0`. Every validation email that contains it gets a
posterior of exactly **0** (19 emails), no matter how many other clues it has. "Never seen in 1,262 spam emails"
does not mean "impossible". Day 24 teaches **smoothing**, which fixes this.
</details>

---

## Lesson 9 — Do not assume a bell shape
**Predict:** is `capital_run_length_longest` (the longest run of capital letters) close to a Normal distribution?

```python
import numpy as np
import pandas as pd

mail = pd.read_csv("datasets/spambase.csv")
train = mail.iloc[np.random.default_rng(42).permutation(len(mail))[:3220]]
x = train["capital_run_length_longest"]
print("mean", round(x.mean(), 1), " median", x.median(), " std", round(x.std(), 1), " max", x.max())
low = x.mean() - 2 * x.std()
print("mean - 2 std =", round(low, 1), "  smallest value:", x.min())
print("share within 1 std:", round(((x - x.mean()).abs() <= x.std()).mean(), 3))
```

<details><summary>Check after you try</summary>

No. The mean (49.7) is far above the median (15), and the maximum is 2,204. A Normal curve with this mean and std
would expect values far below 0 (mean − 2 std is about −204), but the smallest value is 1. About 95% of the rows
lie within 1 std, far from the Normal 68%. This column has a **long right tail**.
</details>

---

## Lesson 10 — Watch one email's posterior move
We take the first validation email that contains "free" and "remove" but not "money", and add one clue at a time.
**Predict:** which way does the third clue push?

```python
import numpy as np
import pandas as pd

mail = pd.read_csv("datasets/spambase.csv")
order = np.random.default_rng(42).permutation(len(mail))
train, val = mail.iloc[order[:3220]], mail.iloc[order[3220:3910]]
words = ["free", "remove", "money"]
there = val[["word_freq_" + w for w in words]] > 0
row = there[there.iloc[:, 0] & there.iloc[:, 1] & ~there.iloc[:, 2]].index[0]
spam = train["class"] == 1
for order_of_words in (words, words[::-1]):
    p = spam.mean()
    print(f"start: prior {p:.3f}")
    for word in order_of_words:
        has_train = train["word_freq_" + word] > 0
        if_spam, if_not = has_train[spam].mean(), has_train[~spam].mean()
        present = val.loc[row, "word_freq_" + word] > 0
        l1 = if_spam if present else 1 - if_spam
        l0 = if_not if present else 1 - if_not
        p = l1 * p / (l1 * p + l0 * (1 - p))
        print(f"   {word:<7} {'present' if present else 'absent ':<8} posterior {p:.4f}")
print("true label (1 = spam):", val.loc[row, "class"])
```

<details><summary>Check after you try</summary>

"free" moves the belief from 0.392 to **0.8005**, and "remove" moves it up to **0.9899**. "money" is **absent**,
so the belief goes **down** a little, to **0.9842**. In the reverse order the path is different, but the end is
the **same** (0.9842), because we only multiply the same factors in another order. The email is spam.
</details>

---

## Final task — solve it on paper
A factory has two machines. Machine A makes **60%** of the parts, and 2% of its parts are broken. Machine B makes
**40%**, and 5% of its parts are broken. (Numbers made for practice.)

1. You take one part and it is **broken**. What is P(it came from B)?
2. You take one part and it is **good**. What is P(it came from B)?
3. Check part 1 with a table of 10,000 parts.

Write your work in [results_log.md](results_log.md) **before** you open the answers.
