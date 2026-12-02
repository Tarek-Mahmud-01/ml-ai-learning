# Day 16 — Probability, Bayes and distributions

[← Chapter page](../README.md)

Part 2 predicted **numbers**. Part 3 predicts **categories**, best **with a probability**.
**How to read:** read one section, answer the Quick check, say the interview answer aloud. This day is long: take
two or three sittings. **Code:** run the Python blocks from this day folder. Each result is under its code.

| Symbol | Say it | Meaning |
|---|---|---|
| `P(A)` | "the probability of A" | how likely A is, from 0 to 1 |
| `P(A\|B)` | "the probability of A **given** B" | how likely A is when we know that B is true |
| `E[X]`, `Var(X)` | "expected value", "variance" | the long-run average of X, and its spread |
| `μ`, `σ`, `λ` | "mu", "sigma", "lambda" | a mean, a standard deviation, and (today) an average count or rate |
| `n!` | "n factorial" | n × (n − 1) × ... × 2 × 1, and 0! = 1 |

---

## 1. What is classification?

**A story.** Your email program puts each new message in **spam** or **inbox**. It does not predict a number
such as a price. It chooses a **group**.

**Definition:** **Classification** is supervised learning where the answer is a **category**, called a **class**.
With two classes it is **binary** classification. (**Regression**, in Part 2, predicts a number.)

We call one class **positive**: the one that we look for. "Positive" does not mean "good".
**Today the positive class is spam** (written as 1).

| Step | What happens |
|---|---|
| 1 Learn | the model learns from rows that already have a label |
| 2 Score | for a new row it gives a probability, such as P(spam) = 0.80 |
| 3 Decide | a **decision rule** turns it into a label, often "spam if P > 0.5" (Day 22 chooses this limit) |

"Spam with 0.51" and "spam with 0.999" get the same label, but not the same risk. A label alone hides this.

**Quick check:** Is "predict tomorrow's temperature" classification or regression? What about "will it rain?"

**Interview answer:**
> "Classification predicts a category. I prefer a model that gives probabilities, because I can then choose the decision threshold, rank the cases and include the cost of each mistake."

---

## 2. New maths 1: probability rules

**Definition:** A **probability** is a number from 0 to 1 that says how likely an **event** is. An event is
something that happens or does not happen. 0 means impossible, and 1 means certain.
You can read it as a **long-run share** or as a **belief** ("I am 70% sure"). Both use the same rules.

**By hand with one fair die.** Event A = "even" = {2, 4, 6}. Event B = "more than 3" = {4, 5, 6}.

| Rule | Formula | With the die |
|---|---|---|
| range | 0 ≤ P(A) ≤ 1 | P(A) = 3/6 |
| **not** (complement) | P(not A) = 1 − P(A) | 1 − 3/6 = 3/6 |
| **or** (addition) | P(A or B) = P(A) + P(B) − P(A and B) | 3/6 + 3/6 − 2/6 = 4/6 |
| **and** (multiplication) | P(A and B) = P(A\|B) · P(B) | 2/3 × 3/6 = 2/6 |

In "or", we subtract P(A and B) because {4, 6} was counted **twice**. If two events can **never** happen together,
that part is 0. `P(A|B) = 2/3` because two of the numbers 4, 5 and 6 are even.

A useful trick is "**at least one** = 1 − none". At least one 6 in 4 rolls is `1 − (5/6)⁴ = 0.518`.
(Rolls do not affect each other, so we may multiply.)

**Quick check:** P(rain) = 0.3 and P(wind) = 0.4. P(rain and wind) = 0.2. What is P(rain or wind)?

**Interview answer:**
> "The complement is one minus the probability. For 'or', I add the two probabilities and subtract the overlap. For 'and', I multiply the probability of one event by the conditional probability of the other."

---

## 3. New maths 2: conditional probability, on real emails

**Definition:** The **conditional probability** `P(A|B)` is the share of cases with A, **among the cases where B
is true**: `P(A|B) = P(A and B) / P(B)`, when P(B) > 0.

Our real data is **Spambase**: 4,601 emails. One row is one email. `word_freq_free` is the **percent of the words**
in that email that are "free". `class` is 1 for spam. We use the Day 1 split. Test rows are **not used** today.

```python
import numpy as np
import pandas as pd

mail = pd.read_csv("datasets/spambase.csv")
n = len(mail)
order = np.random.default_rng(42).permutation(n)
a, b = int(0.70 * n), int(0.15 * n)
train = mail.iloc[order[:a]]
print(f"rows {n}: train {a}, validation {b}, test {n - a - b}")

has_free = train["word_freq_free"] > 0                  # a yes/no clue: is the word there?
spam = train["class"] == 1
print(pd.crosstab(train["class"], has_free))
print(f"P(spam)        = {spam.mean():.3f}")
print(f"P(free | spam) = {has_free[spam].mean():.3f}")
print(f"P(spam | free) = {spam[has_free].mean():.3f}")
```
```output
rows 4601: train 3220, validation 690, test 691
word_freq_free  False  True
class
0                1782    176
1                 556    706
P(spam)        = 0.392
P(free | spam) = 0.559
P(spam | free) = 0.800
```

| Question | Look only at | By hand |
|---|---|---|
| P(spam) | all 3,220 training emails | 1262 / 3220 = 0.392 |
| P(free \| spam) | the 1,262 **spam** emails | 706 / 1262 = 0.559 |
| P(spam \| free) | the 882 emails **with "free"** | 706 / 882 = 0.800 |

The last two have the **same top** (706) and a **different bottom**. They answer **different questions**. Mixing
them is a very common mistake.

**Independence.** A and B are **independent** if knowing B does not change the probability of A:
`P(A|B) = P(A)`, which is the same as `P(A and B) = P(A) · P(B)`. Here P(spam) is 0.392 but P(spam | free) is
0.800, so "spam" and "free" are **not** independent. That is why the word is a useful clue.

**Quick check:** In a class, 12 of 30 students wear glasses. 5 of the 12 sit in front. What is P(front | glasses)?

**Interview answer:**
> "P of A given B is the probability of A among the cases where B is true. It is usually different from P of B given A. If A and B are independent, knowing B does not change the probability of A."

---

## 4. Bayes' theorem

**A story with a surprise.** An illness affects **1%** of people. If you are sick, a test is positive **90%** of the
time. If you are healthy, it is still positive **5%** of the time. Your test is positive. How likely are you to be
sick? **Guess first.** (These three numbers are made for practice.)

**By hand with 10,000 people.** Count people instead of percents:

| | test positive | test negative | total |
|---|---|---|---|
| sick | **90** | 10 | 100 |
| healthy | **495** | 9,405 | 9,900 |
| total | **585** | 9,415 | 10,000 |

Among the 585 positive people only 90 are sick: `90 / 585 = 0.154`. About **15%**, not 90%. Healthy people are
99 times more common, so even 5% of them (495) is much more than 90. Forgetting this is **base-rate neglect**.

**The theorem.** The "and" rule works in both orders: `P(H and E) = P(H|E)·P(E) = P(E|H)·P(H)`. Divide by P(E):

```text
             P(E|H) · P(H)
P(H|E) =  ───────────────        P(E) = P(E|H)·P(H) + P(E|not H)·P(not H)
                 P(E)
```

**Definition:** **Bayes' theorem** turns `P(E|H)` into `P(H|E)`, using how common H is. `H` is the **hypothesis**
(what we want to know: "sick"). `E` is the **evidence** (what we saw: "positive").

| Step | Name | Meaning | Here |
|---|---|---|---|
| 1 | **prior** P(H) | belief **before** the evidence; from data or an expert | 0.01 |
| 2 | **likelihood** P(E\|H), P(E\|not H) | how often we see E if H is true, or false; from counts | 0.90, 0.05 |
| 3 | **evidence** P(E) | how often we see E at all; we calculate it | 0.0585 |
| 4 | **posterior** P(H\|E) | belief **after** the evidence | 0.154 |

```text
P(E)   = 0.90 × 0.01 + 0.05 × 0.99 = 0.0090 + 0.0495 = 0.0585
P(H|E) = 0.0090 / 0.0585 = 0.1538
```

**From scratch**, then two checks: a **simulation**, and the **real email counts**.

```python
import numpy as np
import pandas as pd

def bayes(prior, like_if_true, like_if_false):
    top = like_if_true * prior
    return top / (top + like_if_false * (1 - prior))

print(f"illness, Bayes formula:      {bayes(0.01, 0.90, 0.05):.4f}")
rng = np.random.default_rng(42)
sick = rng.random(1_000_000) < 0.01                     # a million pretend people
positive = np.where(sick, rng.random(1_000_000) < 0.90, rng.random(1_000_000) < 0.05)
print(f"illness, simulation:         {sick[positive].mean():.4f}  ({positive.sum()} positive people)")

mail = pd.read_csv("datasets/spambase.csv")
train = mail.iloc[np.random.default_rng(42).permutation(len(mail))[:3220]]
has_free, spam = train["word_freq_free"] > 0, train["class"] == 1
formula = bayes(spam.mean(), has_free[spam].mean(), has_free[~spam].mean())
print(f"P(spam | free), Bayes:       {formula:.6f}")
print(f"P(spam | free), by counting: {spam[has_free].mean():.6f}")
```
```output
illness, Bayes formula:      0.1538
illness, simulation:         0.1533  (58688 positive people)
P(spam | free), Bayes:       0.800454
P(spam | free), by counting: 0.800454
```

The simulation comes close to the formula. On the emails the two lines match: they are the same counts written in
two ways. Use Bayes when you know `P(evidence | cause)` and need `P(cause | evidence)`. Be careful when the prior
in real use differs from the prior in your data, or when a likelihood comes from very few rows.

**Quick check:** Keep the same test, but let **10%** of people be sick. Calculate P(sick | positive).

**Interview answer:**
> "Bayes' theorem updates a prior belief with evidence. For a rare disease, even a good test gives many false positives, because healthy people are far more common. So after one positive result the chance of disease can still be low."

---

## 5. Prior and posterior: update with more evidence

**The idea:** today's **posterior** becomes tomorrow's **prior**. Continue the illness story, same test:

| Evidence | Prior before it | Calculation | Posterior |
|---|---|---|---|
| 1st positive | 0.01 | 0.009 / 0.0585 | **0.154** |
| 2nd positive | 0.154 | 0.1385 / (0.1385 + 0.0423) | **0.766** |
| 3rd positive | 0.766 | 0.6894 / (0.6894 + 0.0117) | **0.983** |
| or: 2nd is **negative** | 0.154 | 0.0154 / (0.0154 + 0.8038) | **0.019** |

(For a negative result the likelihoods are 0.10 if sick and 0.95 if healthy.)

**A condition hides here.** We assumed **conditional independence**: when we already know that a person is sick
(or healthy), one test result tells us nothing more about the next one. If the second test fails for the
**same reason** as the first, for example the same food in the blood, it adds much less than the table says.

**The prior matters too.** The same clue in two mailboxes, with the same likelihoods (0.5594 and 0.0899):

| Mailbox | Prior P(spam) | P(spam \| free) | Decision at 0.5 |
|---|---|---|---|
| our training emails | 0.392 | 0.800 | spam |
| a mailbox with only 10% spam | 0.10 | 0.409 | inbox |

Keeping the likelihoods is an **assumption**: the words in spam may also differ between mailboxes.

![The posterior P(spam given free) rises with the prior](plots/posterior_vs_prior.png)

**Quick check:** What is the posterior if the two likelihoods are **equal** (the clue is equally common in both classes)?

**Interview answer:**
> "The prior is the belief before seeing the evidence, and the posterior is the belief after it. With new evidence, the old posterior becomes the new prior. Chaining updates like this assumes the pieces of evidence are independent given the class."

---

## 6. New maths 3: random variables and expected value

**Definition:** A **random variable** is a number whose value depends on chance. It is **discrete** if it takes
separate values (a count), and **continuous** if it can take any value in a range (a waiting time).
Its **expected value** `E[X]` is the average over very many repeats (Day 13 used it briefly). Its **variance**
is the expected squared distance from E[X]:

```text
E[X] = Σ x · p(x)                Var(X) = Σ (x − E[X])² · p(x)             (Σ = add over all values x)
```

**By hand, one fair die** (each p(x) = 1/6):

```text
E[X]   = (1 + 2 + 3 + 4 + 5 + 6) / 6 = 3.5
Var(X) = (6.25 + 2.25 + 0.25 + 0.25 + 2.25 + 6.25) / 6 = 17.5 / 6 = 2.917      standard deviation 1.708
```

3.5 is not a face of the die. "Expected" means **long-run average**, not "the value that you will see".

**Why predict probabilities? Here is a strong reason.** An email has P(spam) = 0.80. Two actions, with costs
made for practice: deleting a **real** email costs 10, and keeping a **spam** email costs 1.

| Action | Expected cost |
|---|---|
| delete it | 0.80 × 0 + 0.20 × 10 = **2.0** |
| keep it | 0.80 × 1 + 0.20 × 0 = **0.8** |

**Keep it**, although it is probably spam. A bare label "spam" cannot give this answer (more on Day 22).

**Quick check:** A ticket wins 100 with probability 0.02, and 0 otherwise. What is E[X]?

**Interview answer:**
> "The expected value is the probability-weighted average of all values. With probabilities and costs I can compare the expected cost of each action. A hard label does not allow that."

---

## 7. Independent or only uncorrelated?

**Definition:** Two variables are **uncorrelated** if their covariance (Day 3) is 0: no **straight-line** link.
**Independent** is stronger: knowing one tells you **nothing** about the other.

**By hand.** X is −1, 0 or 1, each with probability 1/3. Let `Y = X²`. A short formula for covariance is
`E[XY] − E[X]·E[Y]`.

```text
E[X] = 0          E[Y] = 2/3          E[XY] = E[X³] = (−1 + 0 + 1) / 3 = 0
cov  = 0 − 0 × 2/3 = 0                              →  uncorrelated
but:  P(Y = 0) = 1/3, and P(Y = 0 | X = 0) = 1      →  NOT independent
```

So **independent → uncorrelated** (when the covariance exists), but **uncorrelated does not give independent**.
This is the U shape of Day 3 again. When you only checked r, do not say "these are unrelated".

**Quick check:** r between two columns is 0.00. Can one column still help to predict the other?

**Interview answer:**
> "Uncorrelated means there is no linear relationship. Independent means knowing one variable tells you nothing about the other. Independence implies zero correlation, but zero correlation does not imply independence."

---

## 8. New maths 4: counting (combinatorics)

**A story.** From 4 people (A, B, C, D) you pick 2. For "captain and helper", the order matters. For "a team of
two", it does not.

| | Order | Formula | n = 4, k = 2 | The list |
|---|---|---|---|---|
| **permutations** | matters: AB ≠ BA | n! / (n − k)! | 24 / 2 = **12** | AB AC AD BA BC BD CA CB CD DA DB DC |
| **combinations** | does not: AB = BA | n! / (k! · (n − k)!) | 24 / (2 × 2) = **6** | AB AC AD BC BD CD |

Each team appears `k!` times among the ordered picks, so we divide by k!. `C(n, k)` is a short name for the number
of combinations. In Python: `math.perm(4, 2)` and `math.comb(4, 2)`.

**Quick check:** How many teams of 3 can you pick from 5 people?

**Interview answer:**
> "Permutations count ordered selections, and combinations count selections where order does not matter. Combinations are permutations divided by k factorial."

---

## 9. New maths 5: six distributions

**Definition:** A **distribution** says which values a random variable can take, and how likely they are.
For a discrete variable, the **pmf** (probability mass function) gives `P(X = k)`. For a continuous variable,
the **pdf** (probability density function) gives a curve. Its height is **not** a probability.
**Probability = area** under the curve, so a height can be larger than 1.

| Name | Story | pmf or pdf | E[X] | Var(X) |
|---|---|---|---|---|
| **Bernoulli(p)** | one yes/no trial; yes = 1 | p if x = 1, (1 − p) if x = 0 | p | p(1 − p) |
| **Binomial(n, p)** | number of yes in n independent trials, same p | C(n, k) · pᵏ · (1 − p)ⁿ⁻ᵏ | np | np(1 − p) |
| **Poisson(λ)** | number of events in a fixed time, if they come independently at a steady rate | e^(−λ) · λᵏ / k! | λ | λ |
| **Uniform(a, b)** | every value from a to b equally likely | 1 / (b − a) | (a + b) / 2 | (b − a)² / 12 |
| **Exponential(λ)** | waiting time to the next event of that Poisson story | λ · e^(−λx), x ≥ 0 | 1 / λ | 1 / λ² |
| **Normal(μ, σ)** | the bell curve; sums of many small independent effects often come near it | 1/(σ√(2π)) · exp(−(x − μ)² / (2σ²)) | μ | σ² |

`e` is the number 2.718..., and `exp(a)` means `eᵃ`. Choose a distribution from its **story**, then check it on data.

| By hand | Calculation |
|---|---|
| 3 fair flips, exactly 2 heads | C(3, 2) × 0.5² × 0.5¹ = 3 × 0.125 = **0.375** |
| on average 2 calls an hour; no call in one hour | e⁻² × 2⁰ / 0! = **0.135** |
| Normal(0, 1), height at 0 and at 1 | 1/√(2π) = **0.399**; 0.399 × e^(−0.5) = **0.242** |
| Uniform(0, 0.5), height | 1 / 0.5 = **2**, larger than 1, and that is fine |

**From scratch, then SciPy.** Watch the **parameter names**: for the Exponential, SciPy and NumPy want
`scale = 1/λ`, not λ.

```python
from math import comb, exp, factorial, pi, sqrt
from scipy import stats

checks = {
    "Bernoulli(0.3) at 1": (0.3, stats.bernoulli.pmf(1, 0.3)),
    "Binomial(3, 0.5) at 2": (comb(3, 2) * 0.5**2 * 0.5**1, stats.binom.pmf(2, 3, 0.5)),
    "Poisson(2) at 0": (exp(-2) * 2**0 / factorial(0), stats.poisson.pmf(0, 2)),
    "Uniform(0, 0.5) at 0.2": (1 / 0.5, stats.uniform.pdf(0.2, loc=0, scale=0.5)),
    "Exponential(2) at 1": (2 * exp(-2 * 1), stats.expon.pdf(1, scale=1 / 2)),
    "Normal(0, 1) at 1": (exp(-0.5) / sqrt(2 * pi), stats.norm.pdf(1, loc=0, scale=1)),
}
for name, (ours, library) in checks.items():
    print(f"{name:<24} ours {ours:.6f}   scipy {library:.6f}")
inside = [stats.norm.cdf(k) - stats.norm.cdf(-k) for k in (1, 2, 3)]
print("Normal: share within 1, 2, 3 standard deviations:", [round(float(v), 3) for v in inside])
```
```output
Bernoulli(0.3) at 1      ours 0.300000   scipy 0.300000
Binomial(3, 0.5) at 2    ours 0.375000   scipy 0.375000
Poisson(2) at 0          ours 0.135335   scipy 0.135335
Uniform(0, 0.5) at 0.2   ours 2.000000   scipy 2.000000
Exponential(2) at 1      ours 0.270671   scipy 0.270671
Normal(0, 1) at 1        ours 0.241971   scipy 0.241971
Normal: share within 1, 2, 3 standard deviations: [0.683, 0.954, 0.997]
```

`cdf(x)` is `P(X ≤ x)`, the area to the **left** of x. A difference of two cdf values is the area between them.

![Six distributions: formula and 100,000 simulated samples](plots/six_distributions.png)

**Quick check:** Which distribution fits "the number of heads in 20 flips"? And "the minutes until the next bus,
when buses arrive at random at a steady rate"?

**Interview answer:**
> "Bernoulli is one yes or no trial, and Binomial counts successes in n independent trials. Poisson counts events in a fixed window, and Exponential is the waiting time between them. Uniform gives equal density over a range, and Normal is the bell curve. A density is not a probability; the area under it is."

---

## 10. Measure: the Law of Large Numbers

**Definition:** The **Law of Large Numbers (LLN)**: as we average more independent samples from the same
distribution (one with a finite mean), the average **gets close to** the expected value.

We **simulate** coins, dice and Normal samples, and measure the **error** = |average − expected value|.

```python
import numpy as np

rng = np.random.default_rng(42)
coin = rng.integers(0, 2, 1_000_000)                    # 0 = tails, 1 = heads
die = rng.integers(1, 7, 1_000_000)                     # 1 to 6
bell = rng.normal(10, 3, 1_000_000)                     # mean 10, standard deviation 3
print("       n   coin error   die error   Normal error   coin: mean error of 2000 runs")
for n in [10, 100, 1_000, 10_000, 100_000, 1_000_000]:
    many = np.abs(rng.binomial(n, 0.5, 2000) / n - 0.5).mean()
    print(f"{n:>8}{abs(coin[:n].mean() - 0.5):>13.4f}{abs(die[:n].mean() - 3.5):>12.4f}"
          f"{abs(bell[:n].mean() - 10):>15.4f}{many:>18.5f}")
```
```output
       n   coin error   die error   Normal error   coin: mean error of 2000 runs
      10       0.1000      0.6000         0.2343           0.12350
     100       0.0200      0.1000         0.3985           0.03986
    1000       0.0090      0.0180         0.1501           0.01275
   10000       0.0061      0.0016         0.0401           0.00398
  100000       0.0009      0.0043         0.0086           0.00125
 1000000       0.0002      0.0001         0.0038           0.00040
```

![Error of the estimate against the number of samples](plots/lln_error.png)

- **One run** does not fall smoothly. A longer run can be worse than a shorter one (see the table).
- The **mean error of 2,000 runs** falls smoothly: **100 times more samples give about 10 times less error**.
  The typical error shrinks like `1/√n`, like the standard error of Day 2.
- The LLN does **not** say that after five heads, tails is "due". A fair coin has no memory. The **share** settles
  because many new flips make the early ones a small part.

**Monte Carlo** means: use random samples to estimate a number. Throw random points into a 1 × 1 square. The
quarter circle `x² + y² ≤ 1` has area π/4, so `π ≈ 4 × (share of points inside)`.

```python
import numpy as np

rng = np.random.default_rng(42)
for n in [100, 10_000, 1_000_000]:
    x, y = rng.random(n), rng.random(n)
    estimate = 4 * np.mean(x**2 + y**2 <= 1)
    print(f"{n:>9} points: pi is about {estimate:.4f}   error {abs(estimate - np.pi):.4f}")
```
```output
      100 points: pi is about 3.3600   error 0.2184
    10000 points: pi is about 3.1468   error 0.0052
  1000000 points: pi is about 3.1425   error 0.0009
```

**Quick check:** To make the typical error 10 times smaller, how many times more samples do you need?

**Interview answer:**
> "The law of large numbers says that the average of many independent samples gets close to the expected value. The typical error shrinks about as one over the square root of n. It does not mean that later results correct earlier ones."

---

## 11. The Markov-chain idea

**Definition:** A **Markov chain** moves between **states**, and the next state depends **only on the current
state**, not on the older history. This is the **Markov property**.

A weather model made for practice. From **sunny**: tomorrow is sunny 0.9, rainy 0.1. From **rainy**: sunny 0.5,
rainy 0.5. Start sunny. After 2 days: `P(sunny) = 0.9 × 0.9 + 0.1 × 0.5 = 0.86` (stay sunny twice, or go through
rain and come back).

```python
import numpy as np

P = np.array([[0.9, 0.1],                    # the transition table. From sunny: to sunny, to rainy
              [0.5, 0.5]])                   # from rainy
for start in ([1.0, 0.0], [0.0, 1.0]):       # start sunny, then start rainy
    after_20_days = np.array(start) @ np.linalg.matrix_power(P, 20)     # @ is matrix multiplication
    print(start, "->", after_20_days.round(4))
```
```output
[1.0, 0.0] -> [0.8333 0.1667]
[0.0, 1.0] -> [0.8333 0.1667]
```

Both starts reach the same long-run share of sunny days, 5/6. This chain **forgets** its start (not every chain
does). Real weather also depends on more than one day. Markov chains return in reinforcement learning, later.

**Quick check:** Today is rainy. What is P(rainy tomorrow)?

**Interview answer:**
> "In a Markov chain the next state depends only on the current state. A transition matrix holds those probabilities. For many chains, repeating the transition leads to a long-run distribution that no longer depends on the start."

---

## 12. Build and improve: a spam filter with Bayes

**Metric:** **accuracy** = the share of validation emails with the right label (Day 20 teaches better metrics).
We also count two kinds of mistakes: a **false alarm** (a real email called spam) and **missed spam**.

**The ladder** follows the course map: no evidence → a clue **without** a prior → **with** a prior → **more**
evidence. "No prior" means we pretend both classes are equally common (0.5). The 15 words are chosen on
**training rows only**: the largest gaps between `P(word | spam)` and `P(word | not spam)`. Some speak **for**
spam and some **against** it. A word that is **absent** is evidence too.

```python
import numpy as np
import pandas as pd
from sklearn.naive_bayes import BernoulliNB

mail = pd.read_csv("datasets/spambase.csv")
order = np.random.default_rng(42).permutation(len(mail))
train, val = mail.iloc[order[:3220]], mail.iloc[order[3220:3910]]
y, y_val = train["class"].to_numpy(), val["class"].to_numpy()

def likelihoods(word):                                  # counts from training rows only
    has = train["word_freq_" + word].to_numpy() > 0
    return has[y == 1].mean(), has[y == 0].mean()       # P(word | spam), P(word | not spam)

def posterior(words, prior):
    p = np.full(len(val), prior)
    for word in words:                                  # one Bayes update for each word
        if_spam, if_not = likelihoods(word)
        has = val["word_freq_" + word].to_numpy() > 0
        l1, l0 = np.where(has, if_spam, 1 - if_spam), np.where(has, if_not, 1 - if_not)
        p = l1 * p / (l1 * p + l0 * (1 - p))
    return p

names = [c.removeprefix("word_freq_") for c in mail.columns if c.startswith("word_freq_")]
gap = [abs(np.subtract(*likelihoods(w))) for w in names]
top15 = [names[i] for i in np.argsort(gap)[::-1][:15]]
print("15 words:", " ".join(top15))

prior = y.mean()
ladder = [("V0 prior only", [], prior), ("V1 'free', no prior", ["free"], 0.5),
          ("V2 'free' + prior", ["free"], prior),
          ("V3 free, remove, money", ["free", "remove", "money"], prior),
          ("V4 15 words + prior", top15, prior), ("V4 15 words, no prior", top15, 0.5)]
print(f"{'version':<24}{'right':>6}{'accuracy':>10}{'false alarms':>14}{'missed spam':>13}")
for name, words, start in ladder:
    says_spam = posterior(words, start) > 0.5
    right = (says_spam == y_val).sum()
    print(f"{name:<24}{right:>6}{right / len(val):>10.4f}"
          f"{(says_spam & (y_val == 0)).sum():>14}{(~says_spam & (y_val == 1)).sum():>13}")

columns = ["word_freq_" + w for w in top15]             # the library, with almost no smoothing
model = BernoulliNB(alpha=1e-10, force_alpha=True).fit(train[columns] > 0, y)
library = model.predict_proba(val[columns] > 0)[:, 1]
print("our posteriors equal BernoulliNB:", np.allclose(library, posterior(top15, prior)))
```
```output
15 words: your free our remove money all hp you 000 business mail george hpl internet receive
version                  right  accuracy  false alarms  missed spam
V0 prior only              417    0.6043             0          273
V1 'free', no prior        524    0.7594            37          129
V2 'free' + prior          524    0.7594            37          129
V3 free, remove, money     580    0.8406            45           65
V4 15 words + prior        590    0.8551            38           62
V4 15 words, no prior      590    0.8551            45           55
our posteriors equal BernoulliNB: True
```

`BernoulliNB` is a **Naive Bayes** classifier. "Naive" means that it assumes the conditional independence of
section 5. Day 24 teaches it fully.

**Read it honestly**
- One clue is a big jump over the baseline: 417 → 524 right. Then 580 (three words) and 590 (15 words).
- **V1 → V2 changed no decision at all.** One yes/no clue gives only two posteriors: with "free" 0.800
  (0.862 without the prior), without "free" 0.238 (0.326 without the prior). The prior moved the probabilities,
  but both stayed on the same side of 0.5.
- In **V4** both priors get 590 right, with **different mistakes**. The training prior (below 0.5) makes the
  filter more careful: 38 false alarms and 62 missed spam, against 45 and 55.
- 15 is a fixed choice for teaching, not the best number. All 48 words got **597** right in an extra run
  (dataset practice, lesson 8). But one word never appears in training spam, so its likelihood is 0, and that
  alone forces a posterior to 0. Day 24 fixes this with **smoothing**.

**Quick check:** Which two numbers does the filter need from the training rows for each word?

**Interview answer:**
> "I start with a baseline that uses only the prior. Then I add evidence one piece at a time and update the posterior. I check it against a library model, and I compare the two kinds of mistakes, not only the accuracy."

---

## 13. Error analysis: which emails are wrong, and can we trust the numbers?

```python
import numpy as np
import pandas as pd
from sklearn.naive_bayes import BernoulliNB

mail = pd.read_csv("datasets/spambase.csv")
order = np.random.default_rng(42).permutation(len(mail))
train, val = mail.iloc[order[:3220]], mail.iloc[order[3220:3910]]
top15 = "your free our remove money all hp you 000 business mail george hpl internet receive".split()
columns = ["word_freq_" + w for w in top15]
model = BernoulliNB(alpha=1e-10, force_alpha=True).fit(train[columns] > 0, train["class"])
p = model.predict_proba(val[columns] > 0)[:, 1]         # the V4 posteriors
truth, said = val["class"].to_numpy(), (p > 0.5).astype(int)

has = (val[columns] > 0).set_axis(top15, axis=1)
print(f"{'group':<19}{'rows':>5}{'words of 15':>13}{'your':>7}{'free':>7}{'hp':>6}{'george':>8}")
for name, t, s in [("spam, caught", 1, 1), ("spam, missed", 1, 0),
                   ("real, kept", 0, 0), ("real, false alarm", 0, 1)]:
    rows = (truth == t) & (said == s)
    m = has[rows].mean()
    print(f"{name:<19}{rows.sum():>5}{has[rows].sum(axis=1).mean():>13.2f}{m['your']:>7.2f}"
          f"{m['free']:>7.2f}{m['hp']:>6.2f}{m['george']:>8.2f}")

print("\nposterior group    rows  mean posterior  real share of spam")
for low, high in [(0, 0.01), (0.01, 0.5), (0.5, 0.99), (0.99, 1.01)]:
    g = (p >= low) & (p < high)
    print(f"from {low:<12}{g.sum():>6}{p[g].mean():>16.3f}{truth[g].mean():>20.3f}")
george = (val["word_freq_george"] > 0).to_numpy()
print(f"\nvalidation emails with 'george': {george.sum()}, spam among them: {truth[george].sum()}")
```
```output
group               rows  words of 15   your   free    hp  george
spam, caught         211         7.35   0.93   0.63  0.00    0.00
spam, missed          62         1.82   0.34   0.19  0.02    0.00
real, kept           379         2.66   0.29   0.06  0.39    0.28
real, false alarm     38         5.68   0.89   0.34  0.18    0.00

posterior group    rows  mean posterior  real share of spam
from 0              302           0.002               0.066
from 0.01           139           0.134               0.302
from 0.5             78           0.823               0.628
from 0.99           171           0.999               0.947

validation emails with 'george': 108, spam among them: 1
```

- **Missed spam is "quiet":** on average 1.82 of the 15 words, against 7.35 in caught spam. It uses other words,
  which this filter does not look at.
- **False alarms** are real emails that look like spam: 89% contain "your", 34% contain "free", and none
  contains "george".
- **A data trap.** "george" is a very strong "not spam" clue only because the real emails came from the work and
  personal mail of the dataset's own collectors. The dataset notes say so (area code 650 is the same kind of clue).
  A filter for **another person** cannot rely on it.
- **The probabilities are too confident.** The second table groups the emails by their posterior: from 0 to 0.01,
  from 0.01 to 0.5, from 0.5 to 0.99, and from 0.99 up. In the first group (mean posterior 0.002), 6.6% are really
  spam. In the last group (mean 0.999), 94.7% are spam. A likely reason: the words are **not** independent inside a class. Among real
  training emails, independent "free" and "money" would appear together in about 0.2%, but the real share is
  about 0.7% (dataset practice, lesson 3). Dependent clues get counted more than once. Day 22 teaches how to
  check and fix probabilities (**calibration**).

**Quick check:** Why is it a good idea to remove the column "george" from a filter that you give to the public?

**Interview answer:**
> "I look at the false positives and false negatives separately. Here the missed spam had few of the chosen words. I also found a clue that exists only because of how the data was collected, and I saw that the independence assumption can make the probabilities overconfident."

---

## 14. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `math.comb`, `math.perm` | exact counts | combinatorics | whole numbers only |
| `np.random.default_rng(seed)` | random samples | simulation | set the seed to repeat a run |
| `scipy.stats` | `pmf`, `pdf`, `cdf`, `mean`, `var` | ready distributions | `loc` and `scale` differ by distribution |
| `pd.crosstab` | a table of counts | conditional probability from data | `normalize=` changes which total you divide by |
| `sklearn.naive_bayes.BernoulliNB` | Bayes with many yes/no clues | word-present clues (Day 24) | by default it smooths (`alpha=1`); it assumes independence |

---

## 15. The workflow and the day summary

```text
A Bayes problem on paper:
1. Name H (what you want) and E (what you saw).
2. Write the prior P(H), then P(E | H) and P(E | not H).
3. posterior = P(E|H)·P(H) / [ P(E|H)·P(H) + P(E|not H)·P(not H) ]
4. Check with 10,000 people in a 2 × 2 table.
```

| Idea | One line |
|---|---|
| Classification | predict a class, best with a probability |
| Rules | not: 1 − P; or: add, subtract the overlap; and: P(A\|B)·P(B) |
| Bayes | posterior = likelihood × prior ÷ evidence |
| More evidence | posterior → new prior (needs conditional independence) |
| Expected value | Σ x·p(x); compare actions by expected cost |
| Uncorrelated | not the same as independent |
| Counting | permutations (order matters), combinations (it does not) |
| Distributions | Bernoulli, Binomial, Poisson, Uniform, Exponential, Normal |
| LLN | averages settle; typical error about 1/√n |
| Markov chain | the next state depends only on the current state |

**Done when:** you can solve a new Bayes problem on paper without help (the final task of the dataset practice has
one), and you can explain every line of this table aloud.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
Day 17 builds a model that gives a probability from numeric columns.
