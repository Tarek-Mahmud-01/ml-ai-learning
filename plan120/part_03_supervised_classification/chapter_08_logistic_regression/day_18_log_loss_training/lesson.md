# Day 18 — Logistic regression II: likelihood, log loss and training from scratch

[← Chapter page](../README.md)

On Day 17 scikit-learn found the weights and you only read them. Today you **find them yourself**. You choose the
weights that make the data **most likely**, you measure that with **log loss**, and you walk downhill (Day 6) until
you get there.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud. This day has much
new maths: take two sittings. **Code:** run the Python blocks from this day folder. Each result is under its code.

| Symbol | Say it | Meaning |
|---|---|---|
| `θ` | "theta" | all the numbers that a model learns (here w and b) |
| `L(θ)` | "likelihood" | how likely the data is, when the parameters are θ |
| `ln` | "natural log" | `ln(a·c) = ln a + ln c`; `ln 1 = 0`; the ln of a number below 1 is negative |
| `λ` | "lambda" | strength of the L2 penalty (Day 14). scikit-learn's `C` is `1 / (λ·n)` |

`α` (learning rate) and `∇` (gradient) are the same as on Day 6.

---

## 1. The idea: choose the weights that make the data most likely

**A story.** On Day 17 you wrote `model.fit(...)` and weights appeared. Two questions hide in that line.
**What are the best weights?** The weights that give the **true labels the highest probability** (maximum
likelihood). That is the same as the **lowest log loss**. **How does the computer find them?** By **gradient
descent** (Day 6), with a slope that has a simple form.

**Definition:** **Training** logistic regression means finding the w and b with the smallest log loss.

| Step | What happens | Who decides |
|---|---|---|
| 1 Model | `p = σ(w·x + b)` for every row (Day 17) | you |
| 2 Loss | log loss: how surprised the model is by the true labels (sections 2 to 5) | a formula |
| 3 Slope | `(1/n) Xᵀ(p − y)` (section 6) | a formula |
| 4 Step | `w ← w − α · slope`, and repeat (section 7) | the computer, with **your** α and stop rule |

Logistic regression has **no closed formula** like the normal equation of Day 7, so we use an iterative method. In
real work you call `LogisticRegression`. We build our own to understand it. The same recipe trains neural networks.

**Quick check:** Which two things must you choose yourself in step 4?

**Interview answer:**
> "Training logistic regression means choosing the weights that maximise the likelihood of the labels, which is the same as minimising log loss. There is no closed formula, so we use gradient descent or a similar optimiser."

---

## 2. New maths 1: likelihood and maximum likelihood

**A story.** You flip a coin 10 times and get 7 heads. The coin has an unknown bias p: its chance of heads.
Which p is the most believable?

**Definition:** The **likelihood** `L(p)` is the probability of the data that you saw, **as a function of the
parameter**. The data is fixed. The parameter changes. **Maximum likelihood estimation (MLE)** picks the parameter
with the largest likelihood: `p̂ = argmax L(p)`. (`argmax` means "the input that gives the biggest output". The
hat `^` means "estimated".)

**By hand.** Flips are independent (Day 16), so their probabilities multiply. One exact sequence with 7 heads and
3 tails has probability `p⁷(1 − p)³`. (The 120 orders of 7 heads in 10 flips multiply this by a fixed number, so
they do not change which p is best.)

The first four lines of the output below are this calculation, `p⁷(1 − p)³` and its ln, for four values of p.
The largest is at **p = 0.7**.

**The log trick.** A product of 2,000 numbers near 0.5 is about 10⁻⁶⁰²: a computer rounds it to 0. `ln` turns a
product into a sum. Since `ln` always rises, the best p stays the same. The **log-likelihood** is
`ℓ(p) = ln L(p) = 7 ln p + 3 ln(1 − p)`.

**The best p, by hand.** At the top of a hill the slope is 0. The slope of ℓ is `7/p − 3/(1 − p)`:

```text
7/p = 3/(1 − p)   →   7(1 − p) = 3p   →   7 = 10p   →   p̂ = 7/10
```

In general, `p̂ = heads ÷ flips`. The MLE of a probability is the **share** you counted.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer

grid = np.linspace(0.001, 0.999, 999)                   # many possible biases p
def log_likelihood(p, heads, flips):
    return heads * np.log(p) + (flips - heads) * np.log(1 - p)

for p in [0.3, 0.5, 0.7, 0.9]:
    print(f"p = {p}:  p^7 (1-p)^3 = {p**7 * (1 - p)**3:.6f}   log-likelihood = {log_likelihood(p, 7, 10):.3f}")

y = (load_breast_cancer(as_frame=True).target == 0).astype(int).to_numpy()      # 1 = malignant
train = np.random.default_rng(42).permutation(len(y))[:398]
for name, heads, flips in [("7 heads in 10 flips", 7, 10), ("malignant lumps in the training rows", y[train].sum(), 398)]:
    best = grid[np.argmax(log_likelihood(grid, heads, flips))]
    print(f"{name}: {heads} of {flips}   grid search {best:.3f}   formula heads / flips {heads / flips:.4f}")
```
```output
p = 0.3:  p^7 (1-p)^3 = 0.000075   log-likelihood = -9.498
p = 0.5:  p^7 (1-p)^3 = 0.000977   log-likelihood = -6.931
p = 0.7:  p^7 (1-p)^3 = 0.002224   log-likelihood = -6.109
p = 0.9:  p^7 (1-p)^3 = 0.000478   log-likelihood = -7.645
7 heads in 10 flips: 7 of 10   grid search 0.700   formula heads / flips 0.7000
malignant lumps in the training rows: 152 of 398   grid search 0.382   formula heads / flips 0.3819
```

The grid step is 0.001, so the grid answer agrees with the formula to that precision.

![Likelihood and log-likelihood of a coin](plots/coin_likelihood.png)

Left: the likelihood has one peak, at 0.7. Right: the same 70% heads, with 10, 100 and 1,000 flips. (Each curve is
the log-likelihood minus its best value, so every curve peaks at 0.) The peak stays at 0.7 and gets **sharper**:
with more data, a wrong p loses much more log-likelihood, so we are more certain.

**When MLE is good, and when it is bad.** It is good with plenty of data. With little data it can be extreme: 3 heads
in 3 flips gives `p̂ = 3/3 = 1`, "this coin never shows tails". MLE ignores what you believed before (the prior of
Day 16). A prior, or a penalty (section 8), helps with this.

**Quick check:** A coin shows 3 heads in 3 flips. What is the MLE of p? Is it sensible?

**Interview answer:**
> "Maximum likelihood chooses the parameters that make the observed data most probable. For independent data I maximise the sum of log-probabilities, which is easier and gives the same answer. For a coin, the MLE is just the share of heads."

---

## 3. From likelihood to log loss (the one-page derivation)

The same idea, with labels instead of flips. Each lump is like a coin flip whose bias is the **model's probability**
of malignant.

1. **One row.** The model says `P(y = 1) = p`. The probability that it gives to the **true** label is `p` if
   y = 1, and `1 − p` if y = 0. One formula covers both: `p^y · (1 − p)^(1 − y)`.
2. **All rows.** Independent rows multiply: `L(w, b) = Π pᵢ^yᵢ (1 − pᵢ)^(1 − yᵢ)`, where `Π` means "multiply them
   all" and `pᵢ = σ(w·xᵢ + b)` depends on w and b.
3. **Take the ln.** `ℓ(w, b) = Σ [ yᵢ ln pᵢ + (1 − yᵢ) ln(1 − pᵢ) ]`.
4. **Flip the sign and average.** Maximising ℓ is the same as minimising −ℓ. Dividing by n does not move the
   minimum, and it makes the number comparable between datasets:

```text
log loss   L = −(1/n) Σ [ yᵢ ln pᵢ + (1 − yᵢ) ln(1 − pᵢ) ]        (also called binary cross-entropy)
```

**So: maximum likelihood = minimum log loss.** This page is the answer to "why log loss?".

**By hand, 4 rows** (numbers made for practice). The model says p = 0.9, 0.2, 0.6, 0.3 and the labels are
y = 1, 0, 1, 1. The probabilities given to the true labels are 0.9, 0.8, 0.6, 0.3. The loss of each row is `−ln` of
that: 0.1054, 0.2231, 0.5108, 1.2040. The sum is 2.0433 and the mean (the log loss) is 2.0433 ÷ 4 = **0.5108**.

The loss has **no upper limit**: `−ln 0.1 = 2.30`, `−ln 0.01 = 4.61`, `−ln 0.001 = 6.91`. A **confident mistake**
costs the most.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import log_loss

y = np.array([1, 0, 1, 1])
p = np.array([0.9, 0.2, 0.6, 0.3])                      # the model's P(y = 1)
true_prob = np.where(y == 1, p, 1 - p)                  # the probability given to the TRUE label
print("probability of the true label:", true_prob)
print("loss of each row, -ln of it:  ", (-np.log(true_prob)).round(4))
print(f"log loss: ours {-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)):.4f}   scikit-learn {log_loss(y, p):.4f}")

y = (load_breast_cancer(as_frame=True).target == 0).astype(int).to_numpy()      # 1 = malignant
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
share = y[train].mean()                                 # the best constant guess: the training share
print(f"baseline, always p = {share:.4f}: training log loss {log_loss(y[train], np.full(398, share)):.4f}, "
      f"validation log loss {log_loss(y[val], np.full(85, share)):.4f}")
print(f"always p = 0.5 gives ln 2 = {np.log(2):.4f}")
```
```output
probability of the true label: [0.9 0.8 0.6 0.3]
loss of each row, -ln of it:   [0.1054 0.2231 0.5108 1.204 ]
log loss: ours 0.5108   scikit-learn 0.5108
baseline, always p = 0.3819: training log loss 0.6650, validation log loss 0.6454
always p = 0.5 gives ln 2 = 0.6931
```

**The baseline.** A model that knows only the training share has a log loss of 0.6650 (training rows) and 0.6454
(validation rows). A real model must beat that.

**Quick check:** A row has y = 0 and the model says p = 0.8. What is its loss?

**Interview answer:**
> "Log loss is the average negative log of the probability that the model gave to the true label. It comes from maximum likelihood: the likelihood of independent labels is a product, its log is a sum, and I flip the sign to get something to minimise. It punishes confident mistakes very hard."

---

## 4. New maths 2: entropy, cross-entropy and KL divergence

**A story.** A friend says "the sun rose today". No surprise. Your friend says "it snowed in the desert today". Big
surprise. The **surprise** of an event with probability q is `−ln q`: 0 when q = 1, and larger when q is smaller.

**Definitions.** The truth is a distribution p. Your belief is a distribution q. (Each is a list of probabilities
that adds to 1.)

| Name | Formula | Plain words |
|---|---|---|
| **Entropy** `H(p)` | `−Σ pᵢ ln pᵢ` | the **average surprise** when the truth is p and you know it |
| **Cross-entropy** `H(p, q)` | `−Σ pᵢ ln qᵢ` | the average surprise when the truth is p but you **believe q** |
| **KL divergence** `KL(p‖q)` | `H(p, q) − H(p)` | the **extra** surprise caused by believing the wrong q |

The KL divergence is never negative, and it is 0 only when q = p. It is **not symmetric**: `KL(p‖q)` and `KL(q‖p)`
are different. With the natural log, the unit is the **nat**. With `log₂` it is the **bit** (Day 27 uses bits).

**By hand.** A biased coin: the truth is `p = (0.9, 0.1)`.

```text
H(p)    = −(0.9 ln 0.9 + 0.1 ln 0.1)  = 0.9 × 0.1054 + 0.1 × 2.3026  = 0.3251     (a fair coin: ln 2 = 0.6931)
believe q = (0.5, 0.5):  H(p, q) = −(0.9 + 0.1) ln 0.5 = 0.6931          KL = 0.6931 − 0.3251 = 0.3681
believe q = (0.8, 0.2):  H(p, q) = 0.9 × 0.2231 + 0.1 × 1.6094 = 0.3618   KL = 0.3618 − 0.3251 = 0.0367
```

A fair coin is **more** surprising than a biased one. A belief close to the truth costs little extra. A belief
that is **too sure** (0.99) costs more than a belief that is a little unsure (0.8).

```python
import numpy as np
from scipy.stats import entropy

def H(p):
    return -np.sum(np.asarray(p) * np.log(p))
def cross(p, q):
    return -np.sum(np.asarray(p) * np.log(q))

truth = [0.9, 0.1]
print(f"entropy: fair coin {H([0.5, 0.5]):.4f} ({entropy([0.5, 0.5], base=2):.0f} bit), "
      f"0.9/0.1 {H(truth):.4f} ({entropy(truth, base=2):.3f} bits), 0.99/0.01 {H([0.99, 0.01]):.4f}")
print("belief q        cross-entropy   KL by hand   KL scipy   KL(q||p) reversed")
for q in ([0.5, 0.5], [0.8, 0.2], [0.99, 0.01]):
    print(f"{str(q):<14}{cross(truth, q):>12.4f}{cross(truth, q) - H(truth):>13.4f}{entropy(truth, q):>11.4f}{entropy(q, truth):>14.4f}")
# one row of log loss IS a cross-entropy: the truth is "y = 1 for sure" = (0, 1), the belief is (1 - p, p)
p = 0.7
print(f"row with y = 1 and p = {p}: log loss {-np.log(p):.4f}   cross-entropy of (0, 1) and (0.3, 0.7): "
      f"{-(0 * np.log(0.3) + 1 * np.log(0.7)):.4f}")
```
```output
entropy: fair coin 0.6931 (1 bit), 0.9/0.1 0.3251 (0.469 bits), 0.99/0.01 0.0560
belief q        cross-entropy   KL by hand   KL scipy   KL(q||p) reversed
[0.5, 0.5]          0.6931       0.3681     0.3681        0.5108
[0.8, 0.2]          0.3618       0.0367     0.0367        0.0444
[0.99, 0.01]        0.4696       0.1445     0.1445        0.0713
row with y = 1 and p = 0.7: log loss 0.3567   cross-entropy of (0, 1) and (0.3, 0.7): 0.3567
```

**The link to log loss.** For one row, the truth is "this label, for sure": `(0, 1)` or `(1, 0)`. Its entropy is 0.
So the cross-entropy of that row is exactly its log loss, and it also equals the KL divergence. **Log loss is the
average cross-entropy between the true labels and the model's probabilities.** Minimising it pulls the model's belief
toward the truth.

**Quick check:** What is the entropy of a coin that always lands heads, `p = (1, 0)`? (Use `0 × ln 0 = 0`.)

**Interview answer:**
> "Entropy is the average surprise of a distribution. Cross-entropy is the average surprise when the truth is p but I believe q. KL divergence is cross-entropy minus entropy: the extra cost of believing q. It is never negative and not symmetric. Log loss is the cross-entropy between the true labels and the predicted probabilities."

---

## 5. Why cross-entropy and not squared error?

There are two reasons.

**Reason 1: each loss comes from an assumption about noise.** For a number y with Gaussian noise around a
prediction ŷ (Day 16 gave the Normal formula; here `s` is the noise spread), the log-likelihood of one row is

```text
ln [ 1/(s√(2π)) · exp(−(y − ŷ)² / (2s²)) ]  =  −ln(s√(2π)) − (y − ŷ)² / (2s²)
```

The first part does not depend on the weights. So **maximising** this likelihood is the same as **minimising**
`(y − ŷ)²`. **Squared error (MSE) is the MLE under Gaussian noise**. A yes/no label is not Gaussian. It is a coin
flip, and its MLE is the **log loss** of section 3.

**Reason 2: the slope.** Let `z` be the score and `p = σ(z)`. For a row with y = 1, section 6 shows:

```text
log loss     slope in z:   p − 1
squared error (p − 1)²     slope in z:   2 (p − 1) · p (1 − p)
```

The squared-error slope has the extra factor `p(1 − p)`. It is **almost 0 when the model is confidently wrong**:

```python
import numpy as np
from scipy.special import expit

print("row with y = 1:       p    log loss   squared error   slope in z, log loss   slope in z, squared error")
for z in [-6, -2, 0, 2]:
    p = expit(z)
    print(f"z = {z:>2}{p:>14.4f}{-np.log(p):>11.4f}{(1 - p) ** 2:>14.4f}{p - 1:>21.4f}{2 * (p - 1) * p * (1 - p):>28.4f}")
```
```output
row with y = 1:       p    log loss   squared error   slope in z, log loss   slope in z, squared error
z = -6        0.0025     6.0025        0.9951              -0.9975                     -0.0049
z = -2        0.1192     2.1269        0.7758              -0.8808                     -0.1850
z =  0        0.5000     0.6931        0.2500              -0.5000                     -0.2500
z =  2        0.8808     0.1269        0.0142              -0.1192                     -0.0250
```

At z = −6 the model says p = 0.0025 for a row that is really positive. Log loss gives a strong push (slope −0.9975).
Squared error gives almost none (−0.0049), so training nearly stops **exactly when the model is most wrong**.

![Loss of one row against the probability given to its true label](plots/one_row_loss.png)

Log loss rises without limit as the probability of the true label goes to 0. Squared error stops at 1.

Look at the last two columns of the table. The log-loss slope only **rises** as z grows (−0.9975, −0.8808,
−0.5000, −0.1192): one smooth bowl. That is **convex**. The squared-error slope first gets **more** negative
(−0.0049, −0.1850, −0.2500) and then less (−0.0250): the curve bends both ways, so it is **not convex** and it has
a flat part on the left. (With many rows, log loss stays convex in w and b. The proof needs the second derivative of
Day 32.) Squared error on probabilities is still fine as an **evaluation** number (the Brier score of Day 22), but
not as the training loss of a sigmoid model.

**Quick check:** For which kind of target is squared error the MLE: yes/no labels or numbers with Gaussian noise?

**Interview answer:**
> "Cross-entropy is the maximum-likelihood loss for yes or no labels, and squared error is the maximum-likelihood loss for Gaussian noise. With a sigmoid, squared error has a vanishing slope when the model is confidently wrong, while log loss has a strong slope and is convex (one bowl, no false valleys)."

---

## 6. The gradient: `(1/n) Xᵀ (p − y)`

We need the slope of the log loss with respect to every weight. This is the chain rule of Day 5. For **one row**,
with `z = w·x + b` and `p = σ(z)`:

```text
loss          L = −[ y ln p + (1 − y) ln(1 − p) ]
step 1        dL/dp = −y/p + (1 − y)/(1 − p)
step 2        dp/dz = p (1 − p)                  (the sigmoid slope: σ' = σ(1 − σ), Day 17)
step 3        dL/dz = [ −y/p + (1 − y)/(1 − p) ] · p (1 − p) = −y(1 − p) + (1 − y)p = p − y
step 4        dz/dwⱼ = xⱼ,   dz/db = 1     →     dL/dwⱼ = (p − y)·xⱼ,   dL/db = p − y
```

Average over the rows. In matrix form, with `p − y` as a column of errors:

```text
∇w = (1/n) Xᵀ (p − y)           ∇b = mean(p − y)              with an L2 penalty: ∇w = (1/n) Xᵀ (p − y) + λ w
```

**This is the same shape as linear regression** (Day 6): there the error was `ŷ − y`, with `ŷ = Xw + b`. The only
change is the prediction: `p = σ(Xw + b)`. The error `p − y` is a probability error, between −1 and 1. The penalty
does not touch b.

**By hand.** 4 tiny rows (made for practice): x = 1, 2, 3, 4 and y = 0, 0, 1, 1. Start at w = 0, b = 0, with α = 1.

```text
p = σ(0) = 0.5 for every row            p − y = 0.5, 0.5, −0.5, −0.5
∇w = (1×0.5 + 2×0.5 + 3×(−0.5) + 4×(−0.5)) / 4 = −2 / 4 = −0.5          ∇b = 0 / 4 = 0
new w = 0 − 1 × (−0.5) = 0.5          new b = 0         the loss falls from ln 2 = 0.6931 to 0.6539
```

```python
import numpy as np
from scipy.special import expit

x = np.array([[1.0], [2.0], [3.0], [4.0]])
y = np.array([0, 0, 1, 1])

def loss(w, b):
    p = expit(x @ w + b)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

w, b = np.zeros(1), 0.0
p = expit(x @ w + b)
grad_w, grad_b = x.T @ (p - y) / len(y), np.mean(p - y)          # the formula
print("formula:  grad_w", grad_w, " grad_b", grad_b, "  loss", round(loss(w, b), 4))
tiny = 1e-6                                                      # a numeric slope: change one number a tiny bit
numeric_w = (loss(w + tiny, b) - loss(w - tiny, b)) / (2 * tiny)
numeric_b = (loss(w, b + tiny) - loss(w, b - tiny)) / (2 * tiny)
print("numeric slopes agree with the formula:", np.allclose([numeric_w, numeric_b], [grad_w[0], grad_b], atol=1e-6))
w, b = w - 1.0 * grad_w, b - 1.0 * grad_b                        # one step with alpha = 1
print("after one step: w =", w, " b =", b, "  loss", round(loss(w, b), 4))
```
```output
formula:  grad_w [-0.5]  grad_b 0.0   loss 0.6931
numeric slopes agree with the formula: True
after one step: w = [0.5]  b = 0.0   loss 0.6539
```

**When it fits.** Log loss is the right training loss when you need probabilities. A few very confident mistakes
(for example wrong labels) hurt it much more than they hurt accuracy.

**Quick check:** A row has y = 1 and the model says p = 0.9. What is `dL/dz`? Does z go up or down?

**Interview answer:**
> "For one row, the derivative of log loss with respect to the score is p minus y. Multiplying by the inputs gives the gradient for the weights, so the full gradient is X transpose times p minus y, divided by n. It has the same form as linear regression, with the sigmoid inside the prediction."

---

## 7. Training from scratch, and measuring it

The algorithm is the one of Day 6 with the new slope. The data is the **full** breast cancer set: 30 numbers for
each lump. Day 17 used only two of them. We check the labels, split as on Day 1, and **scale with the training
numbers only** (Day 11). Section 8 shows why scaling matters.

```python
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

data = load_breast_cancer(as_frame=True)
print("target names, in the order 0, 1:", [str(name) for name in data.target_names])
X, y = data.data.to_numpy(), (data.target == 0).astype(int).to_numpy()      # y = 1: malignant, the positive class
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]                # 70% and 15%; the 86 test rows are not used
Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)  # scaled with TRAINING numbers only

def mean_log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)                    # log(0) would be minus infinity
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def train_logistic(Z, y, alpha, steps, lam=0.0, tol=0.0):
    n = len(y)
    w, b, history = np.zeros(Z.shape[1]), 0.0, []
    for step in range(steps):
        p = expit(Z @ w + b)
        history.append(mean_log_loss(y, p))             # the log loss before this step
        grad_w, grad_b = Z.T @ (p - y) / n + lam * w, np.mean(p - y)       # lam * w is the L2 penalty
        if np.hypot(np.linalg.norm(grad_w), grad_b) < tol:                  # stop: the slope is almost 0
            break
        w, b = w - alpha * grad_w, b - alpha * grad_b
    return w, b, history

C = 1.0
lam = 1 / (C * len(train))                              # scikit-learn's C is 1 / (lambda * n)
w, b, history = train_logistic(Z[train], y[train], alpha=2.0, steps=20_000, lam=lam, tol=1e-7)
print("log loss at steps 0, 9, 99, 999:", [round(float(history[i]), 4) for i in (0, 9, 99, 999)])

library = LogisticRegression(C=C, tol=1e-12, max_iter=100_000).fit(Z[train], y[train])
ours, theirs = expit(Z[val] @ w + b), library.predict_proba(Z[val])[:, 1]
print(f"validation log loss: ours {mean_log_loss(y[val], ours):.4f}   scikit-learn {log_loss(y[val], theirs):.4f}")
print("probabilities differ by less than 0.001:", np.abs(ours - theirs).max() < 1e-3)
print("weights differ by less than 1% of their size:", np.linalg.norm(w - library.coef_[0]) < 0.01 * np.linalg.norm(w))

share = y[train].mean()                                 # the baseline of section 3: always the training share
print(f"\n{'model':<34}{'train loss':>11}{'val loss':>10}{'val right':>10}")
for name, p_train, p_val in [(f"baseline: always p = {share:.4f}", np.full(398, share), np.full(85, share)),
                             ("logistic regression, from scratch", expit(Z[train] @ w + b), ours)]:
    print(f"{name:<34}{mean_log_loss(y[train], p_train):>11.4f}{mean_log_loss(y[val], p_val):>10.4f}"
          f"{((p_val >= 0.5) == y[val]).sum():>8} of 85")
```
```output
target names, in the order 0, 1: ['malignant', 'benign']
log loss at steps 0, 9, 99, 999: [0.6931, 0.0724, 0.0552, 0.0513]
validation log loss: ours 0.1110   scikit-learn 0.1110
probabilities differ by less than 0.001: True
weights differ by less than 1% of their size: True

model                              train loss  val loss val right
baseline: always p = 0.3819            0.6650    0.6454      56 of 85
logistic regression, from scratch      0.0513    0.1110      83 of 85
```

The two models agree. We compared with **the same penalty** (`C = 1`), because without a penalty there is no
answer to find here. Section 8 explains why. (The functions `train_logistic` and `mean_log_loss` are saved in
`logistic_tools.py`, so that the next blocks can import them.)

![Training log loss against the step, with raw and with scaled numbers](plots/loss_curves.png)

**Measure.** The metrics are log loss (lower is better) and accuracy. The baseline is the constant share of
section 3. The model beats it by a wide margin on both. **Accuracy and log loss can disagree**: accuracy only asks
"on which side of 0.5?", and log loss also asks "how sure?". On 85 rows, one row is 1.2 points of accuracy. The
trained weights sit at the **minimum** of the loss: moving a weight either way raises it (dataset practice,
lesson 4). Day 20 teaches better metrics than accuracy.

**Who does what.** **You** choose α, the number of steps and the stop rule. **The computer** scores every row,
computes the error `p − y`, builds the slope and moves the weights. The loss curve should **fall and then flatten**.
If it rises, α is too large (Day 6).

**Quick check:** (a) Why do we add `lam * w` to the gradient of the weights but not to the gradient of b?
(b) Why is 0.6931 the log loss of a model that always says p = 0.5?

**Interview answer:**
> "I start with zero weights, compute the probabilities, the error p minus y and the gradient, and step against it. I stop when the gradient is almost zero. I scale the features first. I compare the loss with a baseline and my result with scikit-learn on validation data."

---

## 8. Improve: unscaled → scaled → tuned α → L2 penalty

**The ladder**, scored on the **validation rows** with log loss (lower is better). Training loss is shown too.
We use no penalty on V1 to V3.

```python
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from logistic_tools import mean_log_loss, train_logistic

data = load_breast_cancer(as_frame=True)
X, y = data.data.to_numpy(), (data.target == 0).astype(int).to_numpy()      # y = 1: malignant
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
biggest = X[train].max(axis=0)
print("the largest value of each raw feature goes from", biggest.min().round(3), "to", biggest.max().round(1))

def report(name, F, alpha, steps):
    w, b, _ = train_logistic(F[train], y[train], alpha, steps)
    p_train, p_val = expit(F[train] @ w + b), expit(F[val] @ w + b)
    print(f"{name:<32}{alpha:>8}{steps:>8}{mean_log_loss(y[train], p_train):>8.4f}"
          f"{mean_log_loss(y[val], p_val):>8.4f}{((p_val >= 0.5) == y[val]).sum():>7}")

print(f"{'version':<32}{'alpha':>8}{'steps':>8}{'train':>8}{'val':>8}{'right':>7}")
for alpha in [1e-4, 1e-5, 1e-6]:
    report("V1 raw numbers", X, alpha, 2000)
report("V1 raw numbers, more steps", X, 1e-5, 20_000)
report("V2 scaled (first guess)", Z, 0.1, 2000)
for alpha in [0.01, 0.03, 0.3, 1.0]:
    report("V3 scaled, other alpha", Z, alpha, 2000)
```
```output
the largest value of each raw feature goes from 0.03 to 4254.0
version                            alpha   steps   train     val  right
V1 raw numbers                    0.0001    2000  0.3054  0.5389     75
V1 raw numbers                     1e-05    2000  0.2194  0.2987     75
V1 raw numbers                     1e-06    2000  0.3677  0.4145     74
V1 raw numbers, more steps         1e-05   20000  0.1832  0.2590     75
V2 scaled (first guess)              0.1    2000  0.0496  0.1133     84
V3 scaled, other alpha              0.01    2000  0.0846  0.1133     84
V3 scaled, other alpha              0.03    2000  0.0643  0.1059     84
V3 scaled, other alpha               0.3    2000  0.0397  0.1488     83
V3 scaled, other alpha               1.0    2000  0.0300  0.2152     83
```

**Read it honestly.**
- **V1 → V2 is the big step.** The largest raw values range from 0.03 to 4254, so one α cannot suit all weights. Both
  α = 0.0001 and α = 0.000001 end worse than α = 0.00001, and even the best raw run jumps around in its first
  steps (the picture in section 7). 10 times more steps only brings it to 0.2590. Scaled numbers train well with an
  ordinary α.
- **V3: the best α for 2000 steps is 0.03**, and this is not only about speed. In these rows the two classes can be
  separated **perfectly** (the table of C below: every training row is right for a weak penalty). So with **no
  penalty** the loss keeps falling and the weights keep growing. A larger α walks farther in 2,000 steps, and
  validation loss **rises** (0.2152 at α = 1). Picking α here is picking **when to stop**: this is called **early
  stopping**. (α = 0.01 and α = 0.1 give the same 0.1133 by chance: one stops before the best point on the way, the
  other after it.)
- Validation accuracy hardly moves: one row is 1.2 points.

**The L2 penalty (V4).** Add `½λ Σw²` to the loss (the Ridge idea of Day 14). Its gradient adds `λw`, as in
section 6. The intercept is not penalised. The size of λ is set by `C = 1/(λn)`: **a small C is a strong penalty**.

```python
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from logistic_tools import mean_log_loss, train_logistic

data = load_breast_cancer(as_frame=True)
X, y = data.data.to_numpy(), (data.target == 0).astype(int).to_numpy()      # y = 1: malignant
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)

print(f"{'C':>8}{'train loss':>12}{'val loss':>10}{'val right':>10}{'size of w':>11}{'train right':>12}")
best_loss, best_C = np.inf, None
for C in [0.01, 0.03, 0.1, 0.3, 1, 10, 100, 10_000]:
    model = LogisticRegression(C=C, tol=1e-10, max_iter=100_000).fit(Z[train], y[train])
    val_loss = log_loss(y[val], model.predict_proba(Z[val])[:, 1])
    if val_loss < best_loss:
        best_loss, best_C = val_loss, C
    print(f"{C:>8}{log_loss(y[train], model.predict_proba(Z[train])[:, 1]):>12.4f}{val_loss:>10.4f}"
          f"{(model.predict(Z[val]) == y[val]).sum():>10}{np.linalg.norm(model.coef_):>11.1f}{model.score(Z[train], y[train]):>12.4f}")

w, b, _ = train_logistic(Z[train], y[train], alpha=2.0, steps=20_000, lam=1 / (best_C * 398), tol=1e-7)
print(f"\nbest C on validation: {best_C}")
print(f"our training with this C: validation log loss {mean_log_loss(y[val], expit(Z[val] @ w + b)):.4f}, "
      f"right {((expit(Z[val] @ w + b) >= 0.5) == y[val]).sum()} of 85")
```
```output
       C  train loss  val loss val right  size of w train right
    0.01      0.1838    0.1894        82        0.8      0.9472
    0.03      0.1295    0.1440        82        1.2      0.9724
     0.1      0.0907    0.1162        84        1.8      0.9799
     0.3      0.0678    0.1055        84        2.5      0.9849
       1      0.0513    0.1110        83        3.7      0.9874
      10      0.0294    0.1947        83        8.9      0.9925
     100      0.0110    0.4341        82       24.8      1.0000
   10000      0.0004    0.9938        81       85.1      1.0000

best C on validation: 0.3
our training with this C: validation log loss 0.1055, right 84 of 85
```

![The effect of the penalty](plots/penalty_effect.png)

**Read it honestly.**
- With a **tiny penalty** (C = 10,000) every training row is right, the weights are large, and validation loss is
  bad. With a **huge penalty** (C = 0.01) the model is too simple. The best C is in the middle (**C = 0.3** here).
- **V4 (0.1055) is practically the same as the best V3 (0.1059).** The penalty did not win in a way that matters (the
  gap is 0.0004), and both were picked as the best of several tries on the same validation rows, so both are a little
  optimistic. What the penalty adds is a **single answer**: the penalised loss has one minimum, so α now sets only the
  **speed**, not the result. With
  `C = 1`, α = 0.1 needs about 34,900 steps, α = 2 about 1,700, α = 8 about 400, and α = 16 never settles: the loss
  jumps around (dataset practice, lesson 6).

**Quick check:** Which C is the strong penalty: 0.01 or 100?

**Interview answer:**
> "I scale the features first, because gradient descent with raw features needs a tiny step size and still trains badly. Without a penalty, perfectly separable data gives weights that grow without limit. An L2 penalty, set by C in scikit-learn, makes the minimum unique. I choose C on validation data."

---

## 9. Error analysis: which rows cost the most?

```python
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from logistic_tools import train_logistic

data = load_breast_cancer(as_frame=True)
X, y = data.data.to_numpy(), (data.target == 0).astype(int).to_numpy()      # y = 1: malignant
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
Z = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
w, b, _ = train_logistic(Z[train], y[train], alpha=2.0, steps=20_000, lam=1 / (0.3 * 398), tol=1e-7)
p = expit(Z[val] @ w + b)
loss = -np.where(y[val] == 1, np.log(p), np.log(1 - p))             # the loss of each validation row
worst = np.argsort(loss)[::-1][:5]
print("the 5 rows with the largest loss (of 85):")
for i in worst:
    print(f"  row {val[i]:>3}  truth {'malignant' if y[val][i] else 'benign   '}  p = {p[i]:.3f}  loss {loss[i]:.3f}  "
          f"{'WRONG' if (p[i] >= 0.5) != y[val][i] else 'right'}")
print(f"total validation log loss {loss.mean():.4f};  the worst 3 rows give {loss[worst[:3]].sum() / loss.sum():.0%} of it")
unsure = (p > 0.1) & (p < 0.9)
print("rows with 0.1 < p < 0.9 (not sure):", unsure.sum(), " wrong among them:",
      (unsure & ((p >= 0.5) != y[val])).sum(), " their loss added up:", loss[unsure].sum().round(2))
k = worst[0]                                                        # the row with the largest loss
pull = Z[val][k] * w                                                # what each feature adds to the score z
for j in np.argsort(pull)[:3]:
    print(f"  pushes row {val[k]} toward benign: {data.feature_names[j]:<22} z-score {Z[val][k][j]:+.2f}  adds {pull[j]:+.2f} to the score")
```
```output
the 5 rows with the largest loss (of 85):
  row 297  truth malignant  p = 0.009  loss 4.732  WRONG
  row  81  truth benign     p = 0.419  loss 0.542  right
  row  13  truth malignant  p = 0.616  loss 0.484  right
  row 385  truth malignant  p = 0.687  loss 0.375  right
  row 396  truth benign     p = 0.295  loss 0.350  right
total validation log loss 0.1055;  the worst 3 rows give 64% of it
rows with 0.1 < p < 0.9 (not sure): 13  wrong among them: 0  their loss added up: 3.44
  pushes row 297 toward benign: worst symmetry         z-score -1.50  adds -1.02 to the score
  pushes row 297 toward benign: worst concavity        z-score -0.99  adds -0.57 to the score
  pushes row 297 toward benign: worst smoothness       z-score -0.79  adds -0.45 to the score
```

- **A few rows carry most of the loss.** The worst 3 rows give 64% of the total. One of them is the **only wrong
  row**: a malignant lump that the model called benign with p = 0.009. Its loss, 4.732, is about half of the whole
  total. The features that pull it most toward benign are `worst symmetry` (z-score −1.50), `worst concavity`
  (−0.99) and `worst smoothness` (−0.79): this lump is below the training average on all three, and the weights of
  these features are positive, so each one pulls its score down.
- The 13 rows that are not sure (0.1 < p < 0.9) are all **right**, and together they cost 3.44. The one confident
  mistake costs 4.73, more than all of them together.

**Quick check:** Why can two models with the same accuracy have different log loss?

**Interview answer:**
> "I sort the validation rows by their loss. A small number of confident mistakes usually carries most of the total. Log loss sees how sure the model was, and accuracy does not, so I look at both."

---

## 10. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `LogisticRegression(C=...)` | finds w and b with a smart solver (lbfgs) | the normal choice | `C` is the **inverse** of the penalty strength, and the default `C = 1` is already a penalty. In scikit-learn 1.8 `penalty=None` is deprecated: use a very large `C` |
| `sklearn.metrics.log_loss` | the log loss | scoring probabilities | give it **probabilities**, not labels. It clips `p` for you |
| `scipy.stats.entropy` | entropy, and KL if you give two distributions | checking your own formulas | natural log by default. `base=2` gives bits |
| `scipy.special.expit`, `xlogy` | a safe sigmoid; `x·ln y` with `0·ln 0 = 0` | your own training code | `np.log(0)` gives `-inf` |
| `StandardScaler` | scale with the training mean and std | before gradient descent or a penalty | fit it on training rows only (Day 11) |

---

## 11. The workflow and the day summary

```text
1. Check the label codes. Say which class is positive. Split first. Scale with the training numbers.
2. Loop: p = sigmoid(Z w + b);  error = p - y;  w -= alpha * (Z' error / n + lam * w);  b -= alpha * mean(error).
3. Watch the loss curve. Stop when the slope is almost 0. Compare with the baseline and with scikit-learn.
4. Choose C on validation rows.
```

| Idea | One line |
|---|---|
| Likelihood, MLE | the probability of the data as a function of the parameters; pick the largest. For a coin: the share of heads |
| Log loss | `−(1/n) Σ [y ln p + (1 − y) ln(1 − p)]` = negative average log-likelihood |
| Entropy, cross-entropy, KL | average surprise; surprise when you believe q; the extra surprise `H(p, q) − H(p)` |
| MSE vs log loss | MSE is the MLE for Gaussian noise; log loss for yes/no data; MSE has a vanishing slope on a confident mistake |
| Gradient | `(1/n) Xᵀ (p − y)` (+ `λw`): the same shape as linear regression |
| Scaling, L2 penalty | raw numbers need a tiny α; the penalty gives one answer, `C = 1/(λn)`, chosen on validation rows |

**Done when:** you can derive, on one page, why log loss follows from maximum likelihood (section 3), and your
from-scratch model matches `LogisticRegression` within 1%.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
Day 19 extends the sigmoid to many classes: the softmax.
