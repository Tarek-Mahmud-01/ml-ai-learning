# Day 17 — Logistic regression I: odds, log-odds and the sigmoid

[← Chapter page](../README.md)

On Day 16 a probability came from counting words. Today a model makes a probability from **numbers**, starting
from the **line** that you know from Part 2.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

| Symbol | Say it | Meaning |
|---|---|---|
| `z` | "z" | the **score**: any number, from the line `w·x + b` |
| `w·x` | "w dot x" | w₁x₁ + w₂x₂ + ...: multiply in pairs, then add |
| `σ(z)` | "sigma of z" | the **sigmoid** function (today σ is **not** a standard deviation) |
| `e`, `ln` | "e", "natural log" | e = 2.718...; `ln(a)` is the power of e that gives a, so `e^(ln a) = a` |
| `p`, `ŷ` | "p", "y hat" | the predicted probability of the positive class, and the predicted label |

---

## 1. The problem: a probability for yes or no

**A story.** A lab measures cells from a lump in the breast. A model gives the doctor a **probability** that the
lump is **malignant** (cancer) and not **benign** (not cancer). The doctor decides. Today is a **learning
exercise**, not a medical tool.

Our data is the **Breast Cancer Wisconsin (Diagnostic)** set in scikit-learn: 569 lumps, 30 numbers each, measured
from an image of cells. We use only two: `mean radius` (size of the cell nuclei) and `mean texture` (how much the
grey level varies). They are easy to explain. We did not search for the best pair.

**Check the labels by code.** Never trust your memory about what 0 means.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer(as_frame=True)
print("target names, in the order 0, 1:", [str(name) for name in data.target_names])
y = (data.target == 0).astype(int)                      # OUR label: 1 = malignant (the positive class)
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]                # 70% and 15%; the 86 test rows are not used
print(f"malignant: all {y.sum()} of {len(y)}, train {y.iloc[train].sum()} of {len(train)}, "
      f"validation {y.iloc[val].sum()} of {len(val)}")
```
```output
target names, in the order 0, 1: ['malignant', 'benign']
malignant: all 212 of 569, train 152 of 398, validation 29 of 85
```

In scikit-learn, target **0 is malignant** and 1 is benign. We **flip** it, so that the **positive class,
y = 1, is malignant**: the thing that we look for.

**Quick check:** What would `data.target.mean()` measure: the share of malignant or of benign lumps?

**Interview answer:**
> "Before I model, I check how the classes are coded and I say which class is positive. In the scikit-learn breast cancer data, 0 means malignant, so I flip it to make malignant the positive class."

---

## 2. First try: linear regression on 0 and 1

**The idea:** the answer is 0 or 1. Fit the line of Part 2 to these numbers, and say "malignant" if the line
gives 0.5 or more.

**By hand on 6 tiny points** (made for practice): x = 1, 2, 3 have y = 0, and x = 4, 5, 6 have y = 1.
With the least-squares formulas of Day 4:

```text
mean x = 3.5,  mean y = 0.5
w = Σ(x − 3.5)(y − 0.5) / Σ(x − 3.5)² = 4.5 / 17.5 = 0.257        b = 0.5 − 0.257 × 3.5 = −0.4
line at x = 1:  −0.143        line at x = 6:  1.143        line = 0.5 at x = 3.5
```

Two problems appear. **First**, −0.143 and 1.143 cannot be probabilities. **Second**, watch what one more
**correct and easy** positive point does:

```python
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

for extra in [[], [30]]:
    x = np.array([1, 2, 3, 4, 5, 6] + extra, dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1] + [1] * len(extra))
    line = LinearRegression().fit(x[:, None], y)
    curve = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(x[:, None], y)
    cross_line = (0.5 - line.intercept_) / line.coef_[0]
    cross_curve = -curve.intercept_[0] / curve.coef_[0, 0]
    print(f"extra points {str(extra):<5} line = 0.5 at x = {cross_line:.2f} (value at x = 4: "
          f"{line.predict([[4]])[0]:.3f})   logistic = 0.5 at x = {cross_curve:.2f}")
```
```output
extra points []    line = 0.5 at x = 3.50 (value at x = 4: 0.629)   logistic = 0.5 at x = 3.50
extra points [30]  line = 0.5 at x = 4.50 (value at x = 4: 0.487)   logistic = 0.5 at x = 3.50
```

The new point is clearly positive. But the line must get **close in value** to it, so it turns flatter. Its 0.5
point moves from 3.5 to 4.50, and now x = 4 (a positive) is called negative. **Logistic regression**, which we
build today, keeps its 0.5 point at 3.5. (These six points can be split perfectly, so a steeper curve always fits a
little better. We stop it with the penalty `C=1e6`; Day 18 explains the penalty.)

**On the real data** (radius and texture), the line also leaves the range from 0 to 1:

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LinearRegression

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
line = LinearRegression().fit(X[train], y[train])
for name, rows in [("train", train), ("validation", val)]:
    out = line.predict(X[rows])
    print(f"{name:<11} smallest {out.min():.3f}  largest {out.max():.3f}  "
          f"below 0: {(out < 0).sum():>2}  above 1: {(out > 1).sum():>2}  of {len(rows)}")
```
```output
train       smallest -0.399  largest 1.765  below 0: 48  above 1: 31  of 398
validation  smallest -0.274  largest 1.356  below 0:  7  above 1:  5  of 85
```

![A straight line and an S-shaped curve fitted to the 0 and 1 labels](plots/linear_vs_logistic.png)

| Linear regression on 0/1 | Why it is a problem |
|---|---|
| outputs below 0 and above 1 | they are not probabilities |
| an easy far point moves the boundary | squared error punishes "too far on the **right** side" |
| it assumes a straight change in the probability | a probability must flatten near 0 and near 1 |

**Quick check:** In the tiny data, what does the first line give at x = 5? Can a line like this give a value above 1?

**Interview answer:**
> "Linear regression on 0 and 1 labels can predict values below 0 or above 1, so they are not probabilities. Squared error also lets easy points far from the boundary move the boundary. Logistic regression handles both much better."

---

## 3. New maths 1: odds

**A story.** A friend says the odds that your team wins are "**3 to 1**". For every 1 time they lose, they win
3 times.

**Definition:** The **odds** of an event are the probability that it happens **divided by** the probability that
it does not.

```text
odds = p / (1 − p)                    and back:   p = odds / (1 + odds)
```

| Step | What you do | Example: p = 0.75 |
|---|---|---|
| 1 | find 1 − p | 0.25 |
| 2 | divide p by it | 0.75 / 0.25 = **3** ("3 to 1") |
| back | odds / (1 + odds) | 3 / 4 = 0.75 |

| p | 0.01 | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | 0.99 |
|---|---|---|---|---|---|---|---|
| odds | 0.0101 | 0.111 | 0.333 | **1** | 3 | 9 | 99 |

Odds are never negative, and they have **no upper limit**. Odds of 1 mean "equally likely".
In our training rows, 152 lumps are malignant and 246 are benign: the odds of malignant are 152 / 246 = **0.618**.

**Quick check:** p = 0.8. What are the odds? The odds are 4 to 1 **against** an event (it fails 4 times for each
success). What is p?

**Interview answer:**
> "Odds are p divided by one minus p. A probability of 0.75 means odds of 3. Odds go from 0 to infinity, and odds of 1 mean a 50 percent chance."

---

## 4. New maths 2: log-odds (the logit)

Odds are still lopsided. "9 to 1 for" is the number 9, but "9 to 1 against" is 0.111. A logarithm fixes this.

**Definition:** The **log-odds**, or **logit**, is the natural logarithm of the odds:
`logit(p) = ln( p / (1 − p) )`.

| p | 0.01 | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 | 0.99 |
|---|---|---|---|---|---|---|---|
| odds | 0.0101 | 0.111 | 0.333 | 1 | 3 | 9 | 99 |
| log-odds | −4.60 | −2.20 | −1.10 | **0** | 1.10 | 2.20 | 4.60 |

- Log-odds can be **any number**, negative or positive. That is exactly what a **line** gives.
- They are **symmetric**: p and 1 − p give the same size with the opposite sign.
- `ln` turns **multiplying into adding**: `ln(a × c) = ln a + ln c`. Section 8 uses the same idea backwards.

**The key idea of logistic regression:** let the **line** give the **log-odds**: `logit(p) = z = w·x + b`.

**Quick check:** What is the log-odds of p = 0.5? Is the log-odds of 0.2 positive or negative?

**Interview answer:**
> "The logit is the natural log of the odds. It maps a probability between 0 and 1 to any real number, so a linear model can predict it. Logistic regression is linear in the log-odds."

---

## 5. New maths 3: the sigmoid

We have the log-odds z. We want p. **Solve** `ln(p / (1 − p)) = z` for p:

```text
p / (1 − p) = e^z                 (undo ln with e^)
p = e^z − e^z · p                 (multiply by 1 − p)
p · (1 + e^z) = e^z               (collect p)
p = e^z / (1 + e^z) = 1 / (1 + e^(−z))     (divide top and bottom by e^z)
```

**Definition:** The **sigmoid** (or **logistic function**) is `σ(z) = 1 / (1 + e^(−z))`. It **squashes** any
number into the range between 0 and 1. It is the **opposite (inverse)** of the logit.

**By hand** for z = 2: `e^(−2) = 0.135`, so `σ(2) = 1 / 1.135 = 0.881`.

| z | −4 | −2 | −1 | 0 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|
| σ(z) | 0.018 | 0.119 | 0.269 | **0.5** | 0.731 | 0.881 | 0.982 |

![The sigmoid curve with the points of the table](plots/sigmoid.png)

| Property | Meaning |
|---|---|
| σ(0) = 0.5 | a score of 0 means "no side" |
| σ(−z) = 1 − σ(z) | the curve is symmetric |
| always between 0 and 1 in maths | a computer can round it to exactly 0 or 1 for large z |
| steepest at z = 0, flat far away | one step in z changes p most near 0.5 |

**A computer trap.** The formula `e^z / (1 + e^z)` breaks for a large z, because `e^1000` is too large for
the computer. Use `scipy.special.expit`, which is safe.

```python
import numpy as np
from scipy.special import expit, logit

z = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
p = 1 / (1 + np.exp(-z))                                # from scratch
print("ours: ", p.round(3))
print("expit:", expit(z).round(3))
print("logit(p) gives z back:", np.allclose(logit(p), z))
with np.errstate(over="ignore", invalid="ignore"):
    print("naive formula at z = 1000:", np.exp(1000.0) / (1 + np.exp(1000.0)))
print("expit at 1000, -1000 and 40:", expit(1000.0), expit(-1000.0), expit(40.0))
```
```output
ours:  [0.018 0.119 0.269 0.5   0.731 0.881 0.982]
expit: [0.018 0.119 0.269 0.5   0.731 0.881 0.982]
logit(p) gives z back: True
naive formula at z = 1000: nan
expit at 1000, -1000 and 40: 1.0 0.0 1.0
```

`nan` means "not a number". Note the last value: σ(40) is below 1 in maths, but the computer prints 1.0.

**Why this curve, and not another S shape?** It comes directly from "the log-odds are a line". It is also smooth,
with a simple slope, `σ(z)(1 − σ(z))`, that training uses (Day 18). Another S curve, the Normal cdf of Day 16,
gives **probit** regression. So the sigmoid is a natural choice, not the only one.

**Quick check:** σ(3) = 0.953. What is σ(−3)?

**Interview answer:**
> "The sigmoid is one over one plus e to the minus z. It is the inverse of the logit, so it turns a linear score into a probability between 0 and 1. It is smooth, and its derivative is sigma times one minus sigma."

---

## 6. The model: score, probability, decision

**Definition:** **Logistic regression** is a classifier that computes a linear score z, and turns it into the
probability of the positive class with the sigmoid. (The name says "regression" because it fits a line to the
log-odds. Its use is classification.)

| Step | Formula | When | Who decides |
|---|---|---|---|
| 1 score | z = w·x + b | for each row | **training** finds w and b (Day 18) |
| 2 probability | p = σ(z) | for each row | the formula |
| 3 label | ŷ = 1 if p ≥ 0.5, else 0 | when you must act | **you** choose the limit (Day 22) |

`p ≥ 0.5` is the same as `z ≥ 0`, because σ(0) = 0.5 and σ always rises.

**By hand with guessed weights.** We did **not** train these: w = (1.0 for radius, 0.2 for texture), b = −19.
They are **round numbers**. Their boundary passes near the middle of the two class averages of the training rows
(radius 14.7, texture 19.9), and they are close to what training finds in section 8. So they are an easy
guess, not a fair test of guessing.

```text
radius 15, texture 20:  z = 15 + 4.0 − 19 = 0.0      p = σ(0) = 0.5                      → exactly on the limit
radius 17, texture 22:  z = 17 + 4.4 − 19 = 2.4      p = 1 / (1 + e^(−2.4)) = 0.917      → malignant
```

**From scratch:**

```python
import numpy as np
from sklearn.datasets import load_breast_cancer

def predict_proba(X, w, b):
    z = X @ w + b                                       # one score for each row
    return 1 / (1 + np.exp(-z))

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
val = np.random.default_rng(42).permutation(len(y))[398:483]
w, b = np.array([1.0, 0.2]), -19.0                      # guessed, not trained
print("two lumps:", predict_proba(np.array([[15, 20], [17, 22]]), w, b).round(3))
p = predict_proba(X[val], w, b)
print("first 5 validation p:", p[:5].round(3), " true:", y[val][:5])
print(f"right: {((p >= 0.5) == y[val]).sum()} of {len(val)}")
```
```output
two lumps: [0.5   0.917]
first 5 validation p: [0.15  0.078 0.059 0.    0.69 ]  true: [1 0 0 0 1]
right: 76 of 85
```

| Logistic regression is a good choice when | Think of another model when |
|---|---|
| you want a fast, readable **first model** with probabilities | the classes need a curved or very complex boundary (later days) |
| the log-odds are roughly a straight-line function of the features | you cannot add useful new features such as squares or products |

**Quick check:** With the guessed weights, what is z for radius 10 and texture 15? Is p above or below 0.5?

**Interview answer:**
> "Logistic regression computes a linear score, applies the sigmoid to get the probability of the positive class, and compares it with a threshold. A threshold of 0.5 is the same as asking whether the score is at least zero."

---

## 7. The decision boundary

**Definition:** The **decision boundary** is the set of points where the model changes its answer. With the 0.5
limit it is where `p = 0.5`, so `z = 0`.

With two features: `w₁·radius + w₂·texture + b = 0`. Solve for texture:

```text
texture = −(b + w₁ · radius) / w₂          guessed weights:  texture = (19 − radius) / 0.2
radius 15 → texture 20          radius 16 → texture 15          radius 14 → texture 25
```

This is a **straight line**. With three features it is a flat plane, and with more features the same flat shape is
called a **hyperplane**. **Logistic regression has a linear boundary** in the features that you give it. The S shape is in the **probability**, not in the boundary.

![Decision boundary of the fitted model on training rows and validation rows](plots/decision_boundary.png)

- One side of the line gets "malignant", the other "benign". (The fitted weights come in section 8.)
- The dashed lines, p = 0.1 and p = 0.9, are **parallel** to it. Farther from the line, the model is more sure.
- Another probability limit gives another parallel line (Day 22).
- You can get a curved boundary by adding features such as `radius²` (the idea of Day 14). Dataset practice,
  lesson 9, tries it: the boundary bends, but the validation score does not rise here.

**Quick check:** For the guessed weights, on which side is the point radius 20, texture 20?

**Interview answer:**
> "The decision boundary is where the score is zero, so it is a line or a hyperplane in the input features. The probabilities change smoothly in an S shape across it. For a curved boundary I would add non-linear features or use another model."

---

## 8. Reading a weight: the odds ratio

Now we let scikit-learn **find** the weights. (How it does this is Day 18.) By default it also adds a
**penalty** that makes weights smaller (Day 18). With `C=1e6` the penalty is almost zero, so today we read
nearly unpenalised weights.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
train = np.random.default_rng(42).permutation(len(y))[:398]
model = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[train], y[train])
w, b = model.coef_[0], model.intercept_[0]
print(f"weights: radius {w[0]:.4f}, texture {w[1]:.4f}, intercept {b:.4f}")
print(f"odds ratios e^w: radius {np.exp(w[0]):.3f}, texture {np.exp(w[1]):.3f}\n")
for radius, texture in [(12, 18), (15, 20), (17, 22)]:
    p = model.predict_proba([[radius, texture], [radius + 1, texture]])[:, 1]
    odds = p / (1 - p)
    print(f"radius {radius} -> {radius + 1}, texture {texture}:  p {p[0]:.3f} -> {p[1]:.3f}   "
          f"odds {odds[0]:.3f} -> {odds[1]:.3f}   odds ratio {odds[1] / odds[0]:.3f}")
```
```output
weights: radius 1.1054, texture 0.1809, intercept -19.7153
odds ratios e^w: radius 3.020, texture 1.198

radius 12 -> 13, texture 18:  p 0.039 -> 0.110   odds 0.041 -> 0.124   odds ratio 3.020
radius 15 -> 16, texture 20:  p 0.618 -> 0.830   odds 1.620 -> 4.892   odds ratio 3.020
radius 17 -> 18, texture 22:  p 0.955 -> 0.985   odds 21.215 -> 64.075   odds ratio 3.020
```

**Why the odds ratio is always e^w.** Add 1 to x₁ and keep the other features the same. The log-odds grow by w₁.
In odds: `e^(z + w₁) = e^z × e^(w₁)`. So the **odds are multiplied by e^(w₁)**.

**Definition:** `e^w` is the **odds ratio** for a one-unit rise of that feature, **with the other features held
fixed**.

**How to say it:** "With texture fixed, one more unit of mean radius multiplies the model's odds of malignant by
about **3.02**."

| Wrong sentence | Why it is wrong |
|---|---|
| "one more unit adds 1.105 to the probability" | the weight is a change in **log-odds** |
| "one more unit makes malignant 3 times more likely" | the **odds** are tripled, not the probability: in the middle row it goes from 0.618 to 0.830 |
| "a larger weight means a more important feature" | the size depends on the **unit** of the feature |
| "a larger radius **causes** the cancer" | the model shows a link in this data, not a cause (Day 3) |

`e^w` above 1 (w > 0): the odds rise with the feature. Equal to 1: no change. Below 1 (w < 0): the odds fall.

**Units.** One unit of radius and one unit of texture are not the same size of step. To compare, some people use
**one standard deviation** as the step: `e^(w × std)` (dataset practice, lesson 5). When features carry almost
the same information, such as radius and perimeter, their separate weights become hard to read (Day 3,
multicollinearity).

**Quick check:** A weight is −0.7. By what number are the odds multiplied for one more unit? (`e^(−0.7) = 0.497`)

**Interview answer:**
> "A coefficient is the change in log-odds for a one-unit increase, with other features fixed. e to the coefficient is the odds ratio. It is not a fixed change in probability, because that depends on the starting point. Its size also depends on the feature's unit."

---

## 9. From scratch against the library

Our `predict_proba` has only two lines. If we give it the **library's** weights, it must give the **library's**
probabilities.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
model = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[train], y[train])

z = X[val] @ model.coef_[0] + model.intercept_[0]
ours = 1 / (1 + np.exp(-z))
print("classes_:", model.classes_, "-> column 1 of predict_proba is P(y = 1)")
print("same probabilities:", np.allclose(ours, model.predict_proba(X[val])[:, 1]))
print("decision_function is our z:", np.allclose(z, model.decision_function(X[val])))
print("same labels:", np.array_equal((ours >= 0.5).astype(int), model.predict(X[val])))
```
```output
classes_: [0 1] -> column 1 of predict_proba is P(y = 1)
same probabilities: True
decision_function is our z: True
same labels: True
```

**Quick check:** Which method of the model gives z, and which gives p?

**Interview answer:**
> "In scikit-learn, decision_function returns the linear score, predict_proba returns the probabilities in the order of classes_, and predict picks the more likely class, which is the 0.5 rule with two classes. I check classes_ so that I read the right column."

---

## 10. Measure and improve

**Metric:** **accuracy** on the validation rows. **Baseline:** always answer the most common training class,
**benign** (Day 20 teaches better metrics; accuracy alone can hide missed cancers).

**The ladder:** V0 baseline → V1 linear regression with the limit 0.5 → V2 our guessed sigmoid model →
V3 fitted logistic regression.

```python
import numpy as np
from scipy.special import expit
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LinearRegression, LogisticRegression

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
line = LinearRegression().fit(X[train], y[train])
model = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[train], y[train])
most_common = int(y[train].mean() >= 0.5)
versions = {
    "V0 baseline (all benign)": np.full(len(y), most_common),
    "V1 linear regression, 0.5": (line.predict(X) >= 0.5).astype(int),
    "V2 sigmoid, guessed weights": (expit(X @ [1.0, 0.2] - 19) >= 0.5).astype(int),
    "V3 logistic regression": model.predict(X),
}
print(f"{'version':<29}{'train':>6}{'val':>5}{'val accuracy':>14}{'missed cancer':>15}{'false alarm':>13}")
for name, said in versions.items():
    t, v = (said[train] == y[train]).sum(), (said[val] == y[val]).sum()
    print(f"{name:<29}{t:>6}{v:>5}{v / len(val):>14.4f}"
          f"{((said[val] == 0) & (y[val] == 1)).sum():>15}{((said[val] == 1) & (y[val] == 0)).sum():>13}")
```
```output
version                       train  val  val accuracy  missed cancer  false alarm
V0 baseline (all benign)        246   56        0.6588             29            0
V1 linear regression, 0.5       350   74        0.8706             10            1
V2 sigmoid, guessed weights     348   76        0.8941              8            1
V3 logistic regression          352   77        0.9059              7            1
```

(`train` and `val` are the numbers of **right** answers, of 398 and 85.)

**Read it honestly**
- Every model with the two features beats the baseline (56 of 85) clearly.
- On validation, logistic regression gets **77**, the line **74**: **3 rows** more. That is a **small** difference
  on 85 rows. In an extra check over 200 other random train/validation splits, logistic was better in 118, equal
  in 43 and worse in 39 (dataset practice, lesson 7).
- So accuracy is not the only gain. The output is now between 0 and 1 and can be read as a **probability** (Day 22
  checks how good it is), and far easy points hardly pull the boundary.
- The guessed weights get 76. They are round numbers near the fitted ones (section 6), so this shows only that
  small changes in the weights change little. With 30 features guessing is hopeless. We need training (Day 18).

**Quick check:** Why is 0.6588 the score to beat, and not 0.5?

**Interview answer:**
> "I compare with the majority-class baseline, not with 50 percent. Here logistic regression and a thresholded linear regression have similar accuracy. Logistic regression is still the better tool, because its output lies between 0 and 1 and easy points far from the boundary hardly move it."

---

## 11. Error analysis: which points are on the wrong side?

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer(as_frame=True)
X = data.data[["mean radius", "mean texture"]].to_numpy()
y = (data.target == 0).astype(int).to_numpy()
order = np.random.default_rng(42).permutation(len(y))
train, val = order[:398], order[398:483]
model = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(X[train], y[train])
p = model.predict_proba(X[val])[:, 1]
wrong = (p >= 0.5) != y[val]
print("wrong validation rows, most sure mistake first")
for i in sorted(np.where(wrong)[0], key=lambda i: -abs(p[i] - 0.5)):
    r, t = X[val[i]]
    print(f"  radius {r:5.2f}  texture {t:5.2f}  truth {'malignant' if y[val[i]] else 'benign':<10} p = {p[i]:.3f}")
for name, label in [("benign", 0), ("malignant", 1)]:
    print(f"training mean radius, {name:<10}{X[train][y[train] == label, 0].mean():6.2f}")
near = (p > 0.2) & (p < 0.8)
print(f"near the boundary (0.2 < p < 0.8): {wrong[near].sum()} wrong of {near.sum()}")
print(f"farther away:                      {wrong[~near].sum()} wrong of {(~near).sum()}")
```
```output
wrong validation rows, most sure mistake first
  radius 11.76  texture 18.14  truth malignant  p = 0.031
  radius 12.45  texture 15.70  truth malignant  p = 0.043
  radius 13.11  texture 15.56  truth malignant  p = 0.082
  radius 12.46  texture 24.04  truth malignant  p = 0.169
  radius 13.40  texture 20.52  truth malignant  p = 0.233
  radius 16.30  texture 15.70  truth benign     p = 0.758
  radius 13.48  texture 20.82  truth malignant  p = 0.259
  radius 13.73  texture 22.61  truth malignant  p = 0.389
training mean radius, benign     12.05
training mean radius, malignant  17.38
near the boundary (0.2 < p < 0.8): 4 wrong of 21
farther away:                      4 wrong of 64
```

- **7 of the 8 mistakes are missed cancers.** Their `mean radius` is 11.76 to 13.73: near the **benign** average
  (12.05), far below the malignant average (17.38). With only size and texture, they look much like benign lumps.
- Several mistakes are **confident** (p = 0.031, 0.043, 0.082). The model is not "unsure" here. These two numbers
  do **not hold enough information**. More useful features could help. A different limit alone does not fix it:
  at limit 0.2 the model still misses 4 cancers and raises 14 false alarms (dataset practice, lesson 8).
- Near the boundary the model is wrong more often (4 of 21, about 19%) than farther away (4 of 64, about 6%).
  This is what we expect from a useful probability.
- For a cancer test, a **missed cancer** is usually much more costly than a false alarm. So the 0.5 limit is not
  automatically right. Day 22 chooses a limit from costs, on validation data.

**Quick check:** To miss fewer cancers, should the probability limit go below or above 0.5?

**Interview answer:**
> "I list the wrong cases and check how confident the model was. Mistakes near the boundary are expected. Confident mistakes suggest that the features are not enough, or that the data or labels need checking."

---

## 12. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `scipy.special.expit`, `logit` | safe sigmoid and logit | any code that needs them | `logit(0)` and `logit(1)` are −∞ and +∞ |
| `LogisticRegression` | fits w and b | the standard choice | it **penalises** weights by default (`C=1`); check `classes_` |
| `.coef_`, `.intercept_` | the weights and b | reading the model | with more than two classes there are several rows |
| `.predict_proba`, `.decision_function` | p and z | probabilities and scores | column order follows `classes_` |
| `statsmodels` `Logit` (not used today) | weights with intervals and p-values | statistics reports (ideas of Day 8) | add the intercept column yourself |

---

## 13. The workflow and the day summary

```text
1. Check the label codes. Say which class is positive.
2. Split first. Look at training rows only.
3. Score z = w·x + b  →  probability p = σ(z)  →  label: p ≥ 0.5 (a choice).
4. Compare with the majority baseline. Look at both kinds of mistakes.
5. Read weights as odds ratios, with units, and without claiming causes.
```

| Idea | One line |
|---|---|
| Linear on 0/1 | leaves 0 to 1; easy far points move the boundary |
| Odds | p / (1 − p), from 0 to ∞ |
| Log-odds | ln(odds), any number; the line predicts it |
| Sigmoid | 1 / (1 + e^(−z)), the inverse of the logit |
| Boundary | z = 0: a line or hyperplane |
| Weight | change in log-odds; e^w multiplies the odds |
| Right answers of 85 | baseline 56, line 74, guess 76, logistic 77 |

**Done when:** you can turn a weight into the sentence "one more unit multiplies the odds by …", and you can
explain why this is not the same as a change in probability.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
Day 18 shows how training finds w and b.
