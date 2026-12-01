# Day 6 — Gradient descent for linear regression

[← Chapter page](../README.md)

On Day 5 you found the **slope of the cost**. Today you use it to **walk down** the cost bowl, one step at a time.
The same idea trains every neural network later in this book.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

| Symbol | Say it | Meaning |
|---|---|---|
| `∇J` | "grad J" | the **gradient**: the list of all partial derivatives |
| `α` | "alpha" | the **learning rate**: the step size |
| `←` | "becomes" | replace the old value with the new one |
| `v`, `β` | "v", "beta" | the momentum "velocity", and how much of it we keep |
| `λ` | "lambda" | here, a **curvature**: how sharply the bowl bends |
| `z`, `μ`, `σ` | "z", "mu", "sigma" | a scaled feature, and the mean and standard deviation used to scale it |

---

## 1. The idea: walk downhill in fog

**A story.** You stand on a hill in thick fog and want to reach the lowest point. You cannot see it. But you can
feel the ground under your feet. So you step in the **downhill** direction, feel again, and step again.

**Definition:** **Gradient descent (GD)** is a method that lowers a cost by changing the parameters again and
again, each time a small step **opposite** to the gradient.

| Word | Meaning |
|---|---|
| **iterative** | it repeats the same kind of step many times |
| **converge** | get closer and closer to the best values, and settle there |
| **diverge** | move farther and farther away: the cost grows without limit |

| Step | What happens | Who decides |
|---|---|---|
| 1 Start | choose starting values, often 0 | you |
| 2 Gradient | calculate `∇J` at the current values (Day 5) | computer |
| 3 Update | move every parameter opposite to its slope | computer, with **your** α |
| 4 Check | stop? If not, go back to step 2 | computer, with **your** stop rule |

| Good choice when | Not needed when |
|---|---|
| there is **no** direct formula (logistic regression, Day 18; neural networks) | plain linear regression with few features: the closed form is simpler (Days 4 and 7) |
| there are very many weights, or very much data | you cannot choose a step size or check that it converged |

**Quick check 1:** Why do we step **opposite** to the gradient?

**Interview answer:**
> "Gradient descent is an iterative optimiser. It computes the gradient of the loss and moves the parameters a small step in the opposite direction, until a stopping rule is met."

---

## 2. New maths 1: the gradient vector

**Definition:** The **gradient** is the **list** (vector) of all partial derivatives:

```text
∇J = [ ∂J/∂w ,  ∂J/∂b ]
```

**By hand** on the 10 delivery orders of Day 4, at the start `w = 0, b = 0`. Here `d = ŷ − y = −y`.

```text
∂J/∂w = mean(d·x) = −(20·1 + 19·2 + ... + 44·9) ÷ 10 = −1680 ÷ 10 = −168
∂J/∂b = mean(d)   = −300 ÷ 10                                      =  −30
∇J = [−168, −30]        so  −∇J = [168, 30]:  raise w a lot, and raise b a little
```

**The key fact:** the gradient points in the direction where J **rises fastest**. So `−∇J` is where J **falls
fastest**, for a very small step. Test it. 0 degrees means "raise only w". 90 degrees means "raise only b".

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

def cost(w, b):
    return np.mean((w * x + b - y) ** 2) / 2

d = 0 * x + 0 - y
gradient = np.array([np.mean(d * x), np.mean(d)])
print("gradient at (0, 0):", gradient)

angles = np.arange(360)                       # 360 directions, 1 degree apart
costs = [cost(0.001 * np.cos(np.radians(a)), 0.001 * np.sin(np.radians(a))) for a in angles]
print("best direction for a tiny step: ", angles[np.argmin(costs)], "degrees")
print("direction of minus the gradient:", round(np.degrees(np.arctan2(30, 168)), 1), "degrees")
print("direction straight to (3, 15):  ", round(np.degrees(np.arctan2(15, 3)), 1), "degrees")
```
```output
gradient at (0, 0): [-168.  -30.]
best direction for a tiny step:  10 degrees
direction of minus the gradient: 10.1 degrees
direction straight to (3, 15):   78.7 degrees
```

The best tiny step agrees with `−∇J`. But look at the last line: **steepest downhill is not the direction to the
minimum.** This bowl is long and narrow (Day 5). Remember this: it explains the zigzag in section 6.

**Quick check 2:** `∇J = [4, −1]`. To lower J, which way do w and b move?

**Interview answer:**
> "The gradient is the vector of partial derivatives. It points in the direction of steepest increase, so gradient descent moves along the negative gradient. That is not necessarily the direction of the minimum."

---

## 3. New maths 2: the learning rate

**Definition:** The **learning rate** `α` is the number that sets the **size** of each step. It is a
**hyperparameter**: **you** choose it; training does not learn it.

```text
w ← w − α · ∂J/∂w
b ← b − α · ∂J/∂b          calculate BOTH slopes from the OLD w and b, then change both
```

### By hand on the easiest bowl: f(x) = (x − 3)²
The slope is `f′(x) = 2(x − 3)` (chain rule). Start at x = 0, with α = 0.1.

| Step | x before | loss before | slope | x after = x − 0.1 × slope |
|---|---|---|---|---|
| 1 | 0 | 9 | −6 | **0.6** |
| 2 | 0.6 | 5.76 | −4.8 | **1.08** |
| 3 | 1.08 | 3.6864 | −3.84 | **1.464** |
| 4 | 1.464 | 2.3593 | −3.072 | **1.7712** |

Near 3 the slope gets small, so the steps get small **by themselves**.

### Why α decides everything
Subtract 3 from both sides of the update:

```text
new x − 3 = (x − 3) − α · 2(x − 3) = (1 − 2α) · (x − 3)
```

So each step **multiplies the distance to 3** by the same **factor** `1 − 2α`.

| α here | factor | What happens |
|---|---|---|
| between 0 and 0.5 | between 0 and 1 | moves smoothly towards 3 |
| 0.5 | 0 | arrives in **one** step |
| between 0.5 and 1 | between −1 and 0 | jumps **over** 3 each time, but gets closer |
| 1 | −1 | bounces **forever** |
| above 1 | below −1 | each jump is bigger: it **diverges** |

```python
print(" alpha  factor   loss after steps 1, 2, 3   result")
for alpha in [0.001, 0.1, 0.5, 0.9, 1.0, 1.1]:
    x, losses = 0.0, []
    while len(losses) < 100_000:
        x = x - alpha * 2 * (x - 3)
        losses.append((x - 3) ** 2)
        if losses[-1] > 1e12:
            break
    reached = [step for step, loss in enumerate(losses, 1) if loss < 1e-6]
    if losses[-1] > 1e12:
        result = f"diverged (step {len(losses)})"
    elif reached:
        result = f"loss < 1e-6 at step {reached[0]}"
    else:
        result = "never below 1e-6"
    first = ", ".join(f"{loss:.2f}" for loss in losses[:3])
    print(f"{alpha:>6}{1 - 2 * alpha:>8.3f}   {first:<24}   {result}")
```
```output
 alpha  factor   loss after steps 1, 2, 3   result
 0.001   0.998   8.96, 8.93, 8.89           loss < 1e-6 at step 4000
   0.1   0.800   5.76, 3.69, 2.36           loss < 1e-6 at step 36
   0.5   0.000   0.00, 0.00, 0.00           loss < 1e-6 at step 1
   0.9  -0.800   5.76, 3.69, 2.36           loss < 1e-6 at step 36
   1.0  -1.000   9.00, 9.00, 9.00           never below 1e-6
   1.1  -1.200   12.96, 18.66, 26.87        diverged (step 70)
```

![Gradient descent on (x - 3) squared with a tiny, a good and a too-large learning rate](plots/gd_one_variable.png)

α = 0.1 and α = 0.9 need the **same** number of steps, because their factors, 0.8 and −0.8, have the same size.

**The general rule for one weight:** take a bowl made by a **quadratic**, like this one. Its second derivative
`c` (its **curvature**) is the same everywhere, and the factor is `1 − α·c`. So GD converges when
**`0 < α < 2 / c`**. Here c = 2, so α < 1.

**Quick check 3:** For f(x) = 5(x − 1)², what is c? Which values of α converge?

**Interview answer:**
> "If the learning rate is too small, training is very slow. If it is too large, the updates overshoot, and the loss oscillates or diverges. For a quadratic with curvature c, plain gradient descent converges when the rate is below two divided by c."

---

## 4. Gradient descent for the line

```text
w, b ← 0, 0
repeat:
    d ← w·x + b − y                       (prediction error of every row)
    grad_w ← mean(d·x),  grad_b ← mean(d)
    stop if the gradient is almost zero
    w ← w − α·grad_w,    b ← b − α·grad_b
```

### By hand: the 3 tiny rows of Day 5, start w = 1, b = 2, α = 0.1
Rows: (1, 5), (2, 7), (3, 9). The best line is `y = 2x + 3`.

| Step | d = ŷ − y | J before | grad_w | grad_b | new w | new b |
|---|---|---|---|---|---|---|
| 1 | −2, −3, −4 | 4.833 | −6.667 | −3 | 1 + 0.667 = **1.667** | 2 + 0.3 = **2.3** |
| 2 | −1.033, −1.367, −1.7 | 0.971 | −2.956 | −1.367 | **1.962** | **2.437** |

J falls from 4.833 to 0.971 in one step. w comes near 2 quickly, but b moves towards 3 more slowly.

### Your class notes example, and a hidden coincidence
The notes use **one** row, x = 2, y = 10, start m = 3, c = 1, with loss `(y − ŷ)²` and α = 0.1. After **one** step
they get m = 4.2, c = 1.6, a prediction of exactly 10, and loss 0. **That is a special case.** For one row with this
loss, each step multiplies the error `y − ŷ` by `1 − 2α(x² + 1)`:

| x (starting error 3 in each case) | factor with α = 0.1 | the errors |
|---|---|---|
| 2 | 1 − 0.2 × 5 = **0** | 3, 0: done in one step |
| 3 | 1 − 0.2 × 10 = **−1** | 3, −3, 3, −3, ... forever |
| 4 | 1 − 0.2 × 17 = **−2.4** | 3, −7.2, 17.28, ... **diverges** |

The same α = 0.1 is perfect, useless or harmful, **only because x changed**. Dataset practice, lesson 5, runs it.
The notes also separate an **iteration** (one update) from an **epoch** (one pass over all rows). See section 10.

---

## 5. From scratch, then the library

The stop rule here: the **length** of the gradient, `√(grad_w² + grad_b²)`, is below `1e-6`.
(Day 7 teaches the length, or **norm**, of a vector.) The library is `torch.optim.SGD`. Despite its name, it
uses **whatever rows you give it**. Here we give it all rows, so it is plain gradient descent.

```python
import numpy as np
import torch

x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

def gradient_descent(x, y, alpha, tol=1e-6, max_steps=100_000):
    w = b = 0.0
    for step in range(max_steps):
        d = w * x + b - y
        grad_w, grad_b = np.mean(d * x), np.mean(d)
        if np.hypot(grad_w, grad_b) < tol:
            return w, b, step
        w, b = w - alpha * grad_w, b - alpha * grad_b     # both slopes used the OLD w, b
    return w, b, max_steps

w, b, steps = gradient_descent(x, y, alpha=0.05)
w_best, b_best = np.polyfit(x, y, 1)
print(f"our loop:         w = {w:.4f}  b = {b:.4f}  after {steps} steps")
print(f"closed form:      w = {w_best:.4f}  b = {b_best:.4f}")

xt, yt = torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
p = torch.zeros(2, dtype=torch.float64, requires_grad=True)
optimizer = torch.optim.SGD([p], lr=0.05)
for _ in range(steps):
    optimizer.zero_grad()                       # clear the old gradient
    (((p[0] * xt + p[1] - yt) ** 2).mean() / 2).backward()
    optimizer.step()                            # p <- p - lr * gradient
print(f"torch.optim.SGD:  w = {p[0].item():.4f}  b = {p[1].item():.4f}")
print(f"largest gap between torch and our loop: {max(abs(p[0].item() - w), abs(p[1].item() - b)):.1e}")
```
```output
our loop:         w = 3.0000  b = 15.0000  after 1563 steps
closed form:      w = 3.0000  b = 15.0000
torch.optim.SGD:  w = 3.0000  b = 15.0000
largest gap between torch and our loop: 0.0e+00
```

GD, torch and the closed form agree to **4 decimals**.

**Quick check 4:** What happens in PyTorch if you forget `optimizer.zero_grad()`?

---

## 6. Predict divergence before you run

With **two** weights, the bowl bends by different amounts in different directions. The second derivatives
make a small table, called the **Hessian**:

```text
H = [ mean(x²)   mean(x) ]        for J = mean((wx + b − y)²) / 2
    [ mean(x)       1    ]
```

Its two **eigenvalues** are the curvatures in the **steepest** and the **flattest** direction of the bowl.
(Day 7 teaches matrices. Today, use the formula below, or `np.linalg.eigvalsh`.) For a table `[[a, c], [c, e]]`:

```text
λ = (a + e)/2  ±  √( ((a − e)/2)² + c² )
```

**The rule:** full-batch GD on this bowl converges when **`0 < α < 2 / λ_largest`**.

**By hand, the 10 orders:** mean(x²) = 31, mean(x) = 5. So `λ = 16 ± √(15² + 5²) = 16 ± 15.81`, which gives
**31.81** and **0.19**. The limit is 2 ÷ 31.81 = **0.0629**.
A quick **safe** value, with no square root, is any α below `2 / (mean(x²) + 1)` = 2 ÷ 32.

Now **predict first**, then run. We also try a **standardised** feature, `z = (x − μ) / σ` (section 7).

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])
z = (x - x.mean()) / x.std()

def run(x, alpha, max_steps=60_000):
    w = b = 0.0
    w_best, b_best = np.polyfit(x, y, 1)
    lowest = np.mean((w_best * x + b_best - y) ** 2) / 2
    for step in range(1, max_steps + 1):
        d = w * x + b - y
        w, b = w - alpha * np.mean(d * x), b - alpha * np.mean(d)
        gap = np.mean((w * x + b - y) ** 2) / 2 - lowest      # how far above the lowest cost
        if gap < 1e-6:
            return f"converged at step {step}"
        if gap > 1e12:
            return f"diverged (step {step})"
    return f"not converged after {max_steps} steps"

for name, feature, alphas in [("raw x", x, [0.001, 0.05, 0.062, 0.063, 0.1, 1.1]),
                              ("standardised x", z, [0.001, 0.1, 1.0, 1.1, 1.9, 2.0, 2.1])]:
    H = np.array([[np.mean(feature ** 2), np.mean(feature)], [np.mean(feature), 1.0]])
    low, high = np.linalg.eigvalsh(H)
    print(f"{name}: curvatures {low:.4f} and {high:.4f}, limit 2 / {high:.4f} = {2 / high:.4f}")
    for alpha in alphas:
        guess = "converge" if alpha < 2 / high - 1e-9 else "NOT converge"
        print(f"   alpha {alpha:<6} predict: {guess:<13} result: {run(feature, alpha)}")
```
```output
raw x: curvatures 0.1886 and 31.8114, limit 2 / 31.8114 = 0.0629
   alpha 0.001  predict: converge      result: converged at step 44475
   alpha 0.05   predict: converge      result: converged at step 886
   alpha 0.062  predict: converge      result: converged at step 714
   alpha 0.063  predict: NOT converge  result: diverged (step 2617)
   alpha 0.1    predict: NOT converge  result: diverged (step 14)
   alpha 1.1    predict: NOT converge  result: diverged (step 4)
standardised x: curvatures 1.0000 and 1.0000, limit 2 / 1.0000 = 2.0000
   alpha 0.001  predict: converge      result: converged at step 9987
   alpha 0.1    predict: converge      result: converged at step 95
   alpha 1.0    predict: converge      result: converged at step 1
   alpha 1.1    predict: converge      result: converged at step 5
   alpha 1.9    predict: converge      result: converged at step 95
   alpha 2.0    predict: NOT converge  result: not converged after 60000 steps
   alpha 2.1    predict: NOT converge  result: diverged (step 113)
```

![Gradient descent paths on the raw bowl, which is long and narrow, and on the standardised round bowl](plots/gd_paths_bowl.png)

- **Every prediction was right.** Just below the limit (0.062) it converges. Just above (0.063) it diverges.
- The course map asks you to try 0.001, 0.1 and 1.1. Look: **α = 0.1 diverges on raw x, and converges on scaled x.**
  α = 1.1 diverges for f(x) and for raw x, but converges on scaled x. **No learning rate is good by itself.**
  It depends on the shape of the bowl.
- On the raw bowl, the path **zigzags** across the narrow valley, then creeps along it.
  On the round bowl it stays on one straight line. With α = 1.9 it jumps past the minimum from side to side,
  and each jump is smaller than the one before.
- `λ_largest ÷ λ_smallest` is the **condition number**: about **169** for raw x and **1** for scaled x.
  A large value means a stretched bowl and many steps.

**Quick check 5:** For some data, the largest curvature is 40. Will α = 0.04 converge? Will α = 0.06?

**Interview answer:**
> "For linear regression, gradient descent is stable when the learning rate is below two over the largest eigenvalue of the Hessian. A large ratio between the largest and smallest eigenvalues means slow convergence."

---

## 7. Feature scaling

**Definition:** **Standardisation** replaces x by `z = (x − μ) / σ`: subtract the mean, then divide by the standard
deviation (the **z-score** of Day 2). Then z has mean 0 and standard deviation 1.

For z, `H = [[1, 0], [0, 1]]`: the bowl is **round**, so `−∇J` points **straight** at the minimum.
This perfectly round shape is for **one** feature. With many features, scaling often makes the bowl much
rounder, but features that are **correlated** with each other can still leave it stretched.

| Rule | Why |
|---|---|
| calculate μ and σ on **training rows only** | otherwise validation or test rows leak into training |
| use the **same** μ and σ for new rows | the model learned in that scale |
| to get the line back in real units: `w = w_z / σ`, `b = b_z − w_z·μ / σ` | put `z = (x − μ)/σ` into `w_z·z + b_z` |

(Day 11 teaches scaling fully.) Now the real data: the diabetes training rows of Day 1, feature `bmi`.

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]      # test rows are not used
x, y = train["bmi"].to_numpy(), train["target"].to_numpy()
mu, sigma = x.mean(), x.std()                                        # training rows only

def gradient_descent(x, y, alpha, tol=1e-6, max_steps=1_000_000):
    w = b = 0.0
    for step in range(max_steps):
        d = w * x + b - y
        grad_w, grad_b = np.mean(d * x), np.mean(d)
        if np.hypot(grad_w, grad_b) < tol:
            return w, b, step
        w, b = w - alpha * grad_w, b - alpha * grad_b
    return w, b, max_steps

def report(name, w, b, extra):
    rmse = [np.sqrt(np.mean((part["target"] - (w * part["bmi"] + b)) ** 2)) for part in (train, val)]
    print(f"{name:<13} w = {w:.4f}  b = {b:.4f}  train RMSE {rmse[0]:.2f}  val RMSE {rmse[1]:.2f}  {extra}")

for name, feature, alpha in [("GD raw bmi", x, 0.0025), ("GD scaled", (x - mu) / sigma, 0.1)]:
    H = np.array([[np.mean(feature ** 2), np.mean(feature)], [np.mean(feature), 1.0]])
    limit = 2 / np.linalg.eigvalsh(H)[1]
    w, b, steps = gradient_descent(feature, y, alpha)
    if name == "GD scaled":
        w, b = w / sigma, b - w * mu / sigma              # back to real units
    report(name, w, b, f"steps {steps} (alpha {alpha}, limit {limit:.5f})")
report("closed form", *np.polyfit(x, y, 1), "")
```
```output
GD raw bmi    w = 9.8026  b = -106.6682  train RMSE 63.63  val RMSE 59.28  steps 227966 (alpha 0.0025, limit 0.00277)
GD scaled     w = 9.8026  b = -106.6682  train RMSE 63.63  val RMSE 59.28  steps 180 (alpha 0.1, limit 2.00000)
closed form   w = 9.8026  b = -106.6682  train RMSE 63.63  val RMSE 59.28
```

- All three give **w = 9.8026, b = −106.6682**, the Day 4 line, and validation RMSE **59.28**.
- Raw BMI needs about **228,000** steps. Scaled BMI needs **180**. The model and the answer are the same.
  Only the **shape of the bowl** changed.

**Quick check 6:** Why must μ and σ come from the training rows only?

**Interview answer:**
> "Scaling the features makes the cost surface better conditioned, so gradient descent converges much faster and the learning rate is easier to choose. I fit the scaler on the training data only."

---

## 8. Measure, and error analysis: stopping too early

For GD we measure the **cost at each step**, the **number of steps**, and the final **RMSE** against the baseline
(75.30) and against the closed form (59.28). But a run that stops early has a **wrong line**. Which rows does it
get wrong?

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]
x, y = train["bmi"].to_numpy(), train["target"].to_numpy()

w = b = 0.0
saved = {}
for step in range(1, 300_001):                      # raw bmi, alpha = 0.0025
    d = w * x + b - y
    w, b = w - 0.0025 * np.mean(d * x), b - 0.0025 * np.mean(d)
    if step in (10, 100, 1_000, 10_000, 100_000, 300_000):
        saved[step] = (w, b)
        train_rmse = np.sqrt(np.mean((y - (w * x + b)) ** 2))
        val_rmse = np.sqrt(np.mean((val["target"] - (w * val["bmi"] + b)) ** 2))
        print(f"step {step:>7}: w {w:6.3f}  b {b:8.3f}  train RMSE {train_rmse:.2f}  val RMSE {val_rmse:.2f}")

groups = pd.qcut(pd.Series(x), 3, labels=["low bmi", "middle bmi", "high bmi"])
print()
for step in (1_000, 300_000):
    w, b = saved[step]
    residual = pd.Series(y - (w * x + b)).groupby(groups, observed=True).mean()
    print(f"mean residual after {step:>7} steps:", residual.round(2).to_dict())
```
```output
step      10: w  5.205  b    0.122  train RMSE 68.36  val RMSE 63.91
step     100: w  5.900  b   -0.478  train RMSE 65.90  val RMSE 62.15
step    1000: w  6.122  b   -6.520  train RMSE 65.66  val RMSE 61.83
step   10000: w  7.754  b  -50.924  train RMSE 64.27  val RMSE 60.02
step  100000: w  9.797  b -106.509  train RMSE 63.63  val RMSE 59.28
step  300000: w  9.803  b -106.668  train RMSE 63.63  val RMSE 59.28

mean residual after    1000 steps: {'low bmi': -22.25, 'middle bmi': -3.79, 'high bmi': 18.88}
mean residual after  300000 steps: {'low bmi': -3.32, 'middle bmi': 0.57, 'high bmi': 2.81}
```

- **The cost looks almost flat early.** At step 100 the training RMSE is already 65.90, near the final 63.63.
  But the line is still completely wrong: b is about −0.5, and the final b is about −106.7.
- **Which rows are wrong after 1,000 steps?** Low-BMI patients are predicted about 22 points too **high**, and
  high-BMI patients about 19 points too **low**. The slope is still **too small**.
- After 300,000 steps these group means are small. This is what the Day 4 line itself leaves.
- **GD cannot fix errors that come from the model.** It only finds the same line. The `s5` pattern of Day 4 is
  still there. Only a better model removes it.

**Quick check 7:** Why can a nearly flat loss curve still hide a wrong line?

---

## 9. When has it converged?

| Stop rule | Good | Careful |
|---|---|---|
| **maximum number of steps** | always set one | it does not tell you that you arrived |
| **gradient length** below a limit | close to the idea of "slope zero" | the right limit depends on the units |
| **cost improvement** per step below a limit | easy | **a small α also makes small improvements** (see below) |
| **validation score** stops improving (**early stopping**) | protects against overfitting later (Day 13) | needs validation rows and some patience |

The distance to the lowest cost (the **gap**) is only for study: in a real project we do not know the lowest cost.

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

def cost(w, b):
    return np.mean((w * x + b - y) ** 2) / 2

w = b = 0.0
previous = cost(w, b)
for step in range(1, 100_000):
    d = w * x + b - y
    w, b = w - 0.001 * np.mean(d * x), b - 0.001 * np.mean(d)
    if previous - cost(w, b) < 0.001:          # "the cost has almost stopped falling"
        break
    previous = cost(w, b)

d = w * x + b - y
print(f"stopped at step {step}: w = {w:.3f}  b = {b:.3f}  J = {cost(w, b):.3f}")
print("the best line is w = 3, b = 15, with J = 1.9")
print("gradient length there:", round(float(np.hypot(np.mean(d * x), np.mean(d))), 3))
```
```output
stopped at step 5271: w = 3.849  b = 9.768  J = 4.550
the best line is w = 3, b = 15, with J = 1.9
gradient length there: 1.0
```

The rule said "stop", but b is about **9.8** instead of **15**. The cost fell slowly because α was small and
the valley is flat. **Slow progress is not the same as arrival.**

**A good habit:** plot the cost, use two rules together (a small gradient **and** a maximum number of steps),
and check the validation score.

**Interview answer:**
> "I watch the training and validation loss curves. I stop when the gradient is very small, or when the validation loss stops improving for a while, and I always set a maximum number of steps. A small change in the training loss alone can be misleading, because a small learning rate also makes small changes."

---

## 10. Batch, stochastic and mini-batch

| Type | Rows used for **one** update | Updates per epoch on 309 rows |
|---|---|---|
| **batch** (full-batch) GD | all rows | 1 |
| **stochastic** GD (**SGD**) | 1 random row | 309 |
| **mini-batch** GD | a small random group, such as 32 | 10 (the last group has 21) |

An **epoch** is one pass over all training rows. In SGD and mini-batch GD we **shuffle** the rows in every epoch.
(**Stochastic** means "using chance".)
A gradient from few rows is cheap but **noisy**: it only **estimates** the full gradient.
The code also tries a **decaying** learning rate, which shrinks at every update: `α_t = α / (1 + 0.01·t)`,
where `t` counts the updates. All runs use scaled BMI and α = 0.1.

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train = data.iloc[order[:309]]
x, y = train["bmi"].to_numpy(), train["target"].to_numpy()
z = (x - x.mean()) / x.std()
w_best, b_best = np.polyfit(z, y, 1)
lowest = np.mean((w_best * z + b_best - y) ** 2) / 2

def fit(batch, decay=0.0, alpha=0.1, epochs=100, seed=0):
    rng = np.random.default_rng(seed)
    w = b = 0.0
    t, gaps = 0, []
    for epoch in range(epochs):
        shuffled = rng.permutation(len(z))
        for start in range(0, len(z), batch):
            rows = shuffled[start:start + batch]
            d = w * z[rows] + b - y[rows]
            step = alpha / (1 + decay * t)
            w, b = w - step * np.mean(d * z[rows]), b - step * np.mean(d)
            t += 1
        gaps.append(np.mean((w * z + b - y) ** 2) / 2 - lowest)
    return np.array(gaps), t

print("gap = J minus the lowest J. Columns: after 1, 5, 20, 100 epochs; mean of the last 20 epochs")
for name, batch, decay in [("batch", 309, 0), ("mini-batch 32", 32, 0), ("SGD", 1, 0),
                           ("mini-batch 32, decay", 32, 0.01), ("SGD, decay", 1, 0.01)]:
    gaps, updates = fit(batch, decay)
    shown = "".join(f"{gaps[i]:>10.2g}" for i in [0, 4, 19, 99])
    print(f"{name:<21}{updates:>6} updates {shown}   last 20: {gaps[-20:].mean():.2g}")
```
```output
gap = J minus the lowest J. Columns: after 1, 5, 20, 100 epochs; mean of the last 20 epochs
batch                   100 updates      1e+04   4.4e+03   1.9e+02   8.9e-06   last 20: 0.00013
mini-batch 32          1000 updates    1.5e+03       1.1      0.25         3   last 20: 1.1
SGD                   30900 updates         53        59   2.7e+02   2.2e+02   last 20: 1.9e+02
mini-batch 32, decay   1000 updates    1.7e+03       3.8     0.065      0.02   last 20: 0.0091
SGD, decay            30900 updates         16      0.22     0.088   0.00092   last 20: 0.001
```

![Gap to the lowest cost for each epoch: batch, mini-batch and SGD, with a fixed and a decaying rate](plots/batch_sgd.png)

| What you see | Why |
|---|---|
| after **1** epoch, SGD is far ahead and batch is last | SGD made 309 small updates; batch made only 1 |
| with a fixed α, SGD **never settles**: its gap stays large and jumps around | each single row pulls the line in its own direction |
| mini-batch is much calmer than SGD, but it still jumps | the noise is averaged over 32 rows |
| batch falls **smoothly** and keeps improving | its gradient has no sampling noise |
| with **decay**, SGD and mini-batch settle much closer to the bottom | smaller steps late in training damp the noise |

**At the end, full-batch GD has the smallest gap of all runs here.** This data is tiny, so one exact step is
cheap. On millions of rows, one full-batch step is expensive, and small batches make progress much earlier.
These numbers also depend on the seed, α and the batch size.

| Choose | When |
|---|---|
| batch | small data: simple and smooth |
| mini-batch | the usual choice for large data and neural networks: it also uses fast array hardware well |
| SGD (one row) | data that arrives one row at a time |

In deep learning, people often say "SGD" when they mean **mini-batch** GD.

**Quick check 8:** You have 1,000 rows and a batch size of 100. How many updates are there in 5 epochs?

**Interview answer:**
> "Batch gradient descent uses all the data for each update, stochastic uses one example, and mini-batch uses a small group. Smaller batches give cheaper but noisier updates. Mini-batch with a decaying or well-tuned learning rate is the usual choice."

---

## 11. New maths 3: momentum

**A story.** A heavy ball rolls into a long, narrow valley. It does not turn sharply at every bump. It **keeps
some of its speed**.

**Definition:** **Momentum** keeps a running **velocity** `v`, made from old gradients plus the new one, and moves
along `v`.

```text
v ← β·v + g          (g = the gradient now; β is usually between 0 and 1, such as 0.9)
w ← w − α·v
```

This is the form that PyTorch uses. Some books write `(1 − β)·g`. Then the same α means a different step size.

**By hand** on f(x) = (x − 3)², start x = 0, v = 0, α = 0.1, β = 0.9:

| Step | g = 2(x − 3) | v = 0.9·v + g | x ← x − 0.1·v |
|---|---|---|---|
| 1 | −6 | −6 | 0.6 |
| 2 | −4.8 | −10.2 | 1.62 |
| 3 | −2.76 | −11.94 | 2.814 |
| 4 | −0.372 | −11.118 | **3.926** (past 3!) |

The ball speeds up, then **overshoots** and has to come back.

**Why it helps in a narrow valley:** across the valley the gradient **changes sign** again and again, so those
parts partly cancel in v. Along the valley the gradient **keeps the same sign**, so those parts add up. For a
constant gradient, v can grow to `1/(1 − β)` times the gradient (10 times for β = 0.9).

---

## 12. The improve ladder: fixed α → decaying α → momentum

The course map says "count the steps to reach loss < 1e-6". For f(x) that works. For data with noise, the cost
**never** goes below its lowest value (1.9 for the orders). So there we count steps until the **gap**
`J − lowest J` is below 1e-6. Momentum can dip below and come back up, so we also show from which step the
gap **stays** below.

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

def line_gradient(p):
    d = p[0] * x + p[1] - y
    return np.array([np.mean(d * x), np.mean(d)])

def line_gap(p):
    return np.mean((p[0] * x + p[1] - y) ** 2) / 2 - 1.9

def count(gradient, gap, start, alpha, beta=0.0, decay=0.0):
    p = np.array(start, dtype=float)
    v = np.zeros_like(p)
    first, last_above = None, 0
    for step in range(1, 1_000_001):
        v = beta * v + gradient(p)
        p = p - alpha / (1 + decay * (step - 1)) * v
        if gap(p) >= 1e-6:
            last_above = step
        elif first is None:
            first = step
        if first and step >= first + 500:
            break
    return f"first below at step {first:>6}, stays below from step {last_above + 1:>6}"

ladder = [("fixed", 0.0, 0.0), ("decay 0.001", 0.0, 0.001), ("decay 0.01", 0.0, 0.01),
          ("momentum 0.5", 0.5, 0.0), ("momentum 0.8", 0.8, 0.0), ("momentum 0.9", 0.9, 0.0)]
print("10 orders, raw x, alpha = 0.05 (stretched bowl)")
for name, beta, decay in ladder:
    print(f"  {name:<13}", count(line_gradient, line_gap, [0, 0], 0.05, beta, decay))
print("f(x) = (x - 3)^2, alpha = 0.1 (one direction only)")
for name, beta, decay in ladder:
    print(f"  {name:<13}", count(lambda p: 2 * (p - 3), lambda p: float((p[0] - 3) ** 2), [0], 0.1, beta, decay))
```
```output
10 orders, raw x, alpha = 0.05 (stretched bowl)
  fixed         first below at step    886, stays below from step    886
  decay 0.001   first below at step   1427, stays below from step   1427
  decay 0.01    first below at step 722894, stays below from step 722894
  momentum 0.5  first below at step    433, stays below from step    433
  momentum 0.8  first below at step    132, stays below from step    132
  momentum 0.9  first below at step    166, stays below from step    190
f(x) = (x - 3)^2, alpha = 0.1 (one direction only)
  fixed         first below at step     36, stays below from step     36
  decay 0.001   first below at step     37, stays below from step     37
  decay 0.01    first below at step     44, stays below from step     44
  momentum 0.5  first below at step     20, stays below from step     20
  momentum 0.8  first below at step     44, stays below from step     70
  momentum 0.9  first below at step     92, stays below from step    151
```

![Gap per step on the 10 orders for a fixed rate, a decaying rate and momentum](plots/ladder.png)

| Version (steps until it stays below) | Stretched bowl (10 orders) | f(x), one direction |
|---|---|---|
| V1 fixed α | 886 | 36 |
| V2 decaying α (0.001, 0.01) | **worse**: 1,427 and 722,894 | **worse**: 37 and 44 |
| V3 momentum (β = 0.5, 0.8, 0.9) | **much better**: 433, 132, 190 | only β = 0.5 is better (20). 0.8 and 0.9 are **worse**: 70 and 151 |

**Read it honestly**
- **Decay did not help full-batch GD here.** The fixed α was already below the limit, and there was no noise
  to calm down. In these runs, smaller steps only made it slower. Decay helped in section 10, where the
  gradient was **noisy**.
- **Momentum helps a stretched bowl** a lot. It is not free: β is one more hyperparameter, and a large β
  overshoots. With only one direction there is no zigzag to cancel, and β = 0.8 or 0.9 was worse than no momentum.
- **Scaling the feature** (section 7) fixes the shape itself, and often helps more than any trick.

(Momentum also changes the largest α that still converges. The rule of section 6 is for plain GD only.)

**Quick check 9:** When would you add a decaying learning rate?

**Interview answer:**
> "Momentum accumulates past gradients, so it damps oscillations across a narrow valley and speeds up movement along it. Learning-rate decay mainly helps with noisy mini-batch gradients, so that the parameters can settle."

---

## 13. Local minimum and saddle point

At all these points the gradient is **zero**, so plain GD can stop there.

| Point | What the ground looks like |
|---|---|
| **global minimum** | the lowest point of all |
| **local minimum** | lower than every point **near** it, but not the lowest of all |
| **saddle point** | like a horse's saddle: it goes **up** in one direction and **down** in another |

```python
import numpy as np

def f(t):
    return t ** 4 - 3 * t ** 2 + t                      # a curve with two valleys

for start in [-2.0, 0.1, 0.25, 2.0]:
    t = start
    for _ in range(2000):
        t -= 0.01 * (4 * t ** 3 - 6 * t + 1)
    print(f"start {start:>5}: ends at t = {t:7.4f}, f = {f(t):.4f}")

print("saddle f(x, y) = x^2 - y^2, 100 steps with alpha = 0.1")
for y_start in [0.0, 1e-6]:
    p = np.array([1.0, y_start])
    for _ in range(100):
        p -= 0.1 * np.array([2 * p[0], -2 * p[1]])      # gradient is [2x, -2y]
    print(f"   start (1, {y_start:g}) ends at x = {p[0]:.1e}, y = {p[1]:.3g}")
```
```output
start  -2.0: ends at t = -1.3008, f = -3.5139
start   0.1: ends at t = -1.3008, f = -3.5139
start  0.25: ends at t =  1.1309, f = -1.0702
start   2.0: ends at t =  1.1309, f = -1.0702
saddle f(x, y) = x^2 - y^2, 100 steps with alpha = 0.1
   start (1, 0) ends at x = 2.0e-10, y = 0
   start (1, 1e-06) ends at x = 2.0e-10, y = 82.8
```

- **Local minimum:** starts at 0.1 and 0.25 are close together, but they are on different sides of a small hill.
  They end in **different** valleys. Only t ≈ −1.30 is the global minimum.
- **Saddle:** starting exactly on the line y = 0, GD goes to the saddle at (0, 0) and **stays**. With a tiny
  y = 0.000001, it first creeps near the saddle, then **escapes** downhill. (This f has no lowest point.)
- **Linear regression with squared error is convex** (Day 5), so it has **no** bad local minima and no saddle
  points. The costs of neural networks with hidden layers are usually **not** convex. With very many weights,
  saddle points are thought to be common, and the noise of mini-batches and momentum can help to move away
  from them.

**Quick check 10:** The gradient is zero. Can you be sure that you are at the best point?

**Interview answer:**
> "A local minimum is lower than its neighbours but may not be the global one. At a saddle point the gradient is zero, but the surface goes up in some directions and down in others. Linear regression with squared error is convex, so it has no bad local minimum and no saddle point. Deep networks usually have non-convex costs."

---

## 14. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `torch.optim.SGD(params, lr, momentum)` | applies the update rule | PyTorch models | call `zero_grad()` each step; the rows you pass decide batch or mini-batch |
| `torch.optim.lr_scheduler` | changes the rate during training | decay in deep learning | call it in the right order (deep learning days) |
| `SGDRegressor` (scikit-learn) | linear model trained by SGD | very large data, or data in pieces (`partial_fit`) | **scale the features**; its `alpha` is a **penalty** strength, **not** the learning rate (that is `eta0`) |
| `LinearRegression` | a direct least-squares solver, no learning rate | normal-size tables | |
| `np.linalg.eigvalsh` | eigenvalues of a symmetric table | predicting the safe α | for linear regression only |

**A real trap:** `SGDRegressor` on features that are not scaled.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import SGDRegressor

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]
x, x_val = train[["bmi"]].to_numpy(), val[["bmi"]].to_numpy()
mu, sigma = x.mean(), x.std()

for name, a, c in [("scaled bmi", (x - mu) / sigma, (x_val - mu) / sigma), ("raw bmi", x, x_val)]:
    model = SGDRegressor(penalty=None, random_state=0)       # penalty=None: plain linear regression
    model.fit(a, train["target"])
    rmse = np.sqrt(np.mean((val["target"] - model.predict(c)) ** 2))
    print(f"{name:<11} epochs {model.n_iter_:>3}   validation RMSE {rmse:,.2f}")
```
```output
scaled bmi  epochs  50   validation RMSE 59.28
raw bmi     epochs  75   validation RMSE 93,122,363.57
```

With scaled data it comes close to the closed form (59.28). With raw data it fails **completely**, and in this
run it gave **no error and no warning**. Always compare with a baseline (75.30)!

---

## 15. The workflow and the day summary

```text
1. Fit the scaler on training rows. Scale the features.
2. Choose a learning rate. For linear regression you can predict the limit.
3. Plot the cost for each step. Full batch and the cost keeps rising → α is too large.
4. Use two stop rules. Do not trust a flat curve alone.
5. Compare with the closed form (when there is one) and with the baseline.
6. Change one thing at a time: scaling, batch size, momentum, decay.
```

| Idea | One line |
|---|---|
| Update | `w ← w − α·∂J/∂w`, all parameters at once |
| Gradient | vector of partials; points to the fastest rise |
| Quadratic rule | converge when `0 < α < 2 / largest curvature` |
| Scaling | makes the bowl rounder (fully round for one feature): fewer steps, easier α |
| Convergence | small gradient, validation check, step limit |
| Batch / SGD / mini-batch | all rows / one row / a small group |
| Decay | calms noisy updates; it slowed full-batch GD here |
| Momentum | `v ← βv + g`; helps narrow valleys, can overshoot |
| Local minimum, saddle | zero gradient is not always the best point |

**Done when:** your GD line equals the closed-form line to **4 decimals**, and you can say **before** you run it
whether a given α will diverge.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
Day 7 puts many features into one **matrix** and compares GD with the normal equation.
