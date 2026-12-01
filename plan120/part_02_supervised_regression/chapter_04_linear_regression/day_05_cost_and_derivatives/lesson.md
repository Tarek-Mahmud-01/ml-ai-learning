# Day 5 — Cost function and derivatives

[← Chapter page](../README.md)

On Day 4 a formula gave you the best line. Today you learn **how to score any line** with one number, and
**which way to change a line** to make the score better. This is the base of how neural networks learn.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

| Symbol | Say it | Meaning |
|---|---|---|
| `J(w, b)` | "J of w and b" | the **cost** of the line `ŷ = wx + b` |
| `d` | "d" | the prediction error `ŷ − y` (the **minus** of the residual of Day 4) |
| `h` | "h" | a very small step |
| `f′(x)` or `df/dx` | "f prime", "d f d x" | the **derivative**: the slope of f at x |
| `lim` | "limit" | the value that we get closer and closer to |
| `∂J/∂w` | "partial J, partial w" | the slope of J when **only** w moves |

---

## 1. The idea: a score for every line

**A story.** On Day 4, 10 pizza orders had distances (x) and times (y). Many lines are possible.
You want a machine to know which line is better. So every line gets **one number**: small is good.

**Definitions**
- A **loss** is the mistake of **one** row.
- A **cost** is one number for **all** rows, usually the average loss.
- Many people use both words in the same way. In this book, the cost is called `J`.

```text
            1
J(w, b) = ───── Σ (ŷᵢ − yᵢ)²        where ŷᵢ = w·xᵢ + b
           2n
```

| Part | Why it is there |
|---|---|
| `(ŷ − y)²` | the squared error of one row (Day 4 explains why we square) |
| `Σ` and `÷ n` | the **average**, so the score does not grow only because you have more rows |
| `÷ 2` | only for tidy maths: it **cancels** the 2 that appears in the derivative (section 6) |

So `J = SSE ÷ (2n) = MSE ÷ 2`. Dividing by 2 or by n does **not** move the best line.
It only changes the size of the numbers.

### By hand: three lines on the 10 orders (SSE values from Day 4)

| Line | SSE | J = SSE ÷ 20 |
|---|---|---|
| `0x + 30` (the **mean baseline**) | 578 | **28.9** |
| `4x + 10` (the friend) | 98 | **4.9** |
| `3x + 15` (Day 4) | 38 | **1.9** |

| Step | When | Who | How |
|---|---|---|---|
| choose the cost | before training | you | pick the formula that matches how bad each mistake is |
| calculate J | during training | the computer | for the current w and b |
| change w and b to lower J | during training | the computer | Day 6 |
| judge the model | after training | you | a metric on **validation** rows, such as RMSE (Day 12) |

**When is this squared cost a good choice?** For regression when big misses should count more. It is smooth
and easy to work with. **A bad choice** when a few extreme values or typing mistakes would control it (section 10).

**Quick check 1:** A line has SSE = 200 on 20 rows. What is J?

**Interview answer:**
> "A cost function turns all the model's mistakes into one number. For linear regression we usually take half the mean squared error. Training means finding the parameters with the lowest cost."

---

## 2. The cost bowl

### Move one weight
Keep `b = 15` and change only `w`. (Each number comes from the formula; the code below checks them.)

| w | 0 | 1 | 2 | **3** | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| J(w, 15) | 141.4 | 63.9 | 17.4 | **1.9** | 17.4 | 63.9 | 141.4 |

The cost falls, reaches a lowest point at `w = 3`, then rises again. The shape is a **U** (a parabola).

### Move both weights
With two weights, every pair `(w, b)` has a cost. If you draw the cost as a **height**, you get a **bowl**.
A **contour plot** is a map of that bowl: each line joins points with the **same height**, like a hill map.

```python
import numpy as np
import matplotlib.pyplot as plt

x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

def cost(w, b):
    return np.sum((w * x + b - y) ** 2) / (2 * len(x))

print("J(w, 15):", [round(float(cost(w, 15)), 1) for w in range(7)])

w_values = np.linspace(0, 6, 121)        # 121 values of w
b_values = np.linspace(0, 30, 121)       # 121 values of b
grid = np.array([[cost(w, b) for w in w_values] for b in b_values])
i, j = np.unravel_index(np.argmin(grid), grid.shape)
print("points tried:", grid.size)
print("lowest: w =", round(w_values[j], 2), " b =", round(b_values[i], 2), " J =", round(grid[i, j], 2))

# the contour map, with the minimum marked by a red cross
lines = plt.contour(w_values, b_values, grid, levels=[2.5, 4, 7, 12, 20, 35, 60, 100])
plt.clabel(lines, levels=[7, 20, 60])              # write the height J on some lines
plt.plot(w_values[j], b_values[i], "rx", markersize=12)
plt.xlabel("w (slope)")
plt.ylabel("b (intercept)")
plt.show()
```
```output
J(w, 15): [141.4, 63.9, 17.4, 1.9, 17.4, 63.9, 141.4]
points tried: 14641
lowest: w = 3.0  b = 15.0  J = 1.9
```

The last lines of the code draw the contour map. The picture below is a nicer version of it, with a 3D bowl.

![The cost bowl of the 10 orders: a contour map and a 3D surface, with the minimum marked](plots/cost_bowl.png)

**The lowest point of the bowl is the best line,** `w = 3`, `b = 15`, the same as Day 4.

**Why is it a bowl?** J adds up squares of `wx + b − y`. This makes the surface **convex**: a straight line
between two points on the surface never goes below the surface. So there are no false low places.
If the x values are not all the same, there is **only one** lowest point. The cost of a neural network with
hidden layers is usually **not** convex.

**Why not always search on a grid?** Our grid tried 121 values for each of 2 weights: 121² = 14,641 points.
For 10 weights it is 121¹⁰ points, which is far too many. Also, the grid only finds a point **close** to the
minimum. We need something smarter: a way to know **which direction is downhill**. That is the derivative.

**Quick check 2:** On a contour plot, what do all points on one line have in common?

**Interview answer:**
> "For linear regression with squared error, the cost as a function of the weights is a convex bowl, so any local minimum is the global minimum. Searching a grid grows exponentially with the number of weights, so we use derivatives."

---

## 3. New maths 1: the derivative is a slope

**A story.** A car's speedometer shows how fast the distance is changing **right now**. It is not the average
speed of the whole trip. The derivative is the "speedometer" of a function.

**Definition:** The **derivative** `f′(x)` is the **slope of f at the point x**: how fast f changes when x
changes by a very small amount.

```text
              f(x + h) − f(x)
f′(x) = lim  ─────────────────
        h→0          h
```

Read it as: "Take a small step h. Measure the rise, divide by the step. Make h smaller and smaller, and see
which number you get close to." (`h` is never exactly 0, because we cannot divide by 0.)

### By hand: f(x) = x² at x = 3

| h | f(3 + h) | (f(3 + h) − f(3)) ÷ h |
|---|---|---|
| 1 | 16 | (16 − 9) ÷ 1 = **7** |
| 0.1 | 9.61 | 0.61 ÷ 0.1 = **6.1** |
| 0.01 | 9.0601 | 0.0601 ÷ 0.01 = **6.01** |
| 0.001 | 9.006001 | 0.006001 ÷ 0.001 = **6.001** |

The numbers get close to **6**. With algebra you can prove it for every x:

```text
((x + h)² − x²) ÷ h = (2xh + h²) ÷ h = 2x + h   →   2x   as h → 0
```

So `f′(x) = 2x`, and `f′(3) = 6`.

![Lines through two points of y = x squared get closer to the tangent line](plots/derivative_slope.png)

A line through two points of a curve is a **secant**. As h gets smaller, the secant turns into the
**tangent**: the line that just touches the curve at one point. Its slope is the derivative.

### What the sign tells you

| Derivative | f when x grows a little | To make f **smaller** |
|---|---|---|
| positive | goes **up** | move x **down** |
| negative | goes **down** | move x **up** |
| zero | flat | you may be at a bottom, a top, or a flat place |

### A few rules (use them, and test them with code)

| f(x) | f′(x) |
|---|---|
| a constant, such as 5 | 0 |
| x | 1 |
| x² | 2x |
| xⁿ | n·xⁿ⁻¹ |
| c·g(x), where c is a constant | c·g′(x) |
| g(x) + k(x) | g′(x) + k′(x) |
| sin x (x in radians) | cos x |

**Quick check 3:** f′(2) = −4. If x grows a little from 2, does f go up or down? Which way should x move to lower f?

**Interview answer:**
> "A derivative is the instantaneous rate of change, the slope of the tangent line. Its sign says which way the function goes up, so we move the opposite way to make it smaller."

---

## 4. New maths 2: the chain rule

**A story.** Two gears. When the first turns 1 step, the second turns 3 steps. When the second turns 1 step, the
third turns 14 steps. So 1 step of the first turns the third by 3 × 14 = 42 steps. **Rates multiply.**

**Definition:** When one function is **inside** another, its derivative is the derivative of the **outside**,
times the derivative of the **inside**.

```text
d/dx  f(g(x))  =  f′(g(x)) · g′(x)
```

### By hand: (3x + 1)² at x = 2

| Step | Calculation |
|---|---|
| inside: `u = 3x + 1` | u = 7, and du/dx = 3 |
| outside: `u²` | its derivative is 2u = 14 |
| chain rule | 14 × 3 = **42** |

Check without the chain rule: (3x + 1)² = 9x² + 6x + 1, so the derivative is 18x + 6 = **42** at x = 2. ✓

The chain rule is the heart of **backpropagation**: the method that calculates the gradients while a neural
network trains (later in this book).

**Quick check 4:** What is the derivative of (5x − 2)² at x = 1?

**Interview answer:**
> "The chain rule says the derivative of a composed function is the outer derivative, taken at the inner value, times the inner derivative. Backpropagation applies it again and again through the layers."

---

## 5. New maths 3: the partial derivative

**A story.** You stand on a hill. The ground has one slope if you walk **east**, and another if you walk
**north**. Each slope answers: "What happens if I move **only** this way?"

**Definition:** A **partial derivative** is the derivative with respect to **one** input, while all the other
inputs **stand still** (we treat them as constants). We write `∂` instead of `d`.

### By hand: f(w, b) = w² + 3wb + b² at (w, b) = (1, 2)

| Partial | Treat as a constant | Result | At (1, 2) |
|---|---|---|---|
| `∂f/∂w` | b | `2w + 3b` | 2 + 6 = **8** |
| `∂f/∂b` | w | `3w + 2b` | 3 + 4 = **7** |

(In `3wb`, when only w moves, `3b` is just a number, so the slope is `3b`. The term `b²` does not move: 0.)

Day 6 puts all partial derivatives in one list, called the **gradient**.

**Quick check 5:** For f(w, b) = 4w + b², find ∂f/∂w and ∂f/∂b at w = 1, b = 3.

**Interview answer:**
> "A partial derivative measures how a function changes when one variable changes and all the others stay fixed. For a model, it tells how the cost reacts to one weight."

---

## 6. The two derivatives of the cost

One row adds `d²` to the sum, where `d = w·x + b − y`. Use the chain rule:

| Step | For w | For b |
|---|---|---|
| outside: derivative of `d²` | `2d` | `2d` |
| inside: how `d` changes | `∂d/∂w = x` | `∂d/∂b = 1` |
| multiply | `2d·x` | `2d` |

Add all rows and multiply by `1/(2n)`. The **2 cancels with the ½**:

```text
∂J/∂w = (1/n) Σ (ŷ − y) · x             ∂J/∂b = (1/n) Σ (ŷ − y)
```

Mind the sign: here we use `d = ŷ − y`. The Day 4 residual is `e = y − ŷ = −d`.

### By hand: 3 tiny rows (made for practice), starting at w = 1, b = 2

| x | y | ŷ = x + 2 | d = ŷ − y | d² | d·x |
|---|---|---|---|---|---|
| 1 | 5 | 3 | −2 | 4 | −2 |
| 2 | 7 | 4 | −3 | 9 | −6 |
| 3 | 9 | 5 | −4 | 16 | −12 |
| **sum** | | | **−9** | **29** | **−20** |

```text
J      = 29 ÷ (2 × 3) = 4.8333
∂J/∂w  = −20 ÷ 3      = −6.6667
∂J/∂b  = −9 ÷ 3       = −3
```

Both are **negative**, so **raising** w or b makes the cost smaller.

**Check one by hand:** raise w by 0.001. The errors become −1.999, −2.998, −3.997, and J becomes 4.826669.
The change is (4.826669 − 4.833333) ÷ 0.001 = **−6.664**, close to −6.667. ✓

### Set both to zero, and Day 4 appears
At the bottom of the bowl both slopes are **0**.

| Condition | What it says |
|---|---|
| `∂J/∂b = 0` | `Σ(ŷ − y) = 0`: the residuals add to zero (Day 4). It gives `b = ȳ − w·x̄` |
| `∂J/∂w = 0` | `Σ(ŷ − y)·x = 0`: residuals have no straight-line link with x (Day 4) |

Put `b = ȳ − w·x̄` into the second condition and solve for w:

```text
Σ [ w(x − x̄) − (y − ȳ) ] · x = 0
w · Σ(x − x̄)·x = Σ(y − ȳ)·x
w = Sxy ÷ Sxx
```

(Because `Σ(x − x̄) = 0`, we get `Σ(x − x̄)·x = Sxx` and `Σ(y − ȳ)·x = Sxy`.) The Day 4 formula! ✓

**Is it a bottom, not a top?** The **second derivative** is the slope of the slope. Positive means the curve
bends **up**. Here `∂²J/∂w² = mean of x²` (it is positive if some x is not 0) and `∂²J/∂b² = 1`.
With two weights that alone is not enough, because the two weights also work **together**. The **mixed** second
derivative tells how the slope for w changes when b moves. Here it is `x̄`. The extra test is that
`(mean of x²) × 1 − x̄ × x̄` is positive. This number is the variance of x (dividing by n), so it is positive
when the x values differ. So the surface bends up in **every** direction.

### Your class notes use another version
Your notes use the loss of **one** row, `L = (y − ŷ)²`, with no ½, and write `ŷ = mx + c`.
For their example x = 2, y = 10, m = 3, c = 1 (so ŷ = 7):

| | slope for the weight | slope for the bias |
|---|---|---|
| notes: `L = (y − ŷ)²`, so `2(ŷ − y)x` and `2(ŷ − y)` | **−12** | **−6** |
| this book: `J = ½(ŷ − y)²`, so `(ŷ − y)x` and `(ŷ − y)` | **−6** | **−3** |

Same direction, and the notes' numbers are 2 times bigger. Both costs have their minimum in the **same** place.
In an interview, say which cost you use before you give a formula.

**Quick check 6:** At some point ∂J/∂w = 5 and ∂J/∂b = −2. Which way should w and b move to lower J?

**Interview answer:**
> "For half mean squared error, the partial derivative for the weight is the mean of the prediction error times the feature, and for the bias it is the mean prediction error. At the minimum both are zero."

---

## 7. The numeric derivative: check a formula without calculus

**Definition:** A **numeric derivative** estimates the slope with a small step h, using only the function's values.

```text
forward difference:   (f(x + h) − f(x)) ÷ h               looks to one side
central difference:   (f(x + h) − f(x − h)) ÷ (2h)        looks to both sides
```

By hand, x² at 3 with h = 0.1: forward = **6.1**, central = (9.61 − 8.41) ÷ 0.2 = **6.0**. The true value is 6.
The central one is better because the errors on the two sides **cancel**.

```python
import numpy as np

def forward(f, x, h=1e-6):
    return (f(x + h) - f(x)) / h

def central(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

x_data = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y_data = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

def cost_w(w):                                   # one-weight cost: b stays at 15
    return np.sum((w * x_data + 15 - y_data) ** 2) / (2 * len(x_data))

def slope_w(w):                                  # our formula
    return np.mean((w * x_data + 15 - y_data) * x_data)

cases = [("x squared at 3", lambda v: v ** 2, 3.0, 6.0),
         ("sin x at 1", np.sin, 1.0, np.cos(1.0)),
         ("cost J(w, 15) at 4", cost_w, 4.0, slope_w(4.0))]
print(f"{'function':<20}{'true':>10}{'forward err':>13}{'central err':>13}")
for name, f, at, true in cases:
    print(f"{name:<20}{true:>10.4f}{abs(forward(f, at) - true):>13.1e}{abs(central(f, at) - true):>13.1e}")
```
```output
function                  true  forward err  central err
x squared at 3          6.0000      1.0e-06      3.9e-11
sin x at 1              0.5403      4.2e-07      1.1e-11
cost J(w, 15) at 4     31.0000      1.5e-05      2.9e-10
```

Both methods come close. The central difference is closer in all three cases.
(`1.0e-05` means 1.0 × 10⁻⁵, which is 0.00001.)

**When to use a numeric derivative:** to **check** a formula or code that you wrote (a **gradient check**).
**When not:** to train a model. For p weights, the central difference needs `2p` cost calculations for one
gradient. With a million weights, that is two million passes over the data for **one** step.

**Quick check 7:** Calculate the central difference of x² at x = 2 with h = 0.5.

**Interview answer:**
> "A numeric derivative uses function values at nearby points. The central difference is usually much more accurate than the forward difference. I use it to test my gradient code, not to train, because it needs two cost evaluations per parameter."

---

## 8. From scratch, then PyTorch autograd

**Definition:** **Autograd** is the tool in PyTorch that **records** every operation on your numbers, and then
applies the **chain rule backwards** to get exact derivatives (up to rounding). Working backwards like this is
called **reverse mode**. A **tensor** is PyTorch's kind of array. It can hold one number or many.

| Line of code | What it does |
|---|---|
| `torch.tensor(..., requires_grad=True)` | "please record what happens to this number" |
| `J.backward()` | apply the chain rule backwards from J |
| `w.grad` | now holds `∂J/∂w` |

We compare three gradients on **real data**: the diabetes training rows of Day 1, with feature `bmi`, at the
point `w = 5`, `b = 10`. (Test rows are not used.)

```python
import numpy as np
import torch
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train = data.iloc[order[:309]]
x, y = train["bmi"].to_numpy(), train["target"].to_numpy()

def cost(w, b):
    return np.sum((w * x + b - y) ** 2) / (2 * len(x))

def gradients(w, b):                                   # 1) our formulas
    d = w * x + b - y
    return np.array([np.mean(d * x), np.mean(d)])

def numeric(w, b, h=1e-5):                             # 2) central differences
    return np.array([(cost(w + h, b) - cost(w - h, b)) / (2 * h),
                     (cost(w, b + h) - cost(w, b - h)) / (2 * h)])

def autograd(w, b, dtype=torch.float64):               # 3) PyTorch
    xt, yt = torch.tensor(x, dtype=dtype), torch.tensor(y, dtype=dtype)
    wt = torch.tensor(w, dtype=dtype, requires_grad=True)
    bt = torch.tensor(b, dtype=dtype, requires_grad=True)
    J = ((wt * xt + bt - yt) ** 2).sum() / (2 * len(xt))
    J.backward()
    return np.array([wt.grad.item(), bt.grad.item()])

exact = gradients(5.0, 10.0)
print("formula  [dJ/dw, dJ/db]:", exact.round(6))
print("numeric                :", numeric(5.0, 10.0).round(6))
print("autograd               :", autograd(5.0, 10.0).round(6))
print(f"largest |numeric - formula|:          {np.abs(numeric(5.0, 10.0) - exact).max():.1e}")
print(f"largest |autograd - formula|:         {np.abs(autograd(5.0, 10.0) - exact).max():.1e}")
print(f"largest |float32 autograd - formula|: {np.abs(autograd(5.0, 10.0, torch.float32) - exact).max():.1e}")
print("numeric agrees to 1e-6:", bool(np.abs(numeric(5.0, 10.0) - exact).max() < 1e-6))
for h in [1e-6, 1e-8]:
    fwd = np.array([(cost(5 + h, 10) - cost(5, 10)) / h, (cost(5, 10 + h) - cost(5, 10)) / h])
    print(f"largest |forward - formula|, h = {h:.0e}:  {np.abs(fwd - exact).max():.1e}")
print("mean of bmi squared:", round(np.mean(x ** 2), 1))

w_best, b_best = np.polyfit(x, y, 1)                    # the Day 4 line
a, n = gradients(w_best, b_best), numeric(w_best, b_best)
print()
print("at the best line, |formula|:", [f"{v:.1e}" for v in np.abs(a)])
print("at the best line, |numeric|:", [f"{v:.1e}" for v in np.abs(n)])
relative = np.abs(a - n) / (np.abs(a) + np.abs(n))
print("relative error there:", relative.round(2))
```
```output
formula  [dJ/dw, dJ/db]: [-371.196278  -10.600324]
numeric                : [-371.196278  -10.600324]
autograd               : [-371.196278  -10.600324]
largest |numeric - formula|:          2.0e-08
largest |autograd - formula|:         1.8e-15
largest |float32 autograd - formula|: 1.1e-05
numeric agrees to 1e-6: True
largest |forward - formula|, h = 1e-06:  3.6e-04
largest |forward - formula|, h = 1e-08:  2.2e-05
mean of bmi squared: 721.0

at the best line, |formula|: ['2.4e-12', '9.1e-14']
at the best line, |numeric|: ['2.3e-08', '2.3e-08']
relative error there: [1. 1.]
```

### Read the results
- All three agree. The numeric check passes the **1e-6** test.
- **`float32`** is PyTorch's default type. It keeps only about 7 digits, so it **fails** a 1e-6 test here.
  For a gradient check, use **`float64`**.
- At the best line both true slopes are **0**. Formula and numeric give only tiny rounding noise.
  The **relative error** `|a − n| ÷ (|a| + |n|)` then divides noise by noise and prints about **1**,
  which looks like "completely wrong". Near zero, check the **absolute** difference instead.
- One more trap: PyTorch **adds** new gradients to the old ones. If you call `backward()` twice, clear
  `.grad` first (Day 6 and the deep learning days).

`torch.autograd.gradcheck(function, inputs)` does a numeric check for you. It needs `float64`.

**Quick check 8:** Your gradient check fails, and all your tensors are `float32`. What do you try first?

**Interview answer:**
> "I check a hand-written gradient against a central difference in double precision, and against autograd. Near the minimum I compare absolute differences, because a relative error between two near-zero numbers means nothing."

---

## 9. Measure: how small should h be?

A smaller h should give a better answer. **Test it.** We use `sin x` at x = 1, where the true slope is cos 1.

```python
import numpy as np

true = np.cos(1.0)
print(f"{'h':>6}{'forward error':>16}{'central error':>16}")
for k in range(1, 14):
    h = 10.0 ** -k
    fwd = (np.sin(1 + h) - np.sin(1)) / h
    cen = (np.sin(1 + h) - np.sin(1 - h)) / (2 * h)
    print(f"{h:>6.0e}{abs(fwd - true):>16.1e}{abs(cen - true):>16.1e}")

one = np.float32(1.0)
for h in [1e-2, 1e-5, 1e-8]:
    step = np.float32(h)
    cen = (np.sin(one + step) - np.sin(one - step)) / (2 * step)
    print(f"float32, h = {h:.0e}: central error {abs(float(cen) - true):.1e}")
```
```output
     h   forward error   central error
 1e-01         4.3e-02         9.0e-04
 1e-02         4.2e-03         9.0e-06
 1e-03         4.2e-04         9.0e-08
 1e-04         4.2e-05         9.0e-10
 1e-05         4.2e-06         1.1e-11
 1e-06         4.2e-07         2.8e-11
 1e-07         4.2e-08         1.9e-10
 1e-08         3.0e-09         2.6e-09
 1e-09         5.3e-08         3.0e-09
 1e-10         5.8e-08         5.8e-08
 1e-11         1.2e-06         1.2e-06
 1e-12         4.3e-05         1.2e-05
 1e-13         7.3e-04         1.8e-04
float32, h = 1e-02: central error 1.0e-05
float32, h = 1e-05: central error 8.8e-04
float32, h = 1e-08: central error 5.4e-01
```

![Error of the forward and central differences against the step size h, on log scales](plots/error_vs_h.png)

**The error goes down, then up again.** Two different errors fight:

| Error | Cause | When h gets smaller |
|---|---|---|
| **formula error** (also called truncation) | we use a secant, not the tangent | it **shrinks**: forward about like h, central about like h² |
| **round-off error** | the computer keeps about 16 digits in `float64`. `f(x+h)` and `f(x)` are almost equal, so their difference loses digits. Dividing by a tiny h makes that noise big | it **grows** |

- In this run, forward is best near **h = 1e-8**, and central near **h = 1e-5**. At its best, central is far more
  exact than forward.
- At h = 1e-13 both are much worse than at their best.
- In **`float32`** the noise starts much earlier. At h = 1e-8, `1 + h` is stored as exactly `1`, so the answer is 0
  and the error is the whole slope.
- These "best" values depend on the function and on the size of the numbers. They are not fixed rules.

**One surprise about our cost.** J is a **quadratic** (only powers up to 2). For a quadratic, the central
difference has **no formula error at all**. So for J, a **larger** h, such as 0.1, is not a problem for the
central difference. Only round-off remains. The "down and up" curve appears for functions like `sin x`, and
for the forward difference. Dataset practice, lesson 6, shows it on RMSE.

**Quick check 9:** Why is h = 1e-15 a bad choice, although it is "closer to the limit"?

**Interview answer:**
> "A numeric derivative has two errors: truncation error, which falls as h shrinks, and floating-point round-off, which grows as h shrinks. So there is a best middle value."

---

## 10. Why the squared error, and not the absolute error?

Compare two costs on the 10 orders, with `b = 15`:

| Cost | One row | Slope for one row |
|---|---|---|
| squared (our J) | `½ d²` | `d`: **gets smaller** as the error gets smaller |
| absolute | `\|d\|` | `+1` if d > 0, `−1` if d < 0. At d = 0 it has **no** derivative: the graph has a **corner** |

(For the weight w, multiply each row's slope by x.)

```python
import numpy as np
import torch

x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

print(f"{'w':>6}{'squared J':>11}{'slope':>9}{'absolute J':>12}{'slope':>8}")
for w in [1.0, 2.5, 2.85, 2.9, 2.999, 3.001, 3.1, 4.0, 5.5]:
    d = w * x + 15 - y
    print(f"{w:>6}{np.mean(d ** 2) / 2:>11.3f}{np.mean(d * x):>9.3f}"
          f"{np.mean(np.abs(d)):>12.3f}{np.mean(np.sign(d) * x):>8.1f}")

zero = torch.tensor(0.0, requires_grad=True)
torch.abs(zero).backward()
print("PyTorch's slope of |d| at the corner d = 0:", zero.grad.item())
```
```output
     w  squared J    slope  absolute J   slope
   1.0     63.900  -62.000      10.000    -5.0
   2.5      5.775  -15.500       2.800    -3.6
  2.85      2.249   -4.650       1.810    -1.4
   2.9      2.055   -3.100       1.800     0.0
 2.999      1.900   -0.031       1.800     0.0
 3.001      1.900    0.031       1.800     0.0
   3.1      2.055    3.100       1.800     0.0
   4.0     17.400   31.000       5.200     4.8
   5.5     98.775   77.500      12.500     5.0
PyTorch's slope of |d| at the corner d = 0: 0.0
```

![Squared and absolute cost against w, and their slopes](plots/mse_vs_mae.png)

| What you see | Why it matters for training |
|---|---|
| the squared slope falls **smoothly** to 0: −62 at w = 1, then −3.1 at 2.9, then −0.031 | the slope itself says "you are close, take a smaller step" |
| the absolute slope moves in **jumps**: −5.0, −3.6, then −1.4 at w = 2.85, then suddenly 0 | it does not shrink smoothly near the bottom, so it is a poor guide for the size of a step (Day 6) |
| the absolute cost has a **flat bottom** (it stays 1.8 around w = 3) | many equally good lines (Day 4) |

At a corner, libraries pick a value, called a **subgradient**. PyTorch picks 0.

**So the main reason:** the squared error has a **smooth derivative everywhere**.

**But absolute error is not "wrong".** It reacts much less to extreme values, and people do train with it.
**Huber loss** (shelf, Day 135) is squared near zero and absolute far away. Your class notes also show losses for
**classification** (cross-entropy, hinge, softmax). You study those in Part 3.

**Quick check 10:** Where does the absolute cost of one row have no derivative?

**Interview answer:**
> "Squared error has a smooth derivative everywhere, and its slope shrinks near the minimum, which helps gradient-based optimisation. Absolute error has a corner at zero and a constant-size slope, but it is more robust to outliers, so the choice depends on the problem."

---

## 11. The improve ladder: four ways to get a gradient

The numbers come from the run in section 8 (real `bmi` data, at w = 5, b = 10). "Worst error" means the larger
of the two differences from our formula.

| Version | Worst error | Passes 1e-6? | Cost calculations for p weights | Use it for |
|---|---|---|---|---|
| V1 forward | 3.6e-04 (h = 1e-6), 2.2e-05 (h = 1e-8) | **no** | p + 1 | quick, rough checks |
| V2 central | 2.0e-08 | **yes** | 2p | gradient checks |
| V3 formula | it is our reference | | one pass over the data | simple models; learning |
| V4 autograd | 1.8e-15 | yes | one forward and one backward pass: **not** one extra pass for each weight | real projects and neural networks |

- **Why does forward fail here**, when it looked good in section 7? On raw `bmi`, the cost bends very sharply
  in w (the mean of bmi² is 721). The formula error of the forward difference is about `h × bend ÷ 2`.
  With a smaller h, round-off takes over.
- A formula is only right if you derived it correctly. That is why you check V3 with V2 or V4.

**Quick check 11:** Your model has 1,000,000 weights. How many cost calculations does a central-difference gradient need?

**Interview answer:**
> "For checking, I use the central difference. For training I use an analytic gradient or automatic differentiation, because reverse-mode autograd gets all the partial derivatives for roughly the price of a few forward passes."

---

## 12. Measure on real data, and find the rows that matter

The **metric** today is J. The **baseline** is the flat line at the training mean (`w = 0`).
Error analysis asks: **which rows push the slope the most?** Each row adds `d·x ÷ n` to `∂J/∂w`.
We call this the row's **pull**.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]
x, y = train["bmi"], train["target"]
w_best, b_best = np.polyfit(x, y, 1)

def cost(part, w, b):
    return np.mean((w * part["bmi"] + b - part["target"]) ** 2) / 2

for name, w, b in [("mean baseline", 0.0, y.mean()), ("Day 4 line", w_best, b_best)]:
    print(f"{name:<14} train J {cost(train, w, b):8.2f}   val J {cost(val, w, b):8.2f}")

d = y.mean() - y                                  # prediction error of the baseline
pull = d * x / len(x)
print()
print("dJ/dw at the baseline:", round(pull.sum(), 2), "  dJ/db there:", round(abs(d.mean()), 6))
table = pd.DataFrame({"bmi": x, "target": y, "pull": pull})
print(table.sort_values("pull", key=abs, ascending=False).head(5).round(2).to_string())
top10 = pull.abs().sort_values(ascending=False).head(10).sum() / pull.abs().sum()
print("share of the total pull size in the top 10 rows:", round(top10, 3))
```
```output
mean baseline  train J  2927.81   val J  2834.95
Day 4 line     train J  2024.57   val J  1757.29

dJ/dw at the baseline: -184.29   dJ/db there: 0.0
      bmi  target   pull
256  41.3   346.0 -25.78
32   38.0   341.0 -23.11
138  36.7   336.0 -21.72
362  36.1   321.0 -19.62
262  38.2   308.0 -19.15
share of the total pull size in the top 10 rows: 0.104
```

- J of the line is much lower than J of the baseline, on train and on validation. Since `J = MSE ÷ 2`, this is
  the same story as the RMSE of Day 4: validation √(2 × J) gives 75.30 and 59.28.
- At the baseline, `∂J/∂b` is 0 (the mean is the best flat line), but `∂J/∂w` is **negative**: raising w lowers J.
- The strongest pulls come from patients with a **high BMI and a high score**. The flat line predicts far too low
  for them, and their x is large.
- 10 rows are about 3% of the 309 rows, and they give about **10%** of the total pull size. A row with an
  extreme x and a big error has a big voice. That is why Day 9 studies outliers.
- Here every x is positive, so the sign of a pull is the sign of d. Dataset practice, lesson 7, shows what
  changes when you subtract the mean from x.

**Quick check 12:** A row has prediction error d = 0. How big is its pull?

---

## 13. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `np.linspace`, `np.meshgrid` | grids of values | drawing the cost bowl | a grid grows very fast with more weights |
| `plt.contour`, `plt.contourf` | contour maps | two weights | rows of the grid are b (y-axis), columns are w (x-axis) |
| `ax.plot_surface` | a 3D bowl | showing the shape | 3D plots are hard to read exactly |
| `torch.tensor(..., requires_grad=True)`, `.backward()`, `.grad` | automatic derivatives | gradients of any model | gradients **add up**; the default type is `float32` |
| `torch.autograd.gradcheck` | numeric test of a gradient | testing your own PyTorch operations | needs `float64` |
| `scipy.optimize.approx_fprime` | numeric gradient (forward difference) | quick checks | forward only, so less exact |
| `scipy.optimize.check_grad` | compares your gradient function with a numeric one | quick checks | uses a forward difference, so do not expect 1e-6 on large costs |

---

## 14. The workflow and the day summary

```text
1. Choose the cost J. Say how it treats big mistakes.
2. For two weights, draw J once, to see its shape.
3. Derive ∂J/∂w and ∂J/∂b with the chain rule.
4. Gradient check: central difference (float64), away from the minimum.
5. Compare with autograd.
6. Look at which rows give the biggest pull.
```

| Idea | One line |
|---|---|
| Cost | `J = (1/2n) Σ(ŷ − y)²` = MSE ÷ 2 |
| Bowl | convex for linear regression: one minimum |
| Derivative | slope; its sign says which way is up |
| Chain rule | outer derivative × inner derivative |
| Partial derivative | one variable moves, the others stand still |
| Gradients of J | `∂J/∂w = mean((ŷ−y)·x)`, `∂J/∂b = mean(ŷ−y)` |
| Minimum | both partials are 0; this gives the Day 4 formulas |
| Numeric check | central beats forward; h can be too small |
| Why not absolute error | corner at 0; its slope does not shrink smoothly |

**Done when:** your numeric and formula gradients agree to **1e-6**, and you can draw the cost bowl from
memory and mark its minimum.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
Day 6 uses these two slopes to **walk down the bowl**, step by step.
