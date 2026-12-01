# Day 13 — Overfitting, underfitting and bias–variance: too simple or too flexible?

[← Day page](README.md)

Day 12 taught you **how to measure** an error. Today you learn **why** a model is wrong on new data, and **what to do next**.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

---

## 1. The idea: three students

Three students prepare for a maths exam with the same practice paper.
- **Student A** learns one rule: "the answer is about 50". A does badly on the paper **and** on the exam.
- **Student B** learns every practice answer by heart. B is perfect on the paper and bad on the exam.
- **Student C** learns the method. C is good on both.

| Word | Plain meaning | Student |
|---|---|---|
| **Underfitting** | the model is **too simple** to learn the real pattern | A |
| **Overfitting** | the model learns the pattern **and the accidents** of the training rows | B |
| **Generalisation** | how well a model works on **new** data of the same kind | C is good at it |
| **Complexity** (or **flexibility**) | how many different shapes a model can make | |
| **Noise** | the part of the answer that the inputs cannot explain | |

**Quick check:** A model is excellent on its training rows and much worse on new rows. Which problem is this?

**Interview answer:**
> "Underfitting means the model is too simple, so it does badly even on training data. Overfitting means it also learns the noise, so it does well on training data and much worse on new data."

---

## 2. Training error, validation error and the gap

| Word | Definition |
|---|---|
| **Training error** | the error on the rows the model **learned from** |
| **Validation error** | the error on rows it **did not learn from**, used to make choices |
| **Gap** | validation error − training error (same metric) |

### By hand: three models, five points
These are **tiny practice numbers**. Training points (x, y): (1, 2), (2, 4), (3, 3). Validation points: (4, 4.5), (5, 4).
`ŷ` ("y-hat") means the **predicted** value.

| Model | Equation | Flexibility |
|---|---|---|
| constant | ŷ = 3 (the training mean) | very low |
| line | ŷ = 0.5x + 2 (least squares, Day 4) | low |
| curve | ŷ = −1.5x² + 6.5x − 3 (goes through all training points) | high |

Each cell shows the prediction, then the squared error:

| Point | real y | constant | line | curve |
|---|---|---|---|---|
| train x = 1 | 2 | 3 → 1 | 2.5 → 0.25 | 2 → 0 |
| train x = 2 | 4 | 3 → 1 | 3 → 1 | 4 → 0 |
| train x = 3 | 3 | 3 → 0 | 3.5 → 0.25 | 3 → 0 |
| val x = 4 | 4.5 | 3 → 2.25 | 4 → 0.25 | −1 → 30.25 |
| val x = 5 | 4 | 3 → 1 | 4.5 → 0.25 | −8 → 144 |

RMSE (Day 1) = the square root of the mean squared error.

```text
constant:  train √(2 ÷ 3)   = 0.816    validation √(3.25 ÷ 2)   = 1.275    gap  0.459
line:      train √(1.5 ÷ 3) = 0.707    validation √(0.50 ÷ 2)   = 0.500    gap -0.207
curve:     train √(0 ÷ 3)   = 0.000    validation √(174.25 ÷ 2) = 9.334    gap  9.334
```

The curve is **perfect** in training and terrible on new points. That is overfitting in five points.
The line has a **negative** gap. That can happen when the validation rows are easy, mostly when there are few of them.

### Reading the two errors
"High" needs something to compare with: the **baseline** (Day 1) and the error that is **good enough** for the job.

| Training error | Gap | Likely problem |
|---|---|---|
| high | small | **underfitting** |
| low | large | **overfitting** |
| high | large | both |
| low | small | good fit |

A large gap is a **warning**, not a proof. It can also appear when the validation rows are a **different kind** of data (a later year, another city).

**Quick check:** Training RMSE is 2.0 and validation RMSE is 9.0. What is the gap, and what do you suspect?

**Interview answer:**
> "High training error means underfitting. A low training error with a much higher validation error means overfitting. I judge 'high' against a baseline and the error the job needs."

---

## 3. One knob for flexibility: the polynomial degree

We need a model where we can **turn the flexibility up and down**.

**Definition:** a **polynomial** of **degree d** adds up powers of x, up to x to the power d.

```text
ŷ = w0 + w1·x + w2·x² + ... + wd·x^d
```

| Symbol | Meaning |
|---|---|
| `x` | the input |
| `w0 ... wd` | the **weights**: the numbers the model learns |
| `x²` | x times x |
| `d` | the **degree**: the highest power |

Degree 1 is a straight line. Degree 2 can bend once. Higher degrees can bend more.

This is still **linear regression**: the weights are not squared or multiplied together. So you make the columns 1, x, x², ... and use least squares (Day 7). Day 14 teaches polynomial features for many columns.

**By hand:** x = 2 and weights [1, 0, −1, 0.5]. The columns are 1, x, x², x³ = 1, 2, 4, 8.
ŷ = 1×1 + 0×2 + (−1)×4 + 0.5×8 = **1**.

### Our practice data
We **make up** this data to teach the idea. Only then do we **know the truth**:

```text
y = sin(2.5x + 1) + noise
```

`sin` draws a smooth wave. The noise is random, with a Normal shape, mean 0 and standard deviation **0.3**. We make 30 training rows and 100 validation rows, with x from −1 to 1.

![Degrees 1, 3 and 15 fitted to the same 30 points](plots/three_fits.png)

Degree 1 cannot follow the wave (**underfitting**). Degree 3 is close to the truth. Degree 15 bends to reach the noisy dots (**overfitting**).

**A warning about size.** If x is 200, then x¹⁵ has 35 digits and the computer loses accuracy. First bring x to about −1 to 1 (Day 11 teaches scaling).

**Quick check:** How many weights does a degree-15 polynomial of one input have?

**Interview answer:**
> "A higher polynomial degree gives a more flexible model. It is still linear regression, because the model is linear in the weights."

---

## 4. The validation curve

**Definition:** a **validation curve** shows training error and validation error for **different values of one setting**. Here the setting is the degree.

**Steps:** (1) choose the values; (2) for each, fit on **training** rows; (3) measure on training and on validation rows; (4) plot both; (5) choose by **validation** error.

The code works **from scratch** first: `np.vander` makes the columns 1, x, ..., x^d, and `np.linalg.lstsq` finds the weights. Then scikit-learn does the same.
- `validation_curve` normally uses cross-validation (Day 40). `PredefinedSplit` makes it use **our** split: `-1` = always training, `0` = validation.
- scikit-learn reports errors as **negative** numbers, so that "bigger is better".
- `polynomialfeatures__degree` means the `degree` setting of the step `polynomialfeatures`.
- `x[:, None]` turns a list of numbers into a table with one column.

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import PredefinedSplit, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

def true_f(x):                                    # the curve that we made up
    return np.sin(2.5 * x + 1)

rng = np.random.default_rng(42)
x_train = rng.uniform(-1, 1, 30)
y_train = true_f(x_train) + rng.normal(0, 0.3, 30)
x_val = rng.uniform(-1, 1, 100)
y_val = true_f(x_val) + rng.normal(0, 0.3, 100)

mine = []                                         # from scratch
print("degree  train    val    gap  biggest |weight|")
for d in range(1, 16):
    w = np.linalg.lstsq(np.vander(x_train, d + 1, increasing=True), y_train, rcond=None)[0]
    tr = np.sqrt(np.mean((y_train - np.vander(x_train, d + 1, increasing=True) @ w) ** 2))
    va = np.sqrt(np.mean((y_val - np.vander(x_val, d + 1, increasing=True) @ w) ** 2))
    mine.append(va)
    print(f"{d:>6}  {tr:.3f}  {va:.3f}  {va - tr:.3f}  {np.abs(w).max():>10.1f}")

_, val_scores = validation_curve(                 # library
    make_pipeline(PolynomialFeatures(include_bias=False), LinearRegression()),
    np.concatenate([x_train, x_val])[:, None], np.concatenate([y_train, y_val]),
    param_name="polynomialfeatures__degree", param_range=range(1, 16),
    cv=PredefinedSplit([-1] * 30 + [0] * 100), scoring="neg_root_mean_squared_error")
print("scikit-learn gives the same validation errors:", np.allclose(-val_scores[:, 0], mine))
```
```output
degree  train    val    gap  biggest |weight|
     1  0.574  0.626  0.052         0.6
     2  0.296  0.369  0.072         1.7
     3  0.259  0.329  0.070         1.6
     4  0.223  0.329  0.106         3.3
     5  0.217  0.344  0.127         3.4
     6  0.212  0.372  0.161         3.5
     7  0.212  0.371  0.160         3.5
     8  0.211  0.366  0.155        10.8
     9  0.209  0.354  0.145        43.1
    10  0.209  0.348  0.139        50.4
    11  0.207  0.380  0.173       263.9
    12  0.191  0.739  0.548      1907.9
    13  0.188  0.548  0.361      2090.2
    14  0.177  0.976  0.799      7824.6
    15  0.175  0.595  0.420      9680.3
scikit-learn gives the same validation errors: True
```

![Training and validation RMSE for degrees 1 to 15](plots/validation_curve.png)

| What you see | Meaning |
|---|---|
| training RMSE goes down (or stays equal) as the degree grows | the old fit is still possible (new weight = 0), so least squares cannot get **worse on training rows** |
| degree 1: both errors are high | underfitting |
| degrees 3 and 4: lowest validation RMSE (0.329) | the best region on this split |
| degrees 12 to 15: much higher validation error | overfitting; the line is also **jumpy** |
| degree 15 training RMSE is **0.175**, far below the noise **0.3** | it has fitted a lot of the noise. A smaller dip below 0.3 is normal on training rows (degree 3: 0.259). We know the noise only because we made the data |
| the biggest weight grows from below 2 to thousands | huge weights that cancel each other are a common sign of overfitting. **Day 14** punishes big weights |

**The choice:** degrees 3 and 4 are equal to 3 decimals. On a tie, prefer the **simpler** one: degree 3.

**Quick check:** Why can you not choose the degree by the training error?

**Interview answer:**
> "A validation curve shows training and validation error against one setting. I choose near the lowest validation error, and prefer the simpler model on a tie."

---

## 5. The learning curve

**Definition:** a **learning curve** shows training and validation error as the **number of training rows grows**. The model recipe stays the same. It answers: **"Will more data help?"**

```text
 HIGH BIAS (underfitting)              HIGH VARIANCE (overfitting)
 error                                 error
  | \___ validation ________            | \
  |      _______________                |  \___ validation
  |  ___/        training               |      `------____
  | /                                   |       _____-----
  |/                                    |  ____/ training
  +--------------------- rows           +--------------------- rows
   lines meet early, HIGH                a big gap that shrinks
```

(Section 6 gives **bias** and **variance** their exact meanings.)

**Steps:** (1) fix the recipe; (2) choose sizes; (3) for each size, fit on that many training rows; (4) measure on those rows and on the **same** validation rows every time; (5) repeat with other rows, because small samples can be lucky.

Below, each size is repeated 300 times. We report the **median** (the middle value), so a few wild fits do not decide the number.

```python
import numpy as np

def true_f(x):
    return np.sin(2.5 * x + 1)

rng = np.random.default_rng(42)
x_val = rng.uniform(-1, 1, 2000)
y_val = true_f(x_val) + rng.normal(0, 0.3, 2000)

for d in (1, 9):
    print(f"degree {d}:    rows  train    val    gap")
    rng = np.random.default_rng(100)
    for n in (20, 30, 50, 100, 200, 500):
        train_scores, val_scores = [], []
        for repeat in range(300):
            x = rng.uniform(-1, 1, n)
            y = true_f(x) + rng.normal(0, 0.3, n)
            w = np.linalg.lstsq(np.vander(x, d + 1, increasing=True), y, rcond=None)[0]
            train_scores.append(np.sqrt(np.mean((y - np.vander(x, d + 1, increasing=True) @ w) ** 2)))
            val_scores.append(np.sqrt(np.mean((y_val - np.vander(x_val, d + 1, increasing=True) @ w) ** 2)))
        tr, va = np.median(train_scores), np.median(val_scores)
        print(f"{n:>17}  {tr:.3f}  {va:.3f}  {va - tr:.3f}")
```
```output
degree 1:    rows  train    val    gap
               20  0.567  0.628  0.061
               30  0.570  0.619  0.048
               50  0.579  0.614  0.035
              100  0.591  0.608  0.018
              200  0.596  0.605  0.009
              500  0.598  0.604  0.006
degree 9:    rows  train    val    gap
               20  0.206  1.011  0.805
               30  0.243  0.445  0.202
               50  0.266  0.342  0.076
              100  0.284  0.316  0.031
              200  0.292  0.306  0.014
              500  0.296  0.302  0.005
```

![Learning curves for degree 1 and degree 9](plots/learning_curves.png)

| | Degree 1 | Degree 9 |
|---|---|---|
| at 20 rows | small gap (0.061) | large gap (0.805) |
| at 500 rows | lines meet near **0.60** | lines meet near **0.30** |
| compared with the noise 0.3 | far above | close |
| diagnosis | **high bias** | **high variance** when rows are few |
| will more rows help? | **no** | **yes** |

**On real data:** [dataset practice](dataset_practice.md), lesson 4, asks you to read three learning curves of the diabetes data.

**Why does training error go up with more rows?** It is easier to fit 20 points closely than 500 points with the same number of weights.

**Quick check:** Training and validation RMSE are both 12, flat as rows are added. Your target is 5. Will more rows help?

**Interview answer:**
> "If both lines meet at a high error, the model has high bias and more data will not help much. A large gap that is still closing means high variance, and more data should help."

---

## 6. New maths: bias, variance and noise

### The story
Think of darts. The centre of the board is the true answer. For a model, each dart is the prediction from **one possible training set**.

```text
 low bias, low variance     low bias, high variance    high bias, low variance
        .:.                    .        .                              .:.
       :(+):                      (+)                     (+)          :::
        ':'                    .        .                              ':'
   tight, in the centre       centred, but scattered      tight, but off-centre
```

- **Bias** = how far the **centre of the darts** is from the target.
- **Variance** = how **scattered** the darts are around their own centre.

### New word: expected value
**Definition:** the **expected value** `E[something]` is its **average over very many repeats**. For one dice roll it is (1+2+3+4+5+6) ÷ 6 = 3.5.

### The setting
```text
y = f(x) + ε
```

| Symbol | Meaning |
|---|---|
| `f(x)` | the true pattern (in real life, unknown) |
| `ε` ("epsilon") | **noise**: random, with mean 0 |
| `σ²` ("sigma squared") | the **variance of the noise** |
| `y` | what you observe |
| `ŷ` | the prediction at x of a model trained on **one** training set |
| `m = E[ŷ]` | the **average prediction** over very many training sets |

| Part | Formula | Plain words |
|---|---|---|
| **Bias** | `m − f(x)` | how wrong the **average** model is |
| **Variance** | `E[(ŷ − m)²]` | how much the prediction **changes** with the training set |
| **Noise** | `σ²` | how much y jumps around f(x) |

The equation of the day:

```text
E[(y − ŷ)²]  =  Bias²  +  Variance  +  Noise
```

### By hand
At one x, the truth is **f(x) = 10**. A new y is **9** or **11**, with equal chance. The same recipe, trained on 4 different training sets, predicts **7, 9, 8, 8**.

```text
average prediction  m = (7 + 9 + 8 + 8) ÷ 4          = 8
bias                  = 8 − 10                        = −2        bias² = 4
variance              = (1 + 1 + 0 + 0) ÷ 4           = 0.5       (squared distances from 8)
noise                 = ((9−10)² + (11−10)²) ÷ 2      = 1
bias² + variance + noise = 4 + 0.5 + 1                = 5.5
```

Check it **directly**: square the error for every prediction with every possible y.

| | ŷ = 7 | ŷ = 9 | ŷ = 8 | ŷ = 8 |
|---|---|---|---|---|
| y = 9 | 4 | 0 | 1 | 1 |
| y = 11 | 16 | 4 | 9 | 9 |

The sum is 44, and 44 ÷ 8 = **5.5**. The two ways agree exactly.

### Why it is true
Add and subtract `f` and `m` inside the error:

```text
y − ŷ  =  (y − f)  +  (f − m)  +  (m − ŷ)
        =    ε     +   −bias   +  (average model minus this model)
```

When you square it, you get **three squares** and some **cross products** (one part times another).
- The three squares average to **noise**, **bias²** and **variance**.
- Products with `ε` average to 0: the noise has mean 0, and the **new** noise has no link with the training set.
- `(f − m) × (m − ŷ)` averages to 0: the first part is a fixed number, and the second averages to 0 because `m` is the average of ŷ.

### Be careful
- Bias and variance describe a **recipe** (kind of model + settings + number of rows). One fitted line alone has no variance.
- Noise is also called **irreducible error**: it cannot be reduced **with these inputs**. A new useful input can explain part of it (section 9).
- This clean three-part split is for **squared error**.
- "Bias" also means the **bias term** (intercept) in neural networks, and **unfair bias** against people. These are different ideas.

**Quick check:** The truth at x is 10. Every training set gives the prediction 12. What are bias² and variance?

**Interview answer:**
> "For squared error, the expected error is bias squared plus variance plus noise. Bias is how far the average model is from the truth. Variance is how much the model changes between training sets. Noise cannot be reduced with the same inputs."

---

## 7. Measure bias and variance by simulation

With real data we do not know `f`. With made-up data we can measure each part.

**Steps:** fix 30 training positions x, equally spaced. Make **2,000 training sets**: same x, **new noise**. Fit each. Predict at 201 positions. At each position, m = the average of the 2,000 predictions. Then average bias² and variance over the positions. **Check:** compare the sum with the measured error on **new** noisy y.

(We keep x fixed to keep it simple. With random x, high degrees are even wilder, because some sets leave holes near the ends.)

```python
import numpy as np

def true_f(x):
    return np.sin(2.5 * x + 1)

x_train = np.linspace(-1, 1, 30)
x_test = np.linspace(-1, 1, 201)
rng = np.random.default_rng(42)
many_y = true_f(x_train) + rng.normal(0, 0.3, (2000, 30))      # 2000 training sets
new_y = true_f(x_test) + rng.normal(0, 0.3, (2000, 201))       # new answers to predict

print("degree   bias²  variance  noise     sum  measured")
for d in (1, 2, 3, 4, 5, 6, 9, 12, 15):
    weights = np.linalg.lstsq(np.vander(x_train, d + 1, increasing=True), many_y.T, rcond=None)[0]
    preds = (np.vander(x_test, d + 1, increasing=True) @ weights).T      # 2000 x 201
    bias2 = np.mean((preds.mean(axis=0) - true_f(x_test)) ** 2)
    variance = np.mean(preds.var(axis=0))
    measured = np.mean((new_y - preds) ** 2)
    print(f"{d:>6}  {bias2:.4f}    {variance:.4f}   0.09  {bias2 + variance + 0.09:.4f}    {measured:.4f}")
```
```output
degree   bias²  variance  noise     sum  measured
     1  0.2719    0.0057   0.09  0.3677    0.3671
     2  0.0296    0.0084   0.09  0.1280    0.1278
     3  0.0067    0.0111   0.09  0.1078    0.1079
     4  0.0002    0.0138   0.09  0.1040    0.1040
     5  0.0000    0.0163   0.09  0.1063    0.1063
     6  0.0000    0.0187   0.09  0.1088    0.1088
     9  0.0000    0.0273   0.09  0.1173    0.1172
    12  0.0000    0.0379   0.09  0.1279    0.1277
    15  0.0000    0.0578   0.09  0.1478    0.1478
```

The "sum" and "measured" columns differ only in the 3rd or 4th decimal. They are not identical because 2,000 repeats are not "infinitely many".

![Bias squared, variance, noise and total error against degree](plots/bias_variance.png)

![Twenty fitted curves for degrees 1, 4 and 15](plots/many_fits.png)

| Degree | The 20 curves | Meaning |
|---|---|---|
| 1 | close together, far from the truth | **high bias, low variance** |
| 4 | close together, close to the truth | low bias, low variance |
| 15 | centred on the truth, spread wider, most near the ends | **low bias, high variance** |

- Bias² falls fast: 0.2719 → 0.0296 → 0.0067 → 0.0002.
- Variance rises: from 0.0057 (degree 1) to 0.0578 (degree 15).
- The total is lowest at **degree 4** (0.1040). Degree 3 is very close (0.1078). That is why one validation set could not separate them.
- No degree goes below the noise, 0.09.

This U shape is the **bias–variance trade-off**. It is the usual picture for classic models. It is not a law for every model: very large neural networks can behave differently.

**A handy rule for least squares:** at the training positions, the **average variance is exactly σ² × p ÷ n** (`p` = number of weights, `n` = rows). For degree 4: 0.09 × 5 ÷ 30 = 0.015. (The table uses other positions, so it differs a little.) So **more weights → more variance, and more rows → less variance**.

**Quick check:** For degree 2 in the table, which part is bigger: bias² or variance?

**Interview answer:**
> "As flexibility grows, bias usually falls and variance rises, so total error is often U-shaped."

---

## 8. Real data: the fuel use of cars

The **Auto MPG** table has one row for each car model from 1970 to 1982.

| Column | Meaning |
|---|---|
| `mpg` | **target:** miles per US gallon (higher = less fuel used) |
| `horsepower` | engine power |
| `weight` | weight in pounds |
| `model_year` | 70 means 1970 |

398 rows; **6 have no horsepower**. We drop them today (Day 9 teaches other choices). We split the 392 rows with seed 42: **274 training, 59 validation, 59 test**. The test rows are **not used** today.

**Question:** what degree of `horsepower` predicts `mpg` best? The pipeline moves horsepower to −1…1 (learned from training rows only), then makes the powers. The code also repeats the split **200 times**, using only the 333 training + validation rows.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

cars = pd.read_csv("datasets/mpg.csv").dropna(subset=["horsepower"]).reset_index(drop=True)
order = np.random.default_rng(42).permutation(len(cars))
x, y = cars[["horsepower"]].to_numpy(), cars["mpg"].to_numpy()

def scores(train, val, d):
    model = make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(d, include_bias=False),
                          LinearRegression()).fit(x[train], y[train])
    return [np.sqrt(np.mean((y[r] - model.predict(x[r])) ** 2)) for r in (train, val)]

dev = order[:333]                                   # the other 59 rows are the test set
repeats = np.zeros((200, 15))
for seed in range(200):
    mixed = np.random.default_rng(seed).permutation(dev)
    repeats[seed] = [scores(mixed[:274], mixed[274:], d)[1] for d in range(1, 16)]
wins = np.bincount(repeats.argmin(axis=1) + 1, minlength=16)

print("        our one split           200 splits")
print("degree  train    val     gap    median val  90th pct  splits won")
for d in (1, 2, 3, 5, 7, 9, 12, 14, 15):
    tr, va = scores(order[:274], order[274:333], d)
    col = repeats[:, d - 1]
    print(f"{d:>6}  {tr:.3f}  {va:.3f}  {va - tr:.3f}  {np.median(col):>10.3f}  "
          f"{np.percentile(col, 90):>8.3f}  {wins[d]:>10}")
```
```output
        our one split           200 splits
degree  train    val     gap    median val  90th pct  splits won
     1  5.007  4.357  -0.649       4.927     5.533           3
     2  4.503  3.800  -0.702       4.432     5.112          18
     3  4.496  3.826  -0.670       4.465     5.163          28
     5  4.447  3.773  -0.674       4.470     5.115          23
     7  4.418  3.679  -0.739       4.458     5.129          49
     9  4.417  3.665  -0.752       4.506     5.202           9
    12  4.392  3.743  -0.649       4.575     5.359           3
    14  4.376  3.818  -0.558       4.683    18.338           1
    15  4.308  3.923  -0.386       4.648    54.692          36
```

The **90th percentile** is the value that 90% of the 200 scores are below. It shows the **bad cases**.

**On our one split**
- Degree 1 → 2 is a big step: validation 4.357 → 3.800. A straight line **underfits**.
- Validation error is **below** training error at every degree shown. These 59 cars happen to be easier.
- The lowest validation RMSE in this list is at degree 9 (3.665). Should we choose 9?

**On 200 splits**
- Degree 2 has the **lowest median** (4.432) of the degrees shown. The medians of degrees 2, 3, 5, 7 and 9 are all within 0.1.
- Degree 7 wins most often, but degree 15 is second. "The winner of one split" is **unstable**.
- Degrees 14 and 15 have huge 90th percentiles: in some splits they fail badly. That is **high variance**.

**Our choice: degree 2.** It is the simplest of the almost-equal degrees, and its bad cases are not wild. Cross-validation (**Day 40**) is the standard tool for this kind of check.

**Quick check:** Degree 15 won many splits. Why is that not a good reason to use it?

**Interview answer:**
> "On a small validation set the best setting can change from split to split. I look at several splits, and if scores are nearly equal I choose the simpler, more stable model."

---

## 9. Error analysis: which cars are wrong?

Look at the chosen degree-2 model: its worst validation rows, and groups of years. A **residual** is actual − predicted (Day 4). Positive means the model guessed **too low**.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

cars = pd.read_csv("datasets/mpg.csv").dropna(subset=["horsepower"]).reset_index(drop=True)
order = np.random.default_rng(42).permutation(len(cars))
train, val = order[:274], order[274:333]
x, y = cars[["horsepower"]].to_numpy(), cars["mpg"].to_numpy()
model = make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(2, include_bias=False),
                      LinearRegression()).fit(x[train], y[train])

report = cars.iloc[val][["name", "model_year", "horsepower", "mpg"]].copy()
report["predicted"] = model.predict(x[val]).round(1)
report["residual"] = (report["mpg"] - report["predicted"]).round(1)
print(report.sort_values("residual", key=abs, ascending=False).head(5).to_string(index=False))
print()
years = pd.cut(report["model_year"], [69, 73, 77, 82], labels=["1970-73", "1974-77", "1978-82"])
print(report.groupby(years, observed=True)["residual"].agg(["count", "mean"]).round(2))
```
```output
                  name  model_year  horsepower  mpg  predicted  residual
             vw rabbit          80        76.0 41.5       28.7      12.8
chrysler lebaron salon          81        85.0 17.6       26.3      -8.7
              fiat 128          73        49.0 29.0       36.9      -7.9
         ford maverick          73        88.0 18.0       25.6      -7.6
            ford pinto          73        85.0 19.0       26.3      -7.3

            count  mean
model_year
1970-73        25 -1.61
1974-77        16 -2.01
1978-82        18  1.99
```

- The largest miss is a 1980 car that uses **much less fuel** than its horsepower suggests.
- The mean residual is **negative** for 1970–77 (guesses too high) and **positive** for 1978–82 (too low).
- The model **cannot see the year**. A likely reason is that later cars of the same power used less fuel. The data shows the pattern; it does not prove the reason.

**The key point:** no degree of `horsepower` can add this information. For a horsepower-only model, the year effect is part of the **noise**. When you add the column, it is no longer noise.

**Quick check:** What would you try next, after this table?

**Interview answer:**
> "I look at residuals by group. A pattern in a group shows information the model does not use. More flexibility on the same features cannot add it; I need a new feature."

---

## 10. The improve ladder

Every step uses the same 274 training and 59 validation rows. The second part of the code looks inside the last step.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

cars = pd.read_csv("datasets/mpg.csv").dropna(subset=["horsepower"]).reset_index(drop=True)
order = np.random.default_rng(42).permutation(len(cars))
train, val = order[:274], order[274:333]
y = cars["mpg"].to_numpy()

def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))

guess = y[train].mean()
print(f"V1 mean baseline       columns  0  train {rmse(y[train], guess):.3f}  val {rmse(y[val], guess):.3f}")
three = ["horsepower", "weight", "model_year"]
for name, cols, degree in [("V2 horsepower, deg 1", ["horsepower"], 1),
                           ("V3 horsepower, deg 2", ["horsepower"], 2),
                           ("V4 3 features, deg 1", three, 1),
                           ("V5 3 features, deg 2", three, 2),
                           ("V6 3 features, deg 3", three, 3)]:
    X = cars[cols].to_numpy(float)
    model = make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(degree, include_bias=False),
                          LinearRegression()).fit(X[train], y[train])
    print(f"{name:<22} columns {model[1].n_output_features_:>2}  "
          f"train {rmse(y[train], model.predict(X[train])):.3f}  val {rmse(y[val], model.predict(X[val])):.3f}")

errors = y[val] - model.predict(X[val])              # model and X are still V6 here
worst = np.argmax(np.abs(errors))
print("\nV6 worst row:")
print(cars.iloc[val[worst]][["name"] + three + ["mpg"]].to_string())
print("predicted:", round(model.predict(X[val[[worst]]])[0], 1))
print("V6 val RMSE without this row:", round(np.sqrt(np.mean(np.delete(errors, worst) ** 2)), 3))
strong = cars.iloc[train].query("horsepower >= 200")
print("training cars with 200+ horsepower:", len(strong), "| lightest:", strong["weight"].min(), "lb")
```
```output
V1 mean baseline       columns  0  train 7.875  val 7.825
V2 horsepower, deg 1   columns  1  train 5.007  val 4.357
V3 horsepower, deg 2   columns  2  train 4.503  val 3.800
V4 3 features, deg 1   columns  3  train 3.393  val 3.075
V5 3 features, deg 2   columns  9  train 2.761  val 2.692
V6 3 features, deg 3   columns 19  train 2.552  val 5.446

V6 worst row:
name          buick estate wagon (sw)
horsepower                      225.0
weight                           3086
model_year                         70
mpg                              14.0
predicted: 51.3
V6 val RMSE without this row: 2.498
training cars with 200+ horsepower: 9 | lightest: 4278 lb
```

| Step | What it changes | Validation result |
|---|---|---|
| V1 → V2 | use an input at all | much better |
| V2 → V3 | against underfitting: add a **bend** | better |
| V3 → V4 | against underfitting: add **useful features** (straight again) | better |
| V4 → V5 | against underfitting: curves and pairs | better |
| V5 → V6 | even more flexibility | **much worse**, although training improved |

**Why did V6 fail?** One car has very high power but is **much lighter** than every strong car in the training rows. V6 has no strong, light car to learn from, so its curved surface can go anywhere there. It predicts 51.3 mpg for a car that does 14.
- The table cannot say whether this weight is a **typing error** or a real, unusual car.
- We **do not delete** the row to get a nicer score. V6 stays at 5.446.
- Without the row it would be 2.498, a little below V5's **full** score. That is not a fair comparison: you cannot remove a hard row for one model only.

**We choose V5.** We compared several versions on the same 59 rows, so 2.692 is probably a little optimistic. The 59 test rows are still unused.

**Quick check:** From V5 to V6, training error went down and validation error went up. Which problem is this?

**Interview answer:**
> "I add flexibility step by step and watch validation error. When a more flexible model gets worse, I check which rows cause it. High-degree models can behave wildly where there is little training data."

---

## 11. What to do next

| What you see | Name | Try this | Unlikely to help much |
|---|---|---|---|
| training error high, gap small | high bias | better features; higher degree or a more flexible model; less regularization (Day 14) | only more rows |
| training error low, gap large | high variance | more rows; lower degree; fewer columns; regularization (Day 14) | a more flexible model |
| training error high, gap large | both | better features **and** control of flexibility | |
| both low | good fit | stop, or study error groups | |

**Four ways to reduce overfitting** (a common interview question):
1. **More training data**, of the same kind as future data.
2. **A simpler model:** lower degree or fewer features.
3. **Regularization:** a penalty for big weights (Day 14).
4. **Averaging many models**, for example random forests (Part 3).

Another one is **early stopping** (stop when validation error stops improving), for models that train step by step.

**About cross-validation:** it helps you **detect** overfitting and **choose** settings. By itself it does not change the model.

**Check first:** is there **leakage** (Day 1)? Are the validation rows a different kind of data?

**Quick check:** Your model has high training error. A colleague wants to buy more rows. What do you answer?

**Interview answer:**
> "To reduce overfitting I can get more data, simplify the model, regularize it, or average many models. For underfitting I add better features or flexibility. I confirm each change on validation data."

---

## 12. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `np.vander(x, d + 1, increasing=True)` | columns 1, x, ..., x^d | one input, from scratch | scale large x first |
| `np.linalg.lstsq` | least-squares weights | stable solving (Day 7) | with more columns than rows it returns the smallest-weight solution |
| `PolynomialFeatures` | powers and products of columns | polynomial models | the number of columns grows very fast |
| `make_pipeline` | joins steps into one model | so every step is fitted on training rows only (Day 15) | step names are the class names in lower case |
| `validation_curve` | errors against one setting | choosing a setting | negative scores; cross-validation by default |
| `learning_curve` | errors against training size | "will more data help?" ([dataset practice](dataset_practice.md) checks it against a loop) | `shuffle=False` takes the first rows in their order |
| `PredefinedSplit` | your own train/validation split | you already split the data | `-1` = training only |
| `ValidationCurveDisplay`, `LearningCurveDisplay` | draw these curves | quick pictures | still read the numbers |

---

## 13. The workflow and day summary

```text
1. Measure the baseline
2. Fit; measure training AND validation error
3. Compare with the baseline and the target; look at the gap
4. Draw a learning curve (will rows help?) or a validation curve (which setting?)
5. Look at the worst rows and groups
6. Change ONE thing, then measure again
7. At the very end, check the test set once
```

| Idea | One line |
|---|---|
| Underfitting | too simple: high error even on training rows |
| Overfitting | learns noise: low training error, much higher validation error |
| Gap | validation − training; it can be negative by chance |
| Validation curve | error against one setting: choose the setting |
| Learning curve | error against number of rows: will more data help? |
| Bias | how wrong the average model is |
| Variance | how much the model changes between training sets |
| Equation | expected squared error = bias² + variance + noise |

**Done when:** you can read a learning curve and say what to do next. Test yourself with the final task in [dataset practice](dataset_practice.md).

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
