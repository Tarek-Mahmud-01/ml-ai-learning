# Day 4 — Simple linear regression: the line and the residual

[← Chapter page](../README.md)

On Day 3 you asked: **do two columns move together?** Today you use that to **predict** one column from the other.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

| Symbol | Meaning |
|---|---|
| `x`, `y` | the input and the true answer of one row |
| `ŷ` ("y hat") | the predicted answer |
| `w`, `b` | the slope and the intercept of the line |
| `e` | the residual, `y − ŷ` |
| `x̄`, `ȳ` ("x bar") | the means of x and of y |
| `n`, `i` | the number of rows, and a row number (`yᵢ` is the y of row i) |
| `Σ` ("sum") | add all the values |

---

## 1. The idea: draw one line, then use it

**A story.** A customer of your pizza shop asks: "I live 7 km away. How long will delivery take?"
In your last 10 orders, those that went farther usually took longer.
These are **tiny practice numbers**, made for this lesson, so you can calculate by hand.

| distance in km (x) | 1 | 2 | 3 | 4 | 5 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| time in minutes (y) | 20 | 19 | 23 | 28 | 33 | 27 | 34 | 35 | 37 | 44 |

The dots are not on one straight line, but they roughly follow one. With a good line, you can read an answer for 7 km.

**Definition:** **Simple linear regression** predicts a **number** from **one** numeric **feature** (input column),
using a **straight line**. The computer learns the line from rows whose answers (the **target**) are known.
"Simple" means one feature. Many features is **multiple** regression (Day 7).

| Step | What it means | When | Who and how |
|---|---|---|---|
| 1 Choose the shape | the model is a straight line | before training | you, after a scatter plot |
| 2 Learn the line | find its two numbers | training | the computer, with a formula (section 5) |
| 3 Predict | use the line | when a new order arrives | the computer puts x into the line |
| 4 Judge | how wrong is it? | after training | you: residuals, RMSE, a baseline |

| Good choice when | Bad choice when |
|---|---|
| the scatter plot looks like a straight band | the dots follow a curve |
| one numeric feature carries a clear signal | many features matter together (Day 7) |
| people must understand the model | one strange point controls the line (section 11) |
| it is your next step after the mean baseline | you must predict far outside your data |

**Quick check 1:** "Predict the price of a flat from its size." What is x? What is y? Is it regression?

**Interview answer:**
> "Simple linear regression predicts a continuous number from one feature with a straight line. It learns two numbers, the slope and the intercept, from labelled data."

---

## 2. The line: slope and intercept

```text
ŷ = w × x + b
```

| Part | Other names | In the pizza story |
|---|---|---|
| `w` | **slope**, weight, coefficient | extra **predicted** minutes for **one more** km |
| `b` | **intercept**, bias | predicted minutes when x = 0 |

`w` and `b` are the **parameters**: numbers learned from data. Your class notes write `ŷ = b₀ + b₁x`, and some books
write `y = mx + c`. It is the same line. (Day 13 uses the word "bias" for a **different** idea.)

**The slope is "rise over run".** Take `ŷ = 3x + 15` (you calculate it in section 5). At x = 3 it gives 24.
At x = 7 it gives 36.

```text
slope = change in ŷ ÷ change in x = (36 − 24) ÷ (7 − 3) = 3
```

A positive slope goes up, a negative slope goes down, and a slope of 0 is a flat line.

**Three cautions**
1. "The prediction changes" does **not** mean "x causes y" (Day 3).
2. **The slope has a unit:** minutes per km. In metres, the same model has a slope of 0.003.
   So the size of a slope does **not** tell you how strong the relationship is.
3. **The intercept may have no real meaning.** Our data covers 1 to 9 km, not 0 km. You may think "15 minutes
   is the cooking time", but this data cannot prove it.

**Quick check 2:** In `ŷ = 50 + 4x` (x = study hours, ŷ = predicted mark), what does 4 mean? Predict for 3 hours.

**Interview answer:**
> "The slope is how much the prediction changes when the feature goes up by one unit. The intercept is the prediction when the feature is zero. It has a real meaning only if zero is realistic and close to the data."

---

## 3. The residual

**A story.** A friend guesses the line `ŷ = 4x + 10`. For 3 km it predicts 22 minutes. The real time was 23.

**Definition:** A **residual** is the **actual value minus the predicted value** of one row.

```text
eᵢ = yᵢ − ŷᵢ          (actual − predicted)
```

| Residual | Meaning | Where is the dot? |
|---|---|---|
| positive | the line predicted **too low** | **above** the line |
| negative | the line predicted **too high** | **below** the line |
| zero | exactly right | **on** the line |

A residual is measured **straight up or down**, because we want to predict y.

### By hand: the friend's line `ŷ = 4x + 10`

| x | 1 | 2 | 3 | 4 | 5 | 5 | 6 | 7 | 8 | 9 | sum |
|---|---|---|---|---|---|---|---|---|---|---|---|
| y | 20 | 19 | 23 | 28 | 33 | 27 | 34 | 35 | 37 | 44 | |
| ŷ | 14 | 18 | 22 | 26 | 30 | 30 | 34 | 38 | 42 | 46 | |
| e = y − ŷ | 6 | 1 | 1 | 2 | 3 | −3 | 0 | −3 | −5 | −2 | **0** |
| e² | 36 | 1 | 1 | 4 | 9 | 9 | 0 | 9 | 25 | 4 | **98** |

At short distances the residuals are **positive** (line too low). At long distances they are mostly **negative**
(line too high). So this line is **too steep**. Residuals show **how** a line is wrong.

The two orders at 5 km took 33 and 27 minutes. A line gives both the **same** prediction. No line can be right
for both, because other things (traffic, a busy kitchen) also change the time.

**Residual or error?** In statistics, the **error** is the unknown noise around the true line, which we never see.
The **residual** is what we can calculate: the distance to **our fitted** line. In daily ML talk, people often say
"error" for both. Day 1 used the same sign, `y − ŷ`.

**Quick check 3:** The actual value is 40 and the prediction is 46. What is the residual? Too high or too low?

**Interview answer:**
> "A residual is the actual value minus the predicted value. A positive residual means the model predicted too low. The pattern of the residuals shows where the model is wrong."

---

## 4. Which line is best? Why squared errors?

We need **one number** for a whole line. Three ideas: add the residuals (`Σe`), add their sizes (`Σ|e|`), or add
their squares. The last one is **SSE**, the **sum of squared errors** (also called **RSS**, Day 12).

The code tries seven lines. Then it asks a library tool for a line with the smallest possible `Σ|e|`.

```python
import numpy as np
from sklearn.linear_model import QuantileRegressor

x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

print(" w   b   sum e   sum |e|   SSE")
for w, b in [(0, 30), (1, 25), (5, 5), (4, 10), (2, 20), (3, 16), (3, 15)]:
    e = y - (w * x + b)
    print(f"{w:>2}{b:>4}{e.sum():>8}{np.abs(e).sum():>10}{(e ** 2).sum():>6}")

# quantile=0.5 with alpha=0 means: make the total absolute error as small as possible
tool = QuantileRegressor(quantile=0.5, alpha=0, solver="highs").fit(x.reshape(-1, 1), y)
total = np.abs(y - tool.predict(x.reshape(-1, 1))).sum()
print(f"smallest sum |e|: w = {tool.coef_[0]:.3f}, b = {tool.intercept_:.3f}, total = {total:.1f}")
```
```output
 w   b   sum e   sum |e|   SSE
 0  30       0        66   578
 1  25       0        46   278
 5   5       0        46   278
 4  10       0        26    98
 2  20       0        26    98
 3  16     -10        18    48
 3  15       0        18    38
smallest sum |e|: w = 2.667, b = 17.333, total = 18.0
```

| What you see | Why it matters |
|---|---|
| **`Σe` cannot choose.** Six very different lines have a sum of **0**, even a flat one | plus and minus cancel. `Σe = 0` for **every** line through the point (x̄, ȳ) = (5, 30) |
| **`Σ\|e\|` can tie.** `3x + 15`, `3x + 16` and the tool's line **all** score 18 | with absolute error there can be **many** best lines (like the median on Day 1) |
| **SSE picks one winner:** `3x + 15`, with **38** | section 5 proves that **no other line** goes lower |

### Why do we square the residuals?

| Reason | In plain words |
|---|---|
| no cancelling | a square is never negative |
| big misses count more | one miss of 10 gives 100. Ten misses of 1 give only 10 |
| one winner, with a formula | if the x values are not all the same, exactly **one** line has the lowest SSE |
| smooth | SSE changes smoothly with w and b, so calculus works well on it (Days 5 and 6) |
| a statistics reason | **if** the truth is a straight line plus noise, and the noise is independent, normal (bell shape) and equally spread everywhere, the least-squares line is the **most likely** line (the **maximum likelihood** line). Day 8 teaches these conditions |

"It removes the minus signs" is **not** enough: the absolute value does that too.
This method is called **ordinary least squares (OLS)**: choose the `w` and `b` with the smallest SSE.

**When squaring is a bad choice:** one very big residual gets a very big weight. With extreme values or typing
mistakes, one row can pull the whole line (section 11). Check that row first. Absolute error, or a mix called
**Huber loss** (shelf, Day 135), is affected less.

**Quick check 4:** Line A has residuals 3 and −3. Line B has residuals 6 and 0. Compare their `Σ|e|` and SSE.

**Interview answer:**
> "We square the residuals so that signs do not cancel and large misses are punished more. The squared loss is smooth and has a direct solution. If the noise is normal, independent and equally spread, it also gives the maximum likelihood line. The price is that it is sensitive to outliers."

---

## 5. The closed form formula

**Definition:** A **closed form** solution is a formula that gives the answer **directly**, with no searching.

```text
        Σ (xᵢ − x̄)(yᵢ − ȳ)
w  =  ───────────────────────          b  =  ȳ − w × x̄
          Σ (xᵢ − x̄)²
```

You know both parts from Day 3, before dividing by n − 1: the top says how x and y **move together**
(covariance), and the bottom says how much x **spreads** (variance).

### By hand: the 10 orders
**Step 1: the means.** x̄ = 50 ÷ 10 = **5**. ȳ = 300 ÷ 10 = **30**.

**Step 2: for each row,** subtract the means, then multiply, and square.

| x − 5 | −4 | −3 | −2 | −1 | 0 | 0 | 1 | 2 | 3 | 4 | sum |
|---|---|---|---|---|---|---|---|---|---|---|---|
| y − 30 | −10 | −11 | −7 | −2 | 3 | −3 | 4 | 5 | 7 | 14 | |
| (x − 5)(y − 30) | 40 | 33 | 14 | 2 | 0 | 0 | 4 | 10 | 21 | 56 | **180** |
| (x − 5)² | 16 | 9 | 4 | 1 | 0 | 0 | 1 | 4 | 9 | 16 | **60** |

**Step 3:** w = 180 ÷ 60 = **3**. **Step 4:** b = 30 − 3 × 5 = **15**.
So the line is `ŷ = 3x + 15`, and for 7 km it predicts **36 minutes**.

**Step 5: its residuals.**

| ŷ = 3x + 15 | 18 | 21 | 24 | 27 | 30 | 30 | 33 | 36 | 39 | 42 | sum |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e = y − ŷ | 2 | −2 | −1 | 1 | 3 | −3 | 1 | −1 | −2 | 2 | **0** |
| e² | 4 | 4 | 1 | 1 | 9 | 9 | 1 | 1 | 4 | 4 | **38** |

![The friend's guessed line and the best line, with residuals](plots/delivery_lines.png)

### Why does the formula give the smallest SSE? (no calculus)
**The best `b`.** Fix any slope `w`. Now we need one number `b`, close to the values `y − w·x`. Day 1 proved that
the **mean** has the smallest squared error. So `best b = mean of (y − w·x) = ȳ − w·x̄`. This also means that
the best line passes through **(x̄, ȳ)**.

**The best `w`.** Use short names: `Sxx = Σ(x − x̄)²`, `Syy = Σ(y − ȳ)²`, `Sxy = Σ(x − x̄)(y − ȳ)`.
With the best `b`, each residual is `(y − ȳ) − w·(x − x̄)`. Square it, add all rows, and rewrite:

```text
SSE(w) = Syy − 2·w·Sxy + w²·Sxx
       = Sxx × (w − Sxy ÷ Sxx)²  +  Syy − Sxy² ÷ Sxx
```

The first part is a positive number times a square, so it is never below 0. It is 0 **only** when
`w = Sxy ÷ Sxx`. That is the formula. ∎ (This small box means "the proof is finished".)

With our numbers, `SSE(w) = 60 × (w − 3)² + 38`. At `w = 4` this gives 60 + 38 = **98**: the friend's SSE
(his `b = 10` is the best `b` for `w = 4`).

If **all x values are the same**, then `Sxx = 0` and you cannot divide. Ten orders that all went 5 km cannot
tell you what distance does.

### A link to Day 3
```text
w = r × (std of y ÷ std of x)          smallest SSE = Syy × (1 − r²)
```
So the slope has the **same sign** as r. And when you compare features for the **same target** on the **same
training rows**, a **bigger |r| means a smaller training error**.

**Quick check 5:** For x = 1, 2, 3 and y = 2, 4, 9, calculate `w` and `b` by hand.

**Interview answer:**
> "For one feature, the least-squares slope is the sum of the products of the deviations divided by the sum of the squared x deviations. The intercept is the mean of y minus the slope times the mean of x, so the line passes through the point of means."

---

## 6. From scratch, then with the library

```python
import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

# from scratch
dx, dy = x - x.mean(), y - y.mean()
w = np.sum(dx * dy) / np.sum(dx ** 2)
b = y.mean() - w * x.mean()
r = np.corrcoef(x, y)[0, 1]
print("scratch: w =", w, " b =", b, " SSE =", np.sum((y - (w * x + b)) ** 2))
print("from r:  w =", round(r * y.std() / x.std(), 4), " SSE =", round(np.sum(dy ** 2) * (1 - r ** 2), 4))

# the library
X = x.reshape(-1, 1)                        # a table: 10 rows, 1 column
model = LinearRegression().fit(X, y)        # learns w and b
print("coef_:", model.coef_, " intercept_:", model.intercept_)
print("prediction for 7 km:", model.predict([[7]]))
print("same as scratch:", np.isclose(model.coef_[0], w), np.isclose(model.intercept_, b))

try:
    LinearRegression().fit(x, y)            # wrong: x is a flat list
except ValueError as error:
    print(str(error).splitlines()[0])
```
```output
scratch: w = 3.0  b = 15.0  SSE = 38.0
from r:  w = 3.0  SSE = 38.0
coef_: [3.]  intercept_: 14.999999999999998
prediction for 7 km: [36.]
same as scratch: True True
Expected 2D array, got 1D array instead:
```

| Name | What it is |
|---|---|
| `fit(X, y)` | learns from the rows you give it |
| `predict(X)` | uses the learned line |
| `coef_` | an **array** of slopes, one per feature. Here there is one |
| `intercept_` | the number `b`. The `_` means "learned by `fit`" |

- `intercept_` prints a number **very close** to 15, not exactly 15. Numbers with decimals are stored with tiny
  rounding errors. So "equal to sklearn" means equal **up to a tiny error**, which `np.isclose` tests.
- **The last line is a very common mistake.** sklearn wants `X` as a table, **rows × features**.
  `reshape(-1, 1)` means "one column, and work out the number of rows". In pandas, `df["bmi"]` is flat, but
  `df[["bmi"]]` (two pairs of brackets) is a table.
- sklearn uses a general solver inside, which also works for many features (Day 7). `np.polyfit(x, y, 1)` and
  `scipy.stats.linregress(x, y)` are two other ways to get this line.

**Quick check 6:** Why do we write `x.reshape(-1, 1)` before `fit`?

**Interview answer:**
> "In scikit-learn I call fit on the training features, which must be two-dimensional, and the target. The slope is in coef_ and the intercept is in intercept_. Then I call predict on new rows."

---

## 7. Check your fit: the residual sums

For a least-squares line **with an intercept**, on the **training rows** (the rows used to fit it):

| Fact | Meaning |
|---|---|
| `Σe = 0` | on average, the line is not too high or too low |
| `Σ(x·e) = 0` | the residuals have **no straight-line link** with x any more |

The first fact comes from `b = ȳ − w·x̄`. The second comes from choosing the best `w`. By hand, for `3x + 15`:

```text
Σe    = 2 − 2 − 1 + 1 + 3 − 3 + 1 − 1 − 2 + 2              = 0
Σx·e  = 2 − 4 − 3 + 4 + 15 − 15 + 6 − 7 − 16 + 18          = 0
```

| Read it carefully | Why |
|---|---|
| on a computer, expect a sum **close to** 0 | rounding errors. Test `abs(total) < 1e-8` (that is 0.00000001), not `== 0` |
| it checks your **calculation**, not your model | a flat line `ŷ = ȳ` also has `Σe = 0` |
| on **new** rows it is usually not 0 | the line was not fitted to them |
| without an intercept it is often not 0 | nothing can move the line up or down |

**Quick check 7:** A teammate says: "My residuals add to zero, so my model is very good." What do you answer?

**Interview answer:**
> "With an intercept, least-squares residuals add to zero on the training data by construction. It is a useful check of the fit, but it says nothing about how good the predictions are."

---

## 8. Real data: fit and measure

The diabetes set from Day 1 has 442 patients. The target is a score of disease progression **one year later**.
We use the **same split as Day 1**: 309 training, 66 validation, 67 test rows. The test rows stay **locked** until
the Day 15 checkpoint. We use **one** feature, `bmi` (body mass index). Section 10 explains this choice.
`scaled=False` gives real units. The baseline from Day 1 predicts the **training mean**, 153.10, for everybody.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]      # test rows are not used

x, y = train["bmi"].to_numpy(), train["target"].to_numpy()
dx = x - x.mean()
w = np.sum(dx * (y - y.mean())) / np.sum(dx ** 2)                  # our formula
b = y.mean() - w * x.mean()
model = LinearRegression().fit(train[["bmi"]], train["target"])
print(f"w = {w:.4f}  b = {b:.4f}  (training bmi from {x.min()} to {x.max()})")
print("same as sklearn:", np.isclose(w, model.coef_[0]), np.isclose(b, model.intercept_))

left_train = y - (w * x + b)
left_val = val["target"] - (w * val["bmi"] + b)
print(f"sum of residuals: training {left_train.sum():.1e}, validation {left_val.sum():.2f}")
print()

def rmse(miss):
    return np.sqrt(np.mean(miss ** 2))

print(f"{'model':<15}{'train RMSE':>11}{'val RMSE':>10}{'val MAE':>9}")
for name, on_train, on_val in [("mean baseline", y - y.mean(), val["target"] - y.mean()),
                               ("line on bmi", left_train, left_val)]:
    print(f"{name:<15}{rmse(on_train):>11.2f}{rmse(on_val):>10.2f}{np.abs(on_val).mean():>9.2f}")
```
```output
w = 9.8026  b = -106.6682  (training bmi from 18.0 to 42.2)
same as sklearn: True True
sum of residuals: training 1.0e-12, validation 51.63

model           train RMSE  val RMSE  val MAE
mean baseline        76.52     75.30    65.07
line on bmi          63.63     59.28    48.43
```

![BMI and the progression score, with the fitted line and the mean baseline](plots/diabetes_line.png)

**Read the line**
- **Slope, about 9.80:** patients whose BMI is **1 unit higher** get a predicted score about **9.8 points higher**.
- **Intercept, about −106.67:** the prediction at BMI = 0. Nobody has a BMI of 0, and a negative score makes no
  sense here. This number only **places the line**.
- **It does not say:** "If a patient loses 1 BMI unit, the score will fall by 9.8." The data compares
  **different patients**. It does not show what happens when one patient changes.

**Read the scores**
- The training residual sum is zero except for rounding noise (`e-12` means "move the decimal point 12 places to
  the left"). On validation it is not zero.
- Validation RMSE falls from **75.30** to **59.28**, and MAE from **65.07** to **48.43**. One line with one
  feature is clearly better than the baseline.
- The error is still large for a score that goes from 25 to 346.

**Quick check 8:** Why is the validation residual sum not zero?

**Interview answer:**
> "I compare the model's validation RMSE with a mean baseline learned from training data. I read the slope as a difference between cases, in real units, not as the effect of changing the feature."

---

## 9. Error analysis: the residual plot

**Definition:** A **residual plot** shows the **residuals** on the y-axis and the **predictions** (or a feature)
on the x-axis, with a flat line at 0. The line has already used the straight-line part of x, so what is **left**
shows what the model **missed**.

| What you see | What it may mean | What you could try |
|---|---|---|
| a cloud around 0, no shape, same width | a straight line is a fair shape | look for new features |
| a **curve** (a U or a hill) | the shape is wrong | add a curve term (Day 14) |
| a **funnel** (wider on one side) | the size of the misses changes | transform the target (Day 8) |
| one point **far away** | an outlier or a data mistake | check the row (Day 9) |
| a trend against a column you **did not use** | that column has information the model misses | add it (Day 7) |

![Three shapes of residual plot: a random cloud, a curve and a funnel](plots/residual_shapes.png)

The first picture is **made up** to show a healthy shape. The other two are real data from
[dataset practice](dataset_practice.md).

The code does two things. First it shows the **worst validation rows**, with `s5`, a blood test value. (The
scikit-learn description says `s5` is **possibly** the log of the level of triglycerides, a type of blood fat.)
Then it **tests an idea** on all training rows.

```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[order[:309]].copy(), data.iloc[order[309:375]].copy()
model = LinearRegression().fit(train[["bmi"]], train["target"])
for part in (train, val):
    part["predicted"] = model.predict(part[["bmi"]])
    part["residual"] = part["target"] - part["predicted"]

worst = val.sort_values("residual", key=abs, ascending=False).head(8)
print(worst[["bmi", "s5", "target", "predicted", "residual"]].round(2).to_string())
share = (worst["residual"] ** 2).sum() / (val["residual"] ** 2).sum()
print("share of the squared error in these 8 rows:", round(share, 2))
print("typical s5 (training median):", round(train["s5"].median(), 2))
print()

by_s5 = pd.qcut(train["s5"], 3, labels=["low s5", "middle s5", "high s5"])
print(train.groupby(by_s5, observed=True)["residual"].agg(["count", "mean"]).round(2))
by_pred = pd.qcut(train["predicted"], 3, labels=["low prediction", "middle", "high prediction"])
print(train.groupby(by_pred, observed=True)["residual"].agg(["count", "std"]).round(2))
```
```output
      bmi    s5  target  predicted  residual
78   21.0  5.11   252.0      99.19    152.81
117  24.4  5.51   281.0     132.51    148.49
218  20.3  4.72   214.0      92.32    121.68
123  29.6  4.81    84.0     183.49    -99.49
111  26.8  4.38    59.0     156.04    -97.04
407  35.0  4.11   140.0     236.42    -96.42
378  26.6  4.89   245.0     154.08     90.92
365  22.8  4.98   206.0     116.83     89.17
share of the squared error in these 8 rows: 0.45
typical s5 (training median): 4.58

           count   mean
s5
low s5       104 -27.03
middle s5    102   1.02
high s5      103  26.28
                 count    std
predicted
low prediction     103  50.58
middle             106  68.35
high prediction    100  70.91
```

**The worst rows** (the first column is the row number in the data)
- **8 of 66 patients** carry **45%** of the squared error.
- Rows 78, 117 and 218 have a **low or middle BMI**, so the line predicts a low score. Their true score is high,
  and their `s5` is **above** the typical value. Rows 111 and 407 were predicted much **too high**, and their `s5`
  is **below** it. So here is an idea: a high `s5` goes with "predicted too low".
- Row 123 does **not** fit: its `s5` is above typical, but it was predicted far too high.

**The test of the idea.** Eight rows give only a hypothesis, so we cut all 309 training rows into three equal
groups by `s5`.

![Residuals of the BMI line, against the prediction and against s5](plots/diabetes_residuals.png)

- The mean residual goes from **−27.03** (low `s5`) to **+26.28** (high `s5`). So `s5` holds information that the
  line **does not use**. The next step is to use **both** features (Day 7).
- The spread of the residuals is smaller for low predictions (about 51) than for the other two groups (about 68
  and 71). Day 8 teaches how to judge if the spread is equal.
- A mean residual of zero over all rows can **hide** groups whose mean is far from zero.

**Quick check 9:** A residual plot shows a clear U shape. What does that tell you?

**Interview answer:**
> "I plot the residuals against the predictions and against features. A good plot looks like random noise around zero. A curve means the shape is wrong, a funnel means the spread changes, and a trend against an unused feature means the model is missing information."

---

## 10. The improve ladder: baseline, then the best single feature

V1 gives everyone the training mean (Day 1). V2 is a straight line on the **one best** feature.
We write the choosing rule **before** we look at validation scores:

> Choose the feature with the largest **|r|** with the target, calculated on **training rows only**.

Why |r|? The smallest SSE is `Syy × (1 − r²)` (section 5). Divide by n and take the square root:

```text
training RMSE of a line = (std of y, dividing by n) × √(1 − r²)
```

So the largest |r| always gives the smallest **training** RMSE. Check all ten features:

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]

r = train.corr()["target"].drop("target").sort_values(key=abs, ascending=False)
std_y = train["target"].std(ddof=0)

print(f"{'feature':<8}{'r':>7}{'train RMSE':>12}{'from r':>9}{'val RMSE':>10}{'val MAE':>9}")
for name, value in r.items():
    model = LinearRegression().fit(train[[name]], train["target"])
    miss_train = train["target"] - model.predict(train[[name]])
    miss_val = val["target"] - model.predict(val[[name]])
    print(f"{name:<8}{value:>7.3f}{np.sqrt(np.mean(miss_train ** 2)):>12.2f}"
          f"{std_y * np.sqrt(1 - value ** 2):>9.2f}"
          f"{np.sqrt(np.mean(miss_val ** 2)):>10.2f}{np.abs(miss_val).mean():>9.2f}")
```
```output
feature       r  train RMSE   from r  val RMSE  val MAE
bmi       0.555       63.63    63.63     59.28    48.43
s5        0.534       64.69    64.69     59.12    49.76
bp        0.432       69.03    69.03     66.50    55.68
s4        0.414       69.65    69.65     66.79    54.99
s6        0.381       70.74    70.74     69.37    59.05
s3       -0.372       71.02    71.02     67.06    58.26
s1        0.189       75.14    75.14     73.22    62.64
s2        0.161       75.53    75.53     74.34    63.78
age       0.158       75.56    75.56     72.10    62.62
sex       0.068       76.35    76.35     75.61    64.48
```

**Read the table honestly**
- "train RMSE" and "from r" are **equal**. The maths holds on real data.
- By our rule, V2 uses **bmi** (r = 0.555).
- On validation, **`s5` has a slightly smaller RMSE** (59.12 against 59.28). But on MAE, **bmi is better**
  (48.43 against 49.76).
- `sex` has a validation RMSE of 75.61, a little **worse than the baseline** (75.30). A line is not always better
  than the mean on new rows. (`sex` is a category stored as 1 or 2, so its "line" only gives two group means.)

### Is the 0.17 difference real, or luck?
Take the 375 rows that are **not** in the test set. Cut them into 309 and 66 again, with 200 different seeds.

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(len(data))
not_test = data.iloc[order[:375]]                    # the 67 test rows are left out

differences, bmi_has_bigger_r = [], 0
for seed in range(200):
    mix = np.random.default_rng(seed).permutation(len(not_test))
    part, check = not_test.iloc[mix[:309]], not_test.iloc[mix[309:]]
    score = {}
    for name in ["bmi", "s5"]:
        w, b = np.polyfit(part[name], part["target"], 1)
        score[name] = np.sqrt(np.mean((check["target"] - (w * check[name] + b)) ** 2))
    differences.append(score["s5"] - score["bmi"])
    bmi_has_bigger_r += abs(part["bmi"].corr(part["target"])) > abs(part["s5"].corr(part["target"]))

differences = np.array(differences)
print("splits where s5 has the smaller RMSE:", (differences < 0).sum(), "of 200")
print("RMSE of s5 minus RMSE of bmi: from", round(differences.min(), 2), "to", round(differences.max(), 2))
print("splits where the training r picks bmi:", bmi_has_bigger_r, "of 200")
```
```output
splits where s5 has the smaller RMSE: 92 of 200
RMSE of s5 minus RMSE of bmi: from -10.34 to 17.03
splits where the training r picks bmi: 156 of 200
```

- `s5` wins **92** splits and `bmi` wins the other 108. The difference moves from about −10 to +17 points.
  So 0.17 tells us **nothing**. Alone, these two features are about equally good. Even the choice by r changes.
- We **keep bmi**: our rule chose it before we saw the validation scores. Do not move your rule after you see a
  tiny difference. (Day 40 teaches cross-validation, a better way to use many splits.)

| Version | Model | Validation RMSE | Validation MAE | What changed |
|---|---|---|---|---|
| V1 | training mean | 75.30 | 65.07 | the baseline |
| V2 | line on `bmi` | **59.28** | **48.43** | RMSE is 16.02 lower |
| later | many features (Day 7) | | | the `s5` pattern says there is more to gain |

**Quick check 10:** Why did we not switch from `bmi` to `s5`?

**Interview answer:**
> "For a one-feature model I choose the feature with the largest absolute correlation on the training data, which also gives the smallest training RMSE. I check it on validation data, and I don't treat a tiny difference on a small validation set as real."

---

## 11. When a straight line misleads

The code adds **one** extra point to the 10 orders and fits the line again.

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5, 5, 6, 7, 8, 9])
y = np.array([20, 19, 23, 28, 33, 27, 34, 35, 37, 44])

for new_x, new_y in [(20, 20), (20, 75), (5, 70)]:
    w, b = np.polyfit(np.append(x, new_x), np.append(y, new_y), 1)
    print(f"add ({new_x}, {new_y}):  w = {w:.3f}  b = {b:.3f}")
```
```output
add (20, 20):  w = 0.165  b = 28.041
add (20, 75):  w = 3.000  b = 15.000
add (5, 70):  w = 3.000  b = 18.636
```

| Extra point | What happens to `3x + 15` | Why |
|---|---|---|
| (20, 20) | the slope falls from 3 to 0.165 | far from x̄ **and** far from the line: it **turns** the line |
| (20, 75) | nothing changes | far from x̄, but exactly on the line |
| (5, 70) | only `b` changes | it is at x̄, so it can only **lift** the line |

A point whose x is far from x̄ has **high leverage**: it **can** move the slope a lot. Plot first. Check whether a
strange point is a mistake. Do not delete it only to get a nicer line.

| Other trap | Example | See dataset practice |
|---|---|---|
| **curve** | car weight and fuel use bend | lesson 5 |
| **extrapolation** (predicting outside the training x values) | a penguin line predicts a **negative** body mass at flipper length 0 | lesson 1 |
| **mixed groups** | one slope for all penguins is negative, but positive inside each species | lesson 7 |
| **x and y swapped** | the line "x from y" is **not** the first line turned around | lesson 8 |

A model does **not** warn you when you extrapolate. It returns a number for any x.

**Quick check 11:** A line was trained on flipper lengths of 172 to 231 mm. Why not trust its prediction for 50 mm?

**Interview answer:**
> "A straight line can mislead when the relationship is curved, when a high-leverage point controls the slope, when groups are mixed, or when I extrapolate. So I always plot the data and the residuals."

---

## 12. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `np.mean`, `np.sum` | the formula from scratch | learning, and tests | |
| `LinearRegression` | least-squares linear model | project code, same `fit` / `predict` style as other sklearn models | `X` must be 2D. Fit on training rows only |
| `coef_`, `intercept_` | the learned `w` and `b` | explaining the model | a slope's size depends on the unit |
| `model.score(X, y)` | returns **R²** (Day 12) | later | it is **not** accuracy |
| `np.polyfit(x, y, 1)` | a quick line | one feature, quick checks and plots | returns the slope **first** |
| `scipy.stats.linregress` | slope, intercept and r | quick one-feature statistics | one feature only |
| pandas `df[["bmi"]]` | a table with column names | giving sklearn its `X` | `df["bmi"]` is flat |
| `plt.scatter`, `ax.axhline(0)` | scatter and residual plots | before and after fitting | many dots overlap: use `alpha` |
| `statsmodels` | standard errors and p-values | judging coefficients (Day 8) | |

---

## 13. The workflow and the day summary

```text
1. Plot x against y. Does a straight band fit?
2. Split first. Fit w and b on the training rows only.
3. Code check: do the training residuals add to about 0?
4. Measure RMSE and MAE on validation. Compare with the mean baseline.
5. Plot the residuals. Look at the worst rows and at groups.
6. Report w and b with their units. Do not claim a cause.
```

| Idea | One line |
|---|---|
| Model | `ŷ = w·x + b` |
| Slope, intercept | change in the prediction per unit of x; prediction at x = 0 |
| Residual | actual − predicted |
| Why squares | no cancelling, big misses count more, smooth, one winner |
| Closed form | `w = Sxy ÷ Sxx`, `b = ȳ − w·x̄` |
| Residual sums | `Σe = 0` on training rows, with an intercept |
| Link to r | `w = r × std y ÷ std x`; larger \|r\| gives smaller training RMSE |
| Residual plot | shows what the line missed |
| Real result | validation RMSE: baseline 75.30, line on `bmi` 59.28 |

**Done when:** your own `w` and `b` equal sklearn's (`np.isclose` says `True`) on the 10 orders and on `bmi`,
all your tests pass, and you can explain every line of this table aloud.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
Day 5 shows how a **cost function** scores any line, and how **derivatives** find the way down.
