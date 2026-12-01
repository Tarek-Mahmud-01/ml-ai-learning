# Day 11 — Scaling and transformation: should every feature speak in the same voice?

[← Day page](README.md)

On Day 10 you turned words into numbers. Today you change **numbers**, so that a model can use them well.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

---

## 1. The idea

**A story.** You want the house that is **most like** your house. Your house has 3 bedrooms and a 5,000 square foot lot.

| House | Bedrooms | Lot (square feet) |
|---|---|---|
| yours | 3 | 5,000 |
| A | 3 | 5,300 |
| B | 8 | 5,100 |

Some models measure "how alike" with a **distance** (the length of a difference, Day 7):

```text
distance = √( (difference in bedrooms)² + (difference in lot)² )

to A: √(0² + 300²) = 300
to B: √(5² + 100²) = √10025 = 100.1      → B looks "nearest"
```

House B has **8 bedrooms**, but it wins. The lot has big numbers, so it **decides almost alone**. Now suppose bedrooms usually go from 1 to 9, and lots from 1,000 to 11,000. We divide each difference by that width (8 and 10,000):

```text
to A: √(0² + (300 / 10000)²)       = 0.030      → A is nearest
to B: √((5 / 8)² + (100 / 10000)²) = 0.625
```

**Definitions:**
- **Scaling** shifts and divides a column. The numbers change, but the **shape** of their histogram stays the same.
- **Transformation** (such as a logarithm) changes the **shape** too.

| Step | What it means | When | Who | How |
|---|---|---|---|---|
| **Fit** | learn a few numbers, such as the mean | before training | your code | from **training rows only** |
| **Transform** | apply the same formula with those numbers | training, validation, test, live | your code | never learn them again on new rows |

**Quick check:** One feature is in metres (1 to 2) and one is in grams (1,000 to 100,000). Which one will decide the distance?

**Interview answer:**
> "Scaling puts numeric features on comparable ranges, so that a feature does not dominate only because of its units. I learn the scaling numbers from the training data only."

---

## 2. Four linear scalers

We use one tiny column of **practice numbers**, with one far value:

```text
x = 2, 4, 6, 8, 30
min = 2    max = 30    mean = 50 / 5 = 10    median = 6
Q1 = 4     Q3 = 8      IQR = 4   (Day 2)
largest size max|x| = 30
```

### Min-Max scaling
**Definition:** put the smallest training value at 0 and the largest at 1.

```text
x' = (x − min) / (max − min)
```
`x'` (say "x prime") is the new value. For x = 8: `(8 − 2) / 28 = 0.214`.

### Standardization (Z-score)
**Definition:** make the training mean 0 and the training standard deviation 1.

```text
x' = (x − μ) / σ
```
`μ` (mu) is the mean and `σ` (sigma) is the standard deviation. The squared distances from 10 are `64, 36, 16, 4, 400`. Their sum is 520. sklearn divides by **n**: `σ = √(520 / 5) = 10.198`. For x = 8: `(8 − 10) / 10.198 = −0.196`.

> **Trap:** `pandas` `.std()` divides by **n − 1** and gives 11.40. sklearn's `StandardScaler` divides by **n**. Both are correct formulas, but the results differ.

### Robust scaling
**Definition:** use the **median** and the **IQR**, which a few extreme values hardly move.

```text
x' = (x − median) / IQR
```
For x = 8: `(8 − 6) / 4 = 0.5`.

### Max-Abs scaling
**Definition:** divide by the largest **size** in the column. `|x|` means the size of x without its sign.

```text
x' = x / max|x|
```
Zero stays zero. With negative values the result is between −1 and 1.

### All four on the same column

| x | min-max | standard | robust | max-abs |
|---|---|---|---|---|
| 2 | 0.000 | −0.784 | −1.0 | 0.067 |
| 4 | 0.071 | −0.588 | −0.5 | 0.133 |
| 6 | 0.143 | −0.392 | 0.0 | 0.200 |
| 8 | 0.214 | −0.196 | 0.5 | 0.267 |
| 30 | 1.000 | 1.961 | 6.0 | 1.000 |
| **new 40** | **1.357** | 2.942 | 8.5 | 1.333 |

A new value of 40 gives 1.357 with min-max. **New data can fall outside 0 to 1.** That is normal when you fit on training rows only.

```python
import numpy as np
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

train = np.array([2.0, 4, 6, 8, 30])
new = np.array([8.0, 40])

q1, median, q3 = np.percentile(train, [25, 50, 75])
scratch = {
    "min-max": (new - train.min()) / (train.max() - train.min()),
    "standard": (new - train.mean()) / train.std(),           # NumPy std divides by n
    "robust": (new - median) / (q3 - q1),
    "max-abs": new / np.abs(train).max(),
}
library = {"min-max": MinMaxScaler(), "standard": StandardScaler(),
           "robust": RobustScaler(), "max-abs": MaxAbsScaler()}

for name, mine in scratch.items():
    theirs = library[name].fit(train.reshape(-1, 1)).transform(new.reshape(-1, 1)).ravel()
    print(f"{name:<9} 8 and 40 become {mine.round(3).tolist()}   same as sklearn: {np.allclose(mine, theirs)}")
```
```output
min-max   8 and 40 become [0.214, 1.357]   same as sklearn: True
standard  8 and 40 become [-0.196, 2.942]   same as sklearn: True
robust    8 and 40 become [0.5, 8.5]   same as sklearn: True
max-abs   8 and 40 become [0.267, 1.333]   same as sklearn: True
```

| Scaler | Good when | Be careful |
|---|---|---|
| Min-Max | you need a fixed range for training data | **one** extreme value squeezes all the others near 0 |
| Standard | a common first choice | the mean and std move with extreme values |
| Robust | there are extreme values | the extreme values **stay extreme**; if IQR = 0 you cannot divide by it (sklearn then divides by 1) |
| Max-Abs | **sparse** data (mostly zeros, like a Day 10 one-hot table), where zeros must stay zero | extreme values still matter; it does not centre the data |

None of these four **removes** an outlier, and none makes data bell-shaped.

**Quick check:** For x = 2, 4, 6, 8, 30, what does robust scaling give for x = 10?

**Interview answer:**
> "Min-max maps the training range to 0 and 1. Standardization gives mean 0 and standard deviation 1. Robust scaling uses the median and IQR, so it is less affected by outliers. None of them changes the shape of the distribution."

---

## 3. The log transform

**A story.** Incomes of 1,000, 10,000 and 100,000 differ by "ten times" at each step. On a normal axis, the last step looks much bigger.

**Definition:** the **logarithm** answers "to what power must I raise a base to get x?". The **natural log** `ln` uses the base e ≈ 2.718. For features we often use:

```text
x' = ln(1 + x)          (NumPy: np.log1p(x))
```

The `+ 1` lets us use **zero**, because `ln(0)` does not exist and `ln(1) = 0`.

### By hand

| x | 1 + x | ln(1 + x) | step from the row above |
|---|---|---|---|
| 0 | 1 | 0.000 | |
| 9 | 10 | 2.303 | 2.303 |
| 99 | 100 | 4.605 | 2.303 |
| 999 | 1000 | 6.908 | 2.303 |

Each time `1 + x` is **10 times** bigger, the result grows by the **same** amount. Big values are pulled together. The order does not change.

### Skew before and after, on real data
**Data:** California housing, from the 1990 US census. One row is a small area (a **block group**). We look at the **training rows**. `MedInc` is the median income of the area, in units of 10,000 dollars. `Population` is the number of people in it. **Skewness** (Day 2) is about 0 for a symmetric shape and positive for a long right tail.

```python
import numpy as np
import pandas as pd

data = pd.read_csv("datasets/california_housing.csv")
train = data.iloc[np.random.default_rng(42).permutation(len(data))[:14448]]

for col in ["MedInc", "Population", "AveOccup", "HouseAge"]:
    x = train[col]
    print(f"{col:<11} median {x.median():>8.2f}  max {x.max():>9.2f}  skew {x.skew():>6.2f}"
          f"  after log1p {np.log1p(x).skew():>6.2f}")
```
```output
MedInc      median     3.54  max     15.00  skew   1.67  after log1p   0.23
Population  median  1170.00  max  35682.00  skew   5.50  after log1p  -1.03
AveOccup    median     2.83  max   1243.33  skew  81.95  after log1p   4.76
HouseAge    median    29.00  max     52.00  skew   0.05  after log1p  -1.15
```

![Population of the training areas, before and after log1p](plots/skew_log.png)

- `MedInc` goes from skew 1.67 to 0.23. This is a good change.
- `Population` goes from 5.50 to **−1.03**. The long right tail is gone, but now there is a tail on the **left**.
- `AveOccup` (average people per home) goes from 81.95 to 4.76. It is better, but still skewed.
- `HouseAge` was already symmetric (0.05). The log made it **worse** (−1.15). Do not log a column without a reason.

| Use a log when | Do not use `log1p` when |
|---|---|
| the column is positive or zero with a long right tail | there are values of −1 or lower (it is not defined) |
| "10 % more" matters more than "10 more" | the column is already symmetric, or has a left tail |

For values between −1 and 0, `log1p` gives a result, but it stretches them strongly near −1. For a column with negative values, consider Yeo-Johnson (next section).

**Why can a log help a model?** The rare huge values stop dominating. A linear relation can also become clearer. It is **not** a rule that features must be normal. Linear regression does not require that (Day 8 is about the residuals).

**Quick check:** What is ln(1 + 0)?

**Interview answer:**
> "A log transform compresses a long right tail, so extreme values have less influence. I use log1p when zeros exist. It needs values above minus one, and I check on validation data that it helps."

---

## 4. Power and quantile transforms

### Power transform: let the data choose the shape
**Definition:** a **power transform** raises values to a power `λ` (lambda). The library chooses `λ` on training rows, to make the column as close to a bell shape as it can.

```text
Box-Cox (only x > 0):          x' = (x^λ − 1) / λ            if λ ≠ 0,   ln(x) if λ = 0
Yeo-Johnson, for x ≥ 0:        x' = ((x + 1)^λ − 1) / λ      if λ ≠ 0,   ln(x + 1) if λ = 0
```

Yeo-Johnson has a second pair of formulas for negative x, so it accepts **any** number.
**By hand**, with λ = 0.5: Box-Cox of 4 is `(√4 − 1) / 0.5 = 2`. Yeo-Johnson of 3 is `(√4 − 1) / 0.5 = 2`.

### Quantile transform: use the position
**Definition:** a **quantile transform** replaces each value by its **position** in the training data, from 0 to 1. It can then map the positions to a bell shape.

```text
values:    1     2     3     4    100
position:  0   0.25  0.50  0.75   1.0
```

The huge gap between 4 and 100 **disappears**. Only the order and the position remain.

```python
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import PowerTransformer, QuantileTransformer

print("Box-Cox of 4:     ", stats.boxcox(np.array([4.0]), lmbda=0.5).tolist())
print("Yeo-Johnson of 3: ", stats.yeojohnson(np.array([3.0]), lmbda=0.5).tolist())
five = np.array([[1.0], [2], [3], [4], [100]])
print("positions:        ", QuantileTransformer(n_quantiles=5).fit_transform(five).ravel().tolist())

data = pd.read_csv("datasets/california_housing.csv")
train = data.iloc[np.random.default_rng(42).permutation(len(data))[:14448]]
cols = ["MedInc", "Population", "AveOccup"]

power = PowerTransformer(method="yeo-johnson").fit(train[cols])      # also standardises
quantile = QuantileTransformer(output_distribution="normal", subsample=None).fit(train[cols])
table = pd.DataFrame({"lambda": power.lambdas_,
                      "skew raw": train[cols].skew().to_numpy(),
                      "skew power": pd.DataFrame(power.transform(train[cols])).skew().to_numpy(),
                      "skew quantile": pd.DataFrame(quantile.transform(train[cols])).skew().to_numpy()},
                     index=cols)
print((table.round(2) + 0).to_string())
```
```output
Box-Cox of 4:      [2.0]
Yeo-Johnson of 3:  [2.0]
positions:         [0.0, 0.25, 0.5, 0.75, 1.0]
            lambda  skew raw  skew power  skew quantile
MedInc       -0.20      1.67        0.00            0.2
Population    0.23      5.50        0.11            0.0
AveOccup     -0.94     81.95       -0.12            0.0
```

![One column after six different changes](plots/shapes.png)

Look at the picture. Min-max, standard and robust give the **same shape** with other numbers on the axis. Log and quantile **change the shape**.

| Tool | Good when | Be careful |
|---|---|---|
| Box-Cox | positive data with skew | fails on zero or negative values |
| Yeo-Johnson | skew with zeros or negatives | the new values are hard to explain |
| Quantile | very strange shapes and extreme values | it can **destroy real distances**; it needs enough rows; new values beyond the training range are cut to the ends |

**Quick check:** In the five numbers, what position does 3 get? What would 100 get if it were 1,000,000?

**Interview answer:**
> "A power transform such as Box-Cox or Yeo-Johnson learns an exponent that makes a feature more normal. Box-Cox needs positive values. A quantile transform maps values to their ranks, which handles outliers strongly but changes the distances."

---

## 5. Binning: from a number to a group

**A story.** A form asks for your age group: "18 to 29, 30 to 44, ...". Your exact age is gone.

**Definition:** **Binning** (discretization) cuts a numeric column into intervals called **bins**.

| Kind | How the edges are chosen |
|---|---|
| **Equal width** | every bin covers the same distance: `width = (max − min) / number of bins` |
| **Equal frequency** | every bin holds about the same **number of rows** (edges are quantiles) |
| **Custom** | **you** choose the edges from knowledge of the field |
| k-means binning | a clustering method (Part 4) finds groups of nearby values |

### By hand: 2 bins
Practice values: `1, 2, 3, 4, 5, 21`.

```text
equal width:     width = (21 − 1) / 2 = 10 → edges 1, 11, 21 → counts 5 and 1
equal frequency: the middle value (median) = 3.5 → edges 1, 3.5, 21 → counts 3 and 3
```

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

data = pd.read_csv("datasets/california_housing.csv")
train = data.iloc[np.random.default_rng(42).permutation(len(data))[:14448]]
x = train[["MedInc"]]

for strategy in ["uniform", "quantile"]:
    extra = {"quantile_method": "linear"} if strategy == "quantile" else {}
    binner = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy=strategy, subsample=None, **extra)
    codes = binner.fit_transform(x)[:, 0].astype(int)
    q = np.linspace(0, 1, 6)
    mine = np.linspace(x.MedInc.min(), x.MedInc.max(), 6) if strategy == "uniform" else np.quantile(x.MedInc, q)
    print(f"{strategy:<9} edges {binner.bin_edges_[0].round(2).tolist()}  counts {np.bincount(codes).tolist()}"
          f"  scratch edges same: {np.allclose(mine, binner.bin_edges_[0])}")

custom = pd.cut(x.MedInc, [0, 2.5, 4.5, 7, np.inf], labels=["low", "middle", "upper", "high"])
print("custom counts:", custom.value_counts(sort=False).to_dict())
```
```output
uniform   edges [0.5, 3.4, 6.3, 9.2, 12.1, 15.0]  counts [6748, 6391, 1032, 197, 80]  scratch edges same: True
quantile  edges [0.5, 2.36, 3.14, 3.98, 5.11, 15.0]  counts [2889, 2888, 2892, 2889, 2890]  scratch edges same: True
custom counts: {'low': 3352, 'middle': 6902, 'upper': 3362, 'high': 832}
```

Equal-width bins give very unequal groups here: only 80 areas in the last bin. Equal-frequency bins are balanced, but their widths differ a lot.

- In scikit-learn 1.8, set `quantile_method` yourself for quantile bins. Otherwise you get a warning that the default will change.
- sklearn's `encode="onehot"` gives one 0/1 column per bin. Then a linear model can learn a **different level for each bin**.

| Binning is useful when | It is a bad idea when |
|---|---|
| a business rule works with groups | you throw away detail that the model could use |
| a linear model must follow a step-like pattern | you pick edges by looking at **test** results, or after very many tries on validation |
| you want to explain groups to people | the method already finds cuts itself (trees) |

**Quick check:** Values go from 0 to 100 and you want 4 equal-width bins. What are the edges?

**Interview answer:**
> "Binning turns a numeric feature into intervals. Equal width is simple but can give almost empty bins. Equal frequency balances the counts. It loses information, so I use it only when it helps the model or the explanation."

---

## 6. Fit on training data only

**Why?** A scaler's numbers (mean, min, median and so on) are **learned**. If you learn them from all rows, information about validation and test rows enters training. That is **data leakage** (Day 1).

```text
WRONG:  scaler.fit(rows you will also score on)
RIGHT:  split → scaler.fit(train) → scaler.transform(train), transform(validation), transform(test)
```

How much does this leak change the score? It **depends on the data**. We measure it, with the KNN model of section 8:

```python
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/california_housing.csv")
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:14448]], data.iloc[rows[14448:17544]]
X = lambda part: part.drop(columns="MedHouseVal")
both = data.iloc[rows[:17544]]                      # training + validation; test stays untouched

for name, fitted_on in [("fit on training rows (right)", X(train)), ("fit on train + validation (wrong)", X(both))]:
    scaler = StandardScaler().fit(fitted_on)
    model = KNeighborsRegressor(10).fit(scaler.transform(X(train)), train.MedHouseVal)
    error = val.MedHouseVal - model.predict(scaler.transform(X(val)))
    print(f"{name:<35} validation RMSE {np.sqrt(np.mean(error ** 2)):.4f}")
```
```output
fit on training rows (right)        validation RMSE 0.6345
fit on train + validation (wrong)   validation RMSE 0.6318
```

Here the wrong way looks a little **better** (0.6318 against 0.6345). The gap is small on this large table. But the better number is **not honest**. With little data or with drifting data the gap can be much bigger. The rule does not depend on the size of the gap.

A scikit-learn **pipeline** (`make_pipeline(scaler, model)`) does this correctly: `fit` learns on the training rows only, and `predict` only transforms. Day 15 builds a full pipeline.

**Quick check:** You standardise the test set with its own mean. Why is that wrong?

**Interview answer:**
> "I fit the scaler on the training data only and apply the same numbers to new data. A pipeline does this safely, also inside cross-validation."

---

## 7. Measure: which models need scaling?

We compare four model types **with and without** scaling. You will study the classifiers in Part 3. Today you only need one line about each:

| Model | In one line |
|---|---|
| **KNN** | predicts from the k nearest training rows (uses distance) |
| **SVM** with RBF kernel | draws a boundary using distances between rows |
| **Logistic regression** | a linear model for classes. sklearn **penalises** large weights by default |
| **Decision tree** | asks yes/no questions such as "is proline > 700?" |

**Data:** the wine data in scikit-learn: 178 wines from 3 grape types, 13 chemical measurements. `hue` covers a width of about 1, and `proline` about 1,400.
**Split:** seed 42. The last 27 rows are **test** (not used). On the other 151 rows we use **5-fold cross-validation**: train on 4 parts, score on the 5th, repeat 5 times, take the mean. **Metric:** accuracy, the share of correct answers.

```python
import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True, as_frame=True)
dev = np.random.default_rng(42).permutation(len(X))[:151]
X, y = X.iloc[dev], y.iloc[dev]
folds = StratifiedKFold(5, shuffle=True, random_state=42)       # each fold keeps the class mix

print(f"baseline (always the most common grape): {y.value_counts(normalize=True).max():.3f}")
print(f"{'model':<22}{'none':>7}{'standard':>10}{'min-max':>9}{'robust':>8}")
models = {"KNN (k=5)": KNeighborsClassifier(5), "SVM (RBF)": SVC(),
          "logistic regression": LogisticRegression(max_iter=10000),
          "decision tree": DecisionTreeClassifier(random_state=42)}
for name, model in models.items():
    scores = [cross_val_score(model, X, y, cv=folds).mean()]
    for scaler in [StandardScaler(), MinMaxScaler(), RobustScaler()]:
        scores.append(cross_val_score(make_pipeline(scaler, model), X, y, cv=folds).mean())
    print(f"{name:<22}{scores[0]:>7.3f}{scores[1]:>10.3f}{scores[2]:>9.3f}{scores[3]:>8.3f}")
```
```output
baseline (always the most common grape): 0.430
model                    none  standard  min-max  robust
KNN (k=5)               0.682     0.953    0.960   0.927
SVM (RBF)               0.656     0.974    0.993   0.974
logistic regression     0.960     0.980    0.973   0.974
decision tree           0.921     0.921    0.921   0.921
```

| Result | Why |
|---|---|
| **KNN** jumps from 0.682 to about 0.93 to 0.96 | on raw data, `proline` makes over 99 % of the squared distance between wines |
| **SVM** jumps from 0.656 to about 0.97 to 0.99 | the RBF kernel is built on distances |
| **Logistic** gains little here (0.960 to 0.973–0.980) | it learns a weight for each feature, which can correct for units; but its penalty and its solver still feel the scale |
| **Tree** is **0.921 in every column** | it only asks "is x > t?". Scaling keeps the **order**, so the same questions are possible |

With only 151 rows, treat small differences (such as 0.973 and 0.980) as **noise**.

### Logistic regression also trains more easily
With the default 100 steps, sklearn warns on the raw data that the solver did **not** finish.

```python
import warnings

import numpy as np
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True, as_frame=True)
dev = np.random.default_rng(42).permutation(len(X))[:151]
for name, data in [("raw", X.iloc[dev]), ("standardised", StandardScaler().fit_transform(X.iloc[dev]))]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = LogisticRegression(max_iter=100).fit(data, y.iloc[dev])
    print(f"{name:<13} solver steps: {model.n_iter_[0]:>3}   warnings: {len(caught)}")
```
```output
raw           solver steps: 100   warnings: 1
standardised  solver steps:  17   warnings: 0
```

This is the same effect as on Day 6, where gradient descent needed scaled features.

### Which models usually need scaling?

| Usually **yes** | Reason | Usually **no** |
|---|---|---|
| KNN, SVM, k-means (Part 4) | distances | decision trees |
| Ridge, Lasso, penalised logistic regression (Day 14) | the penalty compares weight sizes | random forests |
| models trained with gradient descent, neural networks | training speed and stability | gradient boosted trees |
| PCA (Part 4) | it follows the largest variance | plain linear regression **predictions** |

For plain linear regression solved exactly, scaling changes the **weights**, but not the predictions. You will see this in section 8.

**Quick check:** Why does a tree give the same score after standardization?

**Interview answer:**
> "Distance-based models, penalised linear models, gradient descent and PCA are sensitive to scale. Tree models split on the order of values, so scaling usually does not matter to them."

---

## 8. Improve: the ladder on house values

**Data:** California housing, all 8 features. **Target:** `MedHouseVal`, the median house value of the area in units of **100,000 dollars**.
**Split** (seed 42): 14,448 training, 3,096 validation, 3,096 test (not used).
**Model:** KNN regression with k = 10, so the prediction is the **average target of the 10 nearest training rows**. I keep k = 10 for every step and do not tune it. **Metric:** validation RMSE. **Baseline:** the training mean.

First, why raw KNN struggles. We take 20,000 random pairs of training rows. How much of the squared distance comes from each feature?

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("datasets/california_housing.csv")
train = data.iloc[np.random.default_rng(42).permutation(len(data))[:14448]].drop(columns="MedHouseVal")
rng = np.random.default_rng(0)
a, b = rng.integers(0, len(train), 20000), rng.integers(0, len(train), 20000)

for name, table in [("raw", train.to_numpy()), ("standardised", StandardScaler().fit_transform(train))]:
    squared = ((table[a] - table[b]) ** 2).sum(axis=0)
    share = 100 * squared / squared.sum()
    top = pd.Series(share, index=train.columns).sort_values(ascending=False)
    print(f"{name:<13}" + "  ".join(f"{col} {value:.1f}%" for col, value in top.head(3).items()))
```
```output
raw          Population 100.0%  HouseAge 0.0%  AveOccup 0.0%
standardised Population 14.6%  AveBedrms 13.7%  MedInc 13.3%
```

On raw data, **Population** makes almost the whole distance. KNN then finds areas with a **similar number of people**, and ignores location and income.

### V1 → V4

**V1** none → **V2** standard → **V3** robust → **V4** log + standard. We apply `log1p` to the five columns whose **training** skew is above 1: `MedInc`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`. Latitude and longitude (which is negative) are not skewed. We also run a **decision tree** and a **linear regression** on the same four versions.

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor

data = pd.read_csv("datasets/california_housing.csv")
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:14448]], data.iloc[rows[14448:17544]]
X_train, X_val = train.drop(columns="MedHouseVal"), val.drop(columns="MedHouseVal")
y_train, y_val = train.MedHouseVal, val.MedHouseVal

skewed = ["MedInc", "AveRooms", "AveBedrms", "Population", "AveOccup"]
log_then_standard = make_pipeline(
    ColumnTransformer([("log", FunctionTransformer(np.log1p), skewed)], remainder="passthrough"),
    StandardScaler())
steps = {"V1 none": "passthrough", "V2 standard": StandardScaler(),
         "V3 robust": RobustScaler(), "V4 log + standard": log_then_standard}


def rmse(pred):
    return np.sqrt(np.mean((y_val - pred) ** 2))


print(f"V0 baseline (training mean) {rmse(y_train.mean()):.4f}")
print(f"{'':<20}{'KNN':>8}{'tree':>9}{'linear':>9}")
for name, step in steps.items():
    scores = []
    for model in [KNeighborsRegressor(10), DecisionTreeRegressor(max_depth=8, random_state=42), LinearRegression()]:
        scores.append(rmse(make_pipeline(step, model).fit(X_train, y_train).predict(X_val)))
    print(f"{name:<20}{scores[0]:>8.4f}{scores[1]:>9.4f}{scores[2]:>9.4f}")
```
```output
V0 baseline (training mean) 1.1496
                         KNN     tree   linear
V1 none               1.0651   0.6252   0.7133
V2 standard           0.6345   0.6252   0.7133
V3 robust             0.6176   0.6252   0.7133
V4 log + standard     0.5761   0.6241   0.6985
```

![KNN, tree and linear regression under four scalings](plots/knn_vs_tree.png)

| Step | KNN RMSE | What happened |
|---|---|---|
| V0 | 1.1496 | the baseline |
| V1 | 1.0651 | raw KNN is only a little better than the baseline |
| V2 | 0.6345 | the biggest jump: every feature now takes part in the distance |
| V3 | 0.6176 | a small gain over standard |
| V4 | **0.5761** | log shortens the long tails before scaling |

**Trees ignore scaling; KNN does not.** The tree stays between 0.6241 and 0.6252. KNN moves from 1.07 to 0.58.

**Why can a tree change a tiny bit?** In exact maths, a change that keeps the order allows the same splits. A computer can add small effects, for example:
- sklearn's trees store features with only about 7 digits, so a row **very** near a cut can move to the other side;
- a cut lies **half way** between two training values. A log moves where "half way" is, so a few **new** rows can change side.

So expect "the same up to tiny details", not always "bit for bit". [Dataset practice](dataset_practice.md), lesson 4, shows a surprising case with min-max.

**Linear regression:** none, standard and robust give the **same** RMSE (0.7133). Only V4 changes it, because a log changes the **shape** of the relationship.

### Other options on the same KNN (measured in dataset practice, lessons 5 and 6)

| Option | Validation RMSE |
|---|---|
| min-max | 0.6133 (here it is better than robust) |
| max-abs | 0.7325 |
| `log1p` without any scaling | 0.6955 |
| `PowerTransformer` on **all 8** columns | 0.6235 (**broken**, see below) |
| `PowerTransformer` on the **5 skewed** columns, then standard | 0.5801 |
| quantile (normal) on all columns | 0.5750 |

The first lesson: a log **without** scaling is not enough.

The quantile version (0.5750) and V4 (0.5761) are practically **tied**. I would keep V4, because it is easier to explain.

### Always look at the output of a transform
Why is the power transform on all 8 columns so much weaker? It **destroyed one column**.

```python
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import PowerTransformer

data = pd.read_csv("datasets/california_housing.csv")
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:14448]], data.iloc[rows[14448:17544]]
X_train, X_val = train.drop(columns="MedHouseVal"), val.drop(columns="MedHouseVal")

power = PowerTransformer().fit(X_train)                    # all 8 columns
a, b = power.transform(X_train), power.transform(X_val)
for col in ["Latitude", "Longitude"]:
    i = X_train.columns.get_loc(col)
    print(f"{col:<10} lambda {power.lambdas_[i]:5.2f}   std after the transform {a[:, i].std():.2f}")


def rmse(A, B):
    pred = KNeighborsRegressor(10).fit(A, train.MedHouseVal).predict(B)
    return np.sqrt(np.mean((val.MedHouseVal - pred) ** 2))


lon = X_train.columns.get_loc("Longitude")
print(f"KNN with all 8 transformed columns  {rmse(a, b):.4f}")
print(f"KNN after we remove Longitude       {rmse(np.delete(a, lon, axis=1), np.delete(b, lon, axis=1)):.4f}")
```
```output
Latitude   lambda -5.34   std after the transform 1.00
Longitude  lambda  8.02   std after the transform 0.00
KNN with all 8 transformed columns  0.6235
KNN after we remove Longitude       0.6235
```

| What happened | Detail |
|---|---|
| All longitudes are negative, from about −124 to −114 | for this column the library chose λ ≈ 8 |
| With this λ, every result is **almost the same number**, about −0.166 | the results differ only after about 13 digits behind the point |
| sklearn then treats the column as **constant** | after the transform it is practically 0 in every row |
| KNN lost one of the two map directions | the score is the same as with no `Longitude` at all |
| **No error and no warning** appeared | only a check of the output shows it |

On the 5 skewed columns the power transform works well (0.5801).

**Two rules:** after a transform, check each column (its std, smallest and largest value). And **transform a column only when you have a reason.**

**Quick check:** In the V1 to V4 run, which two models print the same RMSE for none, standard and robust scaling?

**Interview answer:**
> "I compare scalers on validation data with the same model. For KNN on this data, standardization gave the biggest gain, and a log of the skewed columns added more. A tree stayed almost the same, as expected."

---

## 9. Error analysis: where is V4 still wrong?

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

data = pd.read_csv("datasets/california_housing.csv")
rows = np.random.default_rng(42).permutation(len(data))
train, val = data.iloc[rows[:14448]], data.iloc[rows[14448:17544]]
skewed = ["MedInc", "AveRooms", "AveBedrms", "Population", "AveOccup"]
model = make_pipeline(ColumnTransformer([("log", FunctionTransformer(np.log1p), skewed)], remainder="passthrough"),
                      StandardScaler(), KNeighborsRegressor(10))
model.fit(train.drop(columns="MedHouseVal"), train.MedHouseVal)
pred = model.predict(val.drop(columns="MedHouseVal"))
error = val.MedHouseVal.to_numpy() - pred                 # true minus prediction

bands = pd.cut(val.MedHouseVal.to_numpy(), [0, 1, 2, 3, 4, 5, 6], right=False,
               labels=["under 1", "1 to 2", "2 to 3", "3 to 4", "4 to under 5", "5 or more"])
table = pd.DataFrame({"band": bands, "error": error, "squared": error ** 2}).groupby("band", observed=False)
summary = pd.DataFrame({"rows": table.size(), "mean error": table.error.mean(),
                        "RMSE": np.sqrt(table.squared.mean())})
print(summary.round(3).to_string())

top = train.MedHouseVal.max()
print("largest training value:", top, "| training rows at that value:", int((train.MedHouseVal == top).sum()))
worst = np.argsort(-np.abs(error))[:20]
print("worst 20 rows: predicted too low:", int((error[worst] > 0).sum()),
      "| at the top value:", int((val.MedHouseVal.to_numpy()[worst] > 5).sum()))
```
```output
              rows  mean error   RMSE
band
under 1        550      -0.265  0.413
1 to 2        1240      -0.183  0.426
2 to 3         725       0.001  0.502
3 to 4         330       0.411  0.757
4 to under 5   111       0.878  1.111
5 or more      140       0.896  1.192
largest training value: 5.00001 | training rows at that value: 682
worst 20 rows: predicted too low: 18 | at the top value: 10
```

| Clue | Meaning |
|---|---|
| Cheap areas have a **negative** mean error (predicted too high); expensive ones a **positive** one (too low) | KNN **averages** 10 neighbours, so its predictions are pulled toward the middle. Read the warning below |
| The largest training value is **5.00001**, and 682 training rows have exactly this value | the values look **capped** at a ceiling. It probably means "this much **or more**", so the true value is unknown |
| 18 of the 20 worst rows are predicted too low, and 10 of them are at the top value | the capped, expensive areas are the hardest |

**Warning about the first clue.** When you group rows by their **true** value, this pattern appears for most models that are not perfect. A row has a very high true value partly because of things the model cannot see. On the same rows and features, plain linear regression shows it too (mean error from −0.30 to +1.45), and so does the depth-8 tree. So this table shows **where** the errors are large. It does not prove that KNN is the only cause.

**Next ideas:** handle the capped rows on purpose (for example, report scores with and without them, and say what the model can promise). Try better location features. Scaling alone cannot fix a target that is cut off.

**Quick check:** Why does KNN predict too low for very expensive areas?

**Interview answer:**
> "I look at errors by target range. The most expensive areas had the largest errors: KNN averages its neighbours, and the target is capped at a ceiling. I remember that grouping by the true value shows a pull to the middle for most models."

---

## 10. Which scaler should I use?

```text
1. Does the model care about scale? (section 7)   no → you may skip scaling
2. Strong right skew, values ≥ 0?                 try log1p first, then scale
   skew with negative values?                     try Yeo-Johnson
3. Extreme values that are real?                  try robust, or a log, and compare
4. Sparse data with many zeros?                   max-abs (it keeps zeros)
5. Need a fixed range, no strong outliers?        min-max
6. Otherwise                                      standard is a good first try
Always: fit on training rows, compare on validation.
```

### "Normalization" versus "standardization"
These words cause confusion, so say which formula you mean.

| Word | Often means |
|---|---|
| **standardization** | `(x − μ) / σ`, per **column** |
| **normalization** | often min-max to 0..1, per **column** |
| sklearn's `Normalizer` | something else: it scales each **row** to length 1 |

For the row `[3, 4]`, the length is `√(3² + 4²) = 5`, so `Normalizer` gives `[0.6, 0.8]`.

```python
import numpy as np
from sklearn.preprocessing import Normalizer

row = np.array([[3.0, 4.0]])
print("scratch:   ", (row / np.sqrt((row ** 2).sum())).tolist())
print("Normalizer:", Normalizer().fit_transform(row).tolist())
```
```output
scratch:    [[0.6, 0.8]]
Normalizer: [[0.6, 0.8]]
```

**Quick check:** Which sklearn class works on rows instead of columns?

**Interview answer:**
> "Standardization gives each column mean 0 and standard deviation 1. Normalization usually means rescaling to 0 and 1, but sklearn's Normalizer scales each row to unit length, so I always say which one I mean."

---

## 11. Libraries: what, why and when

| Tool (sklearn unless shown) | What it does | Careful |
|---|---|---|
| `StandardScaler` | mean 0, std 1 | divides by n, not n − 1 |
| `MinMaxScaler` | range 0 to 1 on training data | new values can fall outside |
| `RobustScaler` | median and IQR | outliers stay large |
| `MaxAbsScaler` | divide by max size; keeps zeros | sensitive to the largest value |
| `np.log1p` / `FunctionTransformer(np.log1p)` | log of 1 + x | not defined at −1 or below |
| `PowerTransformer` | Box-Cox or Yeo-Johnson, then standardises | Box-Cox needs positive data; check the output (section 8) |
| `QuantileTransformer` | ranks to uniform or normal | changes distances; needs enough rows |
| `KBinsDiscretizer` | bins | set `quantile_method` for quantile bins |
| `Normalizer` | scales **rows** | not a column scaler |
| `ColumnTransformer` + `make_pipeline` | different steps for different columns, fitted safely | pass or list every column you want to keep |

If you also **transform the target** (such as the log of a price, Day 8), the errors are then measured on the new scale. Convert predictions back before you report them in money. Day 12 teaches the metrics.

**Quick check:** Which tool lets you log only some columns?

**Interview answer:**
> "I use a ColumnTransformer inside a pipeline, so each column gets the right step and everything is fitted on training data only."

---

## 12. Day summary

| Idea | One line |
|---|---|
| Min-max | `(x − min) / (max − min)` |
| Standard | `(x − μ) / σ` |
| Robust | `(x − median) / IQR` |
| Max-abs | `x / max│x│`, keeps zeros |
| Log | `ln(1 + x)` shortens a long right tail |
| Power, quantile | change the shape; learned from training rows |
| Binning | number → interval; loses detail |
| Need scaling | distances, penalties, gradient descent |
| No real need | trees and tree ensembles |
| Rule | fit on training data only |

**Done when:** you can show, with your own run, that a tree's score hardly moves with scaling and KNN's score changes a lot.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
