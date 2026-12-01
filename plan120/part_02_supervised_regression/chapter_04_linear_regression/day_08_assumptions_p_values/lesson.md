# Day 8 — Assumptions, statsmodels and p-values

[← Day page](README.md)

On Day 7 you learned to **find** the weights. Today you ask: **can we trust them?**

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code.

---

## 1. The idea

**Story.** You train a model on 309 patients and get a weight of 0.31 for blood sugar.
Another team collects 309 **other** patients. Would they also get 0.31? Or −0.2? One number cannot tell you.

We need two things:
1. **Uncertainty:** how much could this weight change with other data? (sections 2 to 5)
2. **Assumptions:** are the rules behind that calculation true for this data? (sections 7 to 9)

**Definition:** **statistical inference** means using a **sample** to say something about the larger **population**, together with how sure we are.
Day 2 taught population and sample.

**Quick check:** in this story, what is the sample?

**Interview answer:**
> "A fitted weight is an estimate from one sample. Inference tells me how uncertain it is, and that is only reliable if the model's assumptions are reasonable."

---

## 2. New math: the hypothesis test and the p-value

**Story.** A friend says a coin is fair. You flip it 10 times and get **9 heads**. Do you believe your friend?

**Definition:** a **hypothesis test** checks whether data is surprising under a starting claim.

| Word | Meaning | Coin |
|---|---|---|
| **Null hypothesis, H₀** | the starting claim, usually "nothing special" | the coin is fair |
| **Alternative, H₁** | what we think if H₀ looks wrong | the coin is not fair |
| **Test statistic** | one number that summarises the data | 9 heads |
| **p-value** | **if H₀ were true**, the chance of a result **at least this extreme** | below |
| **Significance level, α** | a limit chosen **before** looking, often 0.05 | 0.05 |

### By hand
A fair coin has 2¹⁰ = **1024** equally likely results. "At least this extreme" on **both sides** means 9 or 10 heads, **or** 9 or 10 tails.

```text
ways to get 9 heads = 10      ways to get 10 heads = 1      the same for tails
p = 2 × (10 + 1) / 1024 = 22 / 1024 = 0.0215
```

`0.0215 < 0.05`, so we **reject H₀**. We call the result **statistically significant**.

```python
from scipy import stats

print("exact two-sided p:", stats.binomtest(9, 10, p=0.5).pvalue)
```
```output
exact two-sided p: 0.021484375
```

### What a p-value is NOT
| Wrong sentence | Why it is wrong |
|---|---|
| "There is a 2% chance that the coin is fair" | the p-value **assumes** H₀ is true. It is not the chance of H₀ |
| "p > 0.05 proves there is no effect" | it only says the evidence is weak. Maybe you have too little data |
| "A small p-value means a big, important effect" | with lots of data, a tiny effect can have a tiny p-value |

With α = 0.05, if H₀ is **true**, a test still rejects it about 5% of the time (or less). This false alarm is a **type I error**.
Missing a real effect is a **type II error**.

**Quick check:** you get p = 0.40. Can you say "H₀ is true"?

**Interview answer:**
> "The p-value is the probability of data at least this extreme if the null hypothesis is true. It is not the probability that the null hypothesis is true, and it does not measure the size of an effect."

---

## 3. The standard error of a weight

On Day 2 the **standard error** told how much a **sample mean** changes from sample to sample. A weight also changes.

**Definition:** the **standard error of a weight**, `SE(ŵⱼ)`, estimates how much that weight would vary if we collected new data in the same way many times.
The hat in `ŵ` means "estimated from data".

### The formulas
```text
one feature:     s² = RSS / (n − 2)              SE(ŵ) = √( s² / Σ(xᵢ − x̄)² )

many features:   s² = RSS / (n − p − 1)          SE(ŵⱼ) = √( s² × [(XᵀX)⁻¹]ⱼⱼ )
```

| Symbol | Meaning |
|---|---|
| `eᵢ = yᵢ − ŷᵢ` | the **residual** of row i (Day 4) |
| `RSS = Σ eᵢ²` | the sum of squared residuals |
| `s²` | the estimated noise variance |
| `n − p − 1` | the **degrees of freedom**: rows minus the p weights and the intercept |
| `[ ]ⱼⱼ` | the number on the diagonal, in position j (X has the column of 1s) |

A weight is **more certain** (small SE) when the noise is small, you have **more rows**, the feature **varies more**, and it is **not** a near copy of other features.

**Quick check:** you collect 4 times as many similar rows. What happens to the SE, roughly?

**Interview answer:**
> "The standard error says how much an estimated coefficient would vary across repeated samples. It shrinks with more data and less noise, and grows with collinearity."

---

## 4. The t-test and the confidence interval

### t-test for one weight
**Question:** is this weight clearly different from 0? **H₀:** the true weight is 0 (given the other features in the model).

```text
t = ŵⱼ / SE(ŵⱼ)               "how many standard errors is the weight away from 0?"
```

If H₀ is true and the assumptions hold, `t` follows a **t-distribution** with `n − p − 1` degrees of freedom.
It looks like a normal bell with **heavier tails** when there are few rows.
The p-value is the area of both tails beyond `|t|`.

### 95% confidence interval
```text
ŵⱼ ± t* × SE(ŵⱼ)           t* cuts off 2.5% in each tail (about 1.96 when there are many rows)
```

**Definition:** a **95% confidence interval** comes from a method that, over many repeated samples, covers the true value **about 95% of the time**.
It is **not** "a 95% chance that the true value is inside **this** interval".

### By hand: the 5 students of Day 3
`x = 1, 2, 3, 4, 5` and `y = 2, 4, 5, 4, 5` (practice numbers). Here `x̄ = 3` and `ȳ = 4`.

```text
slope     ŵ = Σ(x−x̄)(y−ȳ) / Σ(x−x̄)² = 6 / 10 = 0.6          intercept b = 4 − 0.6×3 = 2.2
predictions:  2.8   3.4   4.0   4.6   5.2
residuals:   −0.8   0.6   1.0  −0.6  −0.2
RSS = 0.64 + 0.36 + 1.00 + 0.36 + 0.04 = 2.4
s² = 2.4 / (5 − 2) = 0.8                 SE = √(0.8 / 10) = 0.2828
t  = 0.6 / 0.2828 = 2.121                degrees of freedom = 3
t* = 3.182 (from a t table, or SciPy)
95% CI = 0.6 ± 3.182 × 0.2828 = 0.6 ± 0.9 = (−0.30, 1.50)
p-value = 0.124
```

```python
from scipy import stats

t = 0.6 / (0.8 / 10) ** 0.5
t_star = stats.t.ppf(0.975, df=3)                    # the point with 97.5% below it
print("t:", round(t, 3), " t*:", round(t_star, 3))
print("p:", round(2 * stats.t.sf(abs(t), df=3), 3))  # sf = area to the right
```
```output
t: 2.121  t*: 3.182
p: 0.124
```

On Day 3 these students had a large `r = 0.77`. But with **only 5 rows**, p = 0.124 and the interval includes **0**.
The data does not rule out "no slope". It also does not rule out a slope of 1.4.

### Watch the SE and the "95%" work (a simulation with made-up data)
We **choose** the truth: `y = 2 + 0.5x + noise`. Then we draw 2,000 new datasets of 30 rows. The `x` values stay the same.

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(0)
x = np.linspace(0, 10, 30)
t_star = stats.t.ppf(0.975, df=28)
slopes, errors, inside = [], [], 0
for _ in range(2_000):
    y = 2 + 0.5 * x + rng.normal(0, 2, len(x))          # the true slope is 0.5
    fit = stats.linregress(x, y)
    slopes.append(fit.slope)
    errors.append(fit.stderr)                           # the formula SE from ONE dataset
    inside += abs(fit.slope - 0.5) <= t_star * fit.stderr

print("average of the 2,000 slopes:       ", round(np.mean(slopes), 3))
print("real spread (std) of the slopes:   ", round(np.std(slopes), 3))
print("average formula SE:                ", round(np.mean(errors), 3))
print("share of CIs that contain the truth:", inside / 2_000)
```
```output
average of the 2,000 slopes:        0.501
real spread (std) of the slopes:    0.119
average formula SE:                 0.121
share of CIs that contain the truth: 0.9605
```

In real life you have **one** dataset. The formula SE still estimates the real spread, **if the assumptions hold**.

**Quick check:** a 95% CI is (−2.4, 0.4). Is the two-sided p-value below 0.05?

**Interview answer:**
> "The t statistic is the coefficient divided by its standard error. A 95% confidence interval is the coefficient plus or minus about two standard errors. If it contains zero, the two-sided p-value is above 0.05."

---

## 5. The F-test for the whole model

With 10 features, we run 10 t-tests. Some can look significant **by chance**. First we ask one question about all of them.

**H₀:** all feature weights are 0 (only the intercept is useful).

```text
SST = Σ(yᵢ − ȳ)²              total squared distance from the mean
R²  = 1 − RSS / SST            share of the variance that the model explains (Day 12 teaches metrics)

F = ( (SST − RSS) / p )  ÷  ( RSS / (n − p − 1) )
```

The top is the **gain per feature**. The bottom is the **noise that is left**. A big F means the features help much more than noise would.

**By hand** (the 5 students, p = 1): `ȳ = 4`, `SST = 4+0+1+0+1 = 6`.

```text
R² = 1 − 2.4 / 6 = 0.6
F  = ((6 − 2.4) / 1) ÷ (2.4 / 3) = 3.6 / 0.8 = 4.5
```

With **one** feature, `F = t²` (2.121² = 4.5), and the p-value is the same, 0.124.

**Quick check:** the F-test is significant. Does that mean every feature is significant?

**Interview answer:**
> "The F-test checks the null hypothesis that all slopes are zero. A significant F says at least something in the model helps, not that every feature does."

---

## 6. The statsmodels OLS table

**OLS** means **ordinary least squares**: the regression of Days 4 to 7. First, **from scratch** with Day 7 matrices. Then we compare with **statsmodels**.

`sm.add_constant` adds the column of 1s. statsmodels does **not** add it by itself.

```python
import re
import numpy as np
import statsmodels.api as sm
from scipy import stats
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
features = list(data.columns[:-1])
y = train["target"].to_numpy()
X1 = np.column_stack([np.ones(309), train[features]])
n, p = 309, len(features)

w = np.linalg.lstsq(X1, y, rcond=None)[0]
e = y - X1 @ w
rss, sst = np.sum(e ** 2), np.sum((y - y.mean()) ** 2)
s2 = rss / (n - p - 1)
se = np.sqrt(s2 * np.diag(np.linalg.inv(X1.T @ X1)))
t = w / se
p_values = 2 * stats.t.sf(np.abs(t), n - p - 1)
half = stats.t.ppf(0.975, n - p - 1) * se
F = ((sst - rss) / p) / s2

res = sm.OLS(train["target"], sm.add_constant(train[features])).fit()
checks = {
    "weights": (w, res.params), "std errors": (se, res.bse), "t": (t, res.tvalues),
    "p-values": (p_values, res.pvalues), "CI low": (w - half, res.conf_int()[0]),
    "CI high": (w + half, res.conf_int()[1]), "R squared": (1 - rss / sst, res.rsquared),
    "F": (F, res.fvalue), "p of F": (stats.f.sf(F, p, n - p - 1), res.f_pvalue),
}
for name, (ours, library) in checks.items():
    print(f"{name:<11}same as statsmodels: {np.allclose(ours, library, rtol=1e-6, atol=0)}")

text = str(res.summary())                             # hide the date and time of the run
text = re.sub(r"Date: .*?(?=Prob \(F)", "Date:             (hidden)      ", text)
text = re.sub(r"Time: .*?(?=Log-Likelihood)", "Time:             (hidden)      ", text)
print(text)
```
```output
weights    same as statsmodels: True
std errors same as statsmodels: True
t          same as statsmodels: True
p-values   same as statsmodels: True
CI low     same as statsmodels: True
CI high    same as statsmodels: True
R squared  same as statsmodels: True
F          same as statsmodels: True
p of F     same as statsmodels: True
                            OLS Regression Results
==============================================================================
Dep. Variable:                 target   R-squared:                       0.486
Model:                            OLS   Adj. R-squared:                  0.469
Method:                 Least Squares   F-statistic:                     28.20
Date:             (hidden)      Prob (F-statistic):           1.03e-37
Time:             (hidden)      Log-Likelihood:                -1675.9
No. Observations:                 309   AIC:                             3374.
Df Residuals:                     298   BIC:                             3415.
Df Model:                          10
Covariance Type:            nonrobust
==============================================================================
                 coef    std err          t      P>|t|      [0.025      0.975]
------------------------------------------------------------------------------
const       -349.4099     84.022     -4.159      0.000    -514.762    -184.058
age           -0.0250      0.264     -0.095      0.925      -0.545       0.495
sex          -20.2172      7.374     -2.742      0.006     -34.728      -5.706
bmi            5.4532      0.892      6.110      0.000       3.697       7.210
bp             1.1630      0.287      4.057      0.000       0.599       1.727
s1            -1.0358      0.717     -1.444      0.150      -2.448       0.376
s2             0.6528      0.686      0.952      0.342      -0.696       2.002
s3             0.4962      0.947      0.524      0.601      -1.368       2.361
s4             9.4434      7.289      1.295      0.196      -4.902      23.789
s5            66.5387     20.189      3.296      0.001      26.808     106.269
s6             0.3084      0.363      0.849      0.397      -0.407       1.023
==============================================================================
Omnibus:                        1.686   Durbin-Watson:                   2.007
Prob(Omnibus):                  0.430   Jarque-Bera (JB):                1.545
Skew:                          -0.062   Prob(JB):                        0.462
Kurtosis:                       2.677   Cond. No.                     7.33e+03
==============================================================================

Notes:
[1] Standard Errors assume that the covariance matrix of the errors is correctly specified.
[2] The condition number is large, 7.33e+03. This might indicate that there are
strong multicollinearity or other numerical problems.
```

### Read it line by line

| Line in the table | Meaning |
|---|---|
| `Dep. Variable` | the target |
| `Model`, `Method` | ordinary least squares |
| `No. Observations` | n = 309 training rows |
| `Df Model` / `Df Residuals` | p = 10 features / n − p − 1 = 298 |
| `Covariance Type: nonrobust` | the standard errors assume **equal variance** and **independent** errors |
| `R-squared` 0.486 | the model explains about 49% of the target's variance **on these training rows**. It is not "49% accurate" |
| `Adj. R-squared` 0.469 | R² with a penalty for the number of features (Day 12) |
| `F-statistic`, `Prob (F-statistic)` | the whole-model test. p is about 1e-37: at least some features help |
| `Log-Likelihood`, `AIC`, `BIC` | fit scores for comparing models of the **same target** on the **same rows**; lower AIC or BIC is preferred |
| `coef` | the weight (Day 7) |
| `std err` | SE of the weight |
| `t` | coef ÷ std err |
| `P>\|t\|` | two-sided p-value of H₀ "this weight is 0". `0.000` means smaller than 0.0005 |
| `[0.025  0.975]` | the 95% confidence interval |
| `Omnibus`, `Jarque-Bera`, `Skew`, `Kurtosis` | tests and shape numbers for the **normality** of residuals |
| `Durbin-Watson` | looks for a link between **neighbouring rows** (section 7) |
| `Cond. No.` and note [2] | a large condition number warns of collinearity **or** of very different column sizes |

**Which weights are not significant at 0.05?** `age`, `s1`, `s2`, `s3`, `s4` and `s6`. Significant: `sex`, `bmi`, `bp`, `s5` (and the intercept).

Example reading for `bmi`: "With the other features fixed, one more BMI point goes with a target about 5.45 higher (95% CI 3.70 to 7.21, p < 0.001)."

Three warnings:
- **"Not significant" does not mean "no effect".** `s1` and `s2` carry shared information (Day 7), so each has a **large SE**.
- **Many tests give false alarms.** I added 20 columns of **random numbers** to this model: **2 of them** got p < 0.05. You will repeat this in the dataset practice.
- **Do not pick features by p-value and then report the new p-values as if nothing happened.** The same data chose and judged them, so they look too good.

**Quick check:** `coef = 0.31`, `std err = 0.36`. About what is t? Is it likely to be significant?

**Interview answer:**
> "For each coefficient I read the estimate, its standard error, the t statistic, the p-value and the confidence interval. For the model I read R squared, adjusted R squared and the F-test. Then I check the residual diagnostics."

---

## 7. The assumptions: LINE

The weights can always be calculated. The **standard errors, p-values and intervals** need more.

| Letter | Assumption | Simple meaning | How to check |
|---|---|---|---|
| **L** | **Linearity** | the average of y really is a weighted sum of the features | residuals vs fitted: **no curve** |
| **I** | **Independence** | one row's error tells nothing about another row's error | how the data was collected; residuals in time order; Durbin–Watson |
| **N** | **Normal residuals** | the errors follow a bell shape | **Q–Q plot**, Jarque–Bera |
| **E** | **Equal variance** (homoscedasticity) | the error spread is about the same everywhere | residuals vs fitted: **no funnel**; Breusch–Pagan test |

Also needed: **no exact collinearity** (Day 7). Near collinearity breaks nothing in LINE, but it makes SEs large.

**What breaks?**
- **L** broken: the model itself is wrong. Weights and predictions can be **biased**. This is the most serious one.
- **I** or **E** broken: the usual **SEs can be wrong**, often too small.
- **N** broken: with **many** rows, tests and intervals for the weights are often still reasonably good (Central Limit Theorem, Day 2). With few rows, or for **prediction** intervals, it matters more.

LINE does **not** say that the features or the target must be normal. It is about the **errors**.

### What broken looks like
These pictures use **made-up data**, built to break one rule each.

![Four residual patterns: good, curve, funnel and wave](plots/residual_patterns.png)

### The Q–Q plot
A **Q–Q plot** sorts the residuals and draws them against the values that a **normal** distribution would give at the same positions.
**On a straight line** means close to normal. A bend or "S" shape means skew or unusual tails.

### Durbin–Watson
```text
DW = Σ (eₜ − eₜ₋₁)²  /  Σ eₜ²          (rows must be in a meaningful order, such as time)
```
About **2**: no link between neighbours. Near **0**: neighbours are alike (positive autocorrelation). Near **4**: neighbours alternate.

**By hand:** residuals `1, 1, 1, −1, −1, −1`: the differences are `0, 0, −2, 0, 0`, so `DW = 4 / 6 = 0.67`. Neighbours are alike.

**Quick check:** which letter is broken if the residual spread grows as predictions grow?

**Interview answer:**
> "The assumptions are linearity, independent errors, normal errors and equal variance, plus no exact collinearity. I check them with residual plots, a Q-Q plot and knowledge of how the data was collected."

---

## 8. Check the diabetes model

![Residuals vs fitted values and a Q-Q plot for the diabetes model](plots/diabetes_diagnostics.png)

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
res = sm.OLS(train["target"], sm.add_constant(train.drop(columns="target"))).fit()

print("Jarque-Bera p (normality):      ", round(jarque_bera(res.resid)[1], 3))
print("Breusch-Pagan p (equal variance):", round(het_breuschpagan(res.resid, res.model.exog)[1], 3))
print("Durbin-Watson:                   ", round(durbin_watson(res.resid), 3))
thirds = pd.qcut(res.fittedvalues, 3, labels=["low", "middle", "high"])
print("residual std by fitted value:")
print(res.resid.groupby(thirds, observed=True).std().round(1).to_string())
```
```output
Jarque-Bera p (normality):       0.462
Breusch-Pagan p (equal variance): 0.03
Durbin-Watson:                    2.007
residual std by fitted value:
low       40.5
middle    59.9
high      61.9
```

(**Breusch–Pagan** H₀: the variance is equal. A small p-value is evidence **against** equal variance.)

| Assumption | Verdict | Evidence |
|---|---|---|
| **L** | no clear problem in the plot | the cloud shows no strong curve (this is not a proof) |
| **I** | **cannot be tested by DW here** | the rows have **no time order** (we even shuffled them in the split). We rely on how data was collected: one row per patient |
| **N** | no problem seen | Q–Q points are near the line (the two ends bend a little); p = 0.462 does not reject normality |
| **E** | **mild problem** | the spread is smaller for low predictions (40.5) than for the others (about 60); p = 0.030 |

Note: "p > 0.05" does not **prove** normality. It only finds no clear evidence against it.

**Quick check:** why is DW = 2.007 not proof of independence here?

**Interview answer:**
> "I look at the plots first and use tests as support. A test only gives evidence against an assumption, it never proves it."

---

## 9. Two real cases where assumptions break

Both datasets come **inside statsmodels**, so they work offline.

### Unequal variance: food spending (Belgian households, 1857)
```python
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

data = sm.datasets.engel.load_pandas().data
for label, d in [("raw", data), ("log of both", np.log(data))]:
    res = sm.OLS(d["foodexp"], sm.add_constant(d["income"])).fit()
    thirds = data["income"].rank().sub(1) * 3 // len(data)       # 0, 1, 2 by income
    spread = res.resid.groupby(thirds).std().round(3).tolist()
    print(f"{label}: rows {len(d)}, slope {res.params['income']:.3f}, "
          f"Breusch-Pagan p {het_breuschpagan(res.resid, res.model.exog)[1]:.1e}")
    print("  residual std, low to high income:", spread)
    robust = res.get_robustcov_results(cov_type="HC3")
    print(f"  slope SE: usual {res.bse['income']:.4f}, robust (HC3) {robust.bse[1]:.4f}")
```
```output
raw: rows 235, slope 0.485, Breusch-Pagan p 1.4e-25
  residual std, low to high income: [48.299, 74.842, 172.582]
  slope SE: usual 0.0144, robust (HC3) 0.0664
log of both: rows 235, slope 0.856, Breusch-Pagan p 1.8e-04
  residual std, low to high income: [0.119, 0.131, 0.158]
  slope SE: usual 0.0203, robust (HC3) 0.0266
```

![Engel residuals before and after taking logs](plots/engel.png)

In raw money the spread **grows a lot** with income: a funnel. After taking the **log of both**, the funnel is **much weaker**.
The Breusch–Pagan p-value is still small, so it is **not completely fixed**.

**Robust standard errors** (here "HC3") do not assume equal variance. In the raw model the robust SE is **more than 4 times** the usual one. The usual SE gave **false confidence**. Robust SEs do **not** fix broken linearity or independence.

After the log, the slope has a new meaning: with slope 0.856, **1% more income goes with about 0.86% more** food spending.

### Broken independence: US quarterly data, 1959 to 2009
```python
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson

data = sm.datasets.macrodata.load_pandas().data        # rows are in time order
res = sm.OLS(data["realcons"], sm.add_constant(data["realdpi"])).fit()
print(f"spending on income:  R2 {res.rsquared:.3f}  slope SE {res.bse['realdpi']:.4f}  "
      f"DW {durbin_watson(res.resid):.2f}")

shuffled = res.resid.sample(frac=1, random_state=0)
print(f"same residuals, rows shuffled:                       DW {durbin_watson(shuffled):.2f}")

growth = data[["realcons", "realdpi"]].pct_change().dropna() * 100
res2 = sm.OLS(growth["realcons"], sm.add_constant(growth["realdpi"])).fit()
print(f"% change on % change: R2 {res2.rsquared:.3f}  slope SE {res2.bse['realdpi']:.4f}  "
      f"DW {durbin_watson(res2.resid):.2f}")
```
```output
spending on income:  R2 0.998  slope SE 0.0029  DW 0.25
same residuals, rows shuffled:                       DW 2.29
% change on % change: R2 0.192  slope SE 0.0492  DW 1.89
```

The first model looks wonderful (R² 0.998). But `DW = 0.25`: each error is very like the one before it. So the tiny SE **cannot be trusted**.
Part of the high R² comes only from both series **growing over time**.
When we **shuffle** the same residuals, DW jumps to 2.29, near 2. **DW only means something in a real order.**
Using the **change** from quarter to quarter removes most of this problem. It also answers a **different question**, so the two R² values cannot be compared.
Time-series methods are a later topic.

**Quick check:** your daily sales model has DW = 0.4. Which assumption do you doubt?

**Interview answer:**
> "With unequal variance, I can transform the target or use robust standard errors. With autocorrelation, I model the time structure, for example with differences or time-series methods."

---

## 10. VIF: measuring collinearity

**Definition:** the **variance inflation factor** of feature j says how much collinearity **inflates the variance** of its weight.

```text
VIFⱼ = 1 / (1 − R²ⱼ)        R²ⱼ = R² of a regression that predicts feature j from the OTHER features
```

**By hand:**

| R²ⱼ | VIF | The SE is multiplied by √VIF |
|---|---|---|
| 0 | 1 | 1 |
| 0.80 | 1 / 0.20 = 5 | 2.2 |
| 0.90 | 1 / 0.10 = 10 | 3.2 |

Common rough limits are 5 or 10. They are **habits, not laws**. VIF uses **only the features**, never the target.

```python
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
features = list(data.columns[:-1])
X = sm.add_constant(train[features])

print(f"{'feature':<8}{'R2 from others':>15}{'VIF ours':>10}{'statsmodels':>13}")
for i, name in enumerate(features, start=1):          # column 0 is the constant
    others = sm.add_constant(train[[f for f in features if f != name]])
    r2 = sm.OLS(train[name], others).fit().rsquared
    print(f"{name:<8}{r2:>15.3f}{1 / (1 - r2):>10.2f}{variance_inflation_factor(X.values, i):>13.2f}")
```
```output
feature  R2 from others  VIF ours  statsmodels
age               0.181      1.22         1.22
sex               0.257      1.35         1.35
bmi               0.326      1.48         1.48
bp                0.331      1.50         1.50
s1                0.983     59.73        59.73
s2                0.975     40.36        40.36
s3                0.933     14.84        14.84
s4                0.876      8.09         8.09
s5                0.902     10.25        10.25
s6                0.332      1.50         1.50
```

`s1` and `s2` can be predicted almost perfectly from the other features. That is why their SEs are much larger than they would be without collinearity.
**Keep the constant column** in the matrix that you give to `variance_inflation_factor`. It is the safe habit.
Older statsmodels versions can give very wrong VIFs without it. Version 0.15 (used here) first standardises the columns by default, so there the result is the same either way.

**Quick check:** VIF = 4. By how much is the SE multiplied, compared with no collinearity?

**Interview answer:**
> "VIF is one over one minus the R squared from regressing a feature on the other features. A high VIF means the coefficient's variance is inflated. It matters for explaining weights more than for prediction."

---

## 11. The test family: z, t, chi-square and ANOVA

All of them follow the same recipe: **H₀ → statistic → p-value**.

| Test | Question | Example |
|---|---|---|
| **z-test** | a mean or share vs a value, with a **known** standard deviation or a **large** sample | share of heads vs 0.5 |
| **t-test** | one mean vs a value, or **two** group means; std estimated from data; also **one regression weight** | tip % of two groups |
| **chi-square (χ²)** | are two **categorical** columns independent? | ticket class and survival |
| **ANOVA** (an F-test) | are the means of **three or more** groups equal? | bill on four days |

**z-test and the coin:** `z = (0.9 − 0.5) / √(0.5 × 0.5 / 10) = 2.53`, which gives p = 0.011. The exact answer was 0.0215.
The z-test is an **approximation** and 10 flips are too few for it.

**Chi-square by hand** (made-up counts: 100 people, two yes/no columns):

```text
observed = | 30 20 |      expected if independent = row total × column total / n = | 25 25 |
           | 20 30 |                                                              | 25 25 |
χ² = Σ (observed − expected)² / expected = 4 × (5² / 25) = 4          p = 0.046 (1 degree of freedom)
```

**ANOVA by hand** (made-up groups): A = 1, 2, 3; B = 2, 3, 4; C = 5, 6, 7. Group means 2, 3, 6; overall mean 11/3.

```text
between groups: 3×(2 − 11/3)² + 3×(3 − 11/3)² + 3×(6 − 11/3)² = 26     (df = 3 − 1 = 2)
within groups:  (1+0+1) + (1+0+1) + (1+0+1) = 6                          (df = 9 − 3 = 6)
F = (26 / 2) / (6 / 6) = 13
```

### The same family with SciPy, on real data
```python
import pandas as pd
from scipy import stats

chi2, p, _, _ = stats.chi2_contingency([[30, 20], [20, 30]], correction=False)
print(f"hand chi-square: {chi2:.2f}, p {p:.3f}")
print("hand ANOVA:      F %.2f, p %.4f" % tuple(stats.f_oneway([1, 2, 3], [2, 3, 4], [5, 6, 7])))

tips = pd.read_csv("datasets/tips.csv")
tips["tip_percent"] = tips["tip"] / tips["total_bill"] * 100
yes, no = (tips.loc[tips["smoker"] == v, "tip_percent"] for v in ["Yes", "No"])
test = stats.ttest_ind(yes, no, equal_var=False)            # Welch's t-test
print(f"t-test, tip % of smokers vs others: means {yes.mean():.2f} and {no.mean():.2f}, p {test.pvalue:.3f}")

titanic = pd.read_csv("datasets/titanic.csv")
table = pd.crosstab(titanic["pclass"], titanic["survived"])
chi2, p, df, _ = stats.chi2_contingency(table)
print(f"chi-square, class and survival: chi2 {chi2:.1f}, df {df}, p {p:.1e}")

groups = [g["total_bill"] for _, g in tips.groupby("day")]
test = stats.f_oneway(*groups)
print(f"ANOVA, bill on 4 days: F {test.statistic:.2f}, p {test.pvalue:.3f}")
```
```output
hand chi-square: 4.00, p 0.046
hand ANOVA:      F 13.00, p 0.0066
t-test, tip % of smokers vs others: means 16.32 and 15.93, p 0.682
chi-square, class and survival: chi2 102.9, df 2, p 4.5e-23
ANOVA, bill on 4 days: F 2.77, p 0.042
```

| Result | Honest reading |
|---|---|
| t-test, p = 0.682 | no clear evidence that the mean tip % differs. Not proof that they are equal |
| chi-square, tiny p | class and survival are clearly **not** independent. It does not say **why** |
| ANOVA, p = 0.042 | just under 0.05, so weak evidence that **some** day differs. It does not say which day. 0.05 is not a magic border |

`equal_var=False` gives **Welch's t-test**. It does not assume that both groups have the same spread.
For 2 × 2 tables SciPy applies a small correction by default. We switched it off to match the hand result.
These tests have assumptions too (independent rows; chi-square needs expected counts that are not too small; classic ANOVA assumes similar variances).

**Quick check:** which test: "Do three web page designs have different average time on page?"

**Interview answer:**
> "I use a t-test for means of one or two groups, ANOVA for three or more group means, and a chi-square test for the association of two categorical variables."

---

## 12. Measure and error analysis

**Measure:** section 8 said which assumption is weak (equal variance, mildly). Section 6 listed the weights that are not significant.

**Error analysis:** statsmodels gives two kinds of interval for a new patient. Do they hold on **validation** rows?

| Interval | It is about | Width |
|---|---|---|
| **confidence interval of the mean** | the **average** target of all patients with these features | narrower |
| **prediction interval** | **one new patient** | wider: it adds the noise of one person |

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
order = np.random.default_rng(42).permutation(442)
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]
features = list(data.columns[:-1])
res = sm.OLS(train["target"], sm.add_constant(train[features])).fit()
frame = res.get_prediction(sm.add_constant(val[features])).summary_frame(alpha=0.05)

for label, low, high in [("CI of the mean", "mean_ci_lower", "mean_ci_upper"),
                         ("prediction interval", "obs_ci_lower", "obs_ci_upper")]:
    inside = val["target"].between(frame[low], frame[high])
    print(f"{label:<20} holds {inside.sum():2d} of {len(val)} rows, "
          f"average width {(frame[high] - frame[low]).mean():.1f}")
thirds = pd.qcut(frame["mean"], 3, labels=["low", "middle", "high"])
error = val["target"] - frame["mean"]
print("validation error std by predicted value:",
      error.groupby(thirds, observed=True).std().round(1).to_dict())
print("lowest lower end of a prediction interval:", round(frame["obs_ci_lower"].min(), 1))
```
```output
CI of the mean       holds 25 of 66 rows, average width 43.2
prediction interval  holds 66 of 66 rows, average width 224.3
validation error std by predicted value: {'low': 32.5, 'middle': 52.3, 'high': 56.5}
lowest lower end of a prediction interval: -73.9
```

- The CI of the mean holds only 25 of 66 rows. That is **expected**: it was never about single patients.
- The prediction interval holds **all 66**. About 95% (around 63 rows) is the aim. This validation split is easy (Day 7), and 66 rows are few.
- It is **very wide** (about 224 points). The model is far from precise for one patient.
- On validation too, the errors spread **less** for low predictions. One width for everyone is too wide for some and may be too narrow for others.
- Some lower ends are **below 0** (down to −73.9), although no training target is below 25. A straight-line model does not know such limits.

**Quick check:** which interval would you show to one patient?

**Interview answer:**
> "A confidence interval is for the average response, a prediction interval is for one new observation. The prediction interval is wider because it includes the individual noise."

---

## 13. Improve: the ladder

| Version | Change |
|---|---|
| V1 | raw: all 10 features |
| V2 | drop collinear features: remove the highest VIF, one at a time, until all are below 5 |
| V3 | V2 and predict **log(target)**; turn predictions back with `exp` |
| V4 | V2 and add a **polynomial term**, `bmi²` (chosen before scoring: `bmi` has the strongest training r). Day 14 teaches this fully |

```python
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
data["bmi_sq"] = (data["bmi"] - 26) ** 2             # 26: a round number near typical BMI
order = np.random.default_rng(42).permutation(442)
train, val = data.iloc[order[:309]], data.iloc[order[309:375]]
all_ten = [c for c in data.columns if c not in ("target", "bmi_sq")]

def vifs(columns):
    X = sm.add_constant(train[columns]).values
    return {c: variance_inflation_factor(X, i) for i, c in enumerate(columns, start=1)}

kept = all_ten.copy()
while max(vifs(kept).values()) >= 5:
    worst = max(vifs(kept), key=vifs(kept).get)
    print(f"drop {worst} (VIF {vifs(kept)[worst]:.1f})")
    kept.remove(worst)

print(f"\n{'version':<16}{'val RMSE':>9}{'val MAE':>9}{'max VIF':>9}{'BP p':>8}{'JB p':>9}{'s5 SE':>8}")
for name, columns, use_log in [("V1 raw", all_ten, False), ("V2 drop", kept, False),
                               ("V3 V2 + log y", kept, True), ("V4 V2 + bmi^2", kept + ["bmi_sq"], False)]:
    y = np.log(train["target"]) if use_log else train["target"]
    res = sm.OLS(y, sm.add_constant(train[columns])).fit()
    pred = res.predict(sm.add_constant(val[columns]))
    if use_log:
        smear = np.exp(res.resid).mean()
        smeared = np.sqrt(np.mean((val["target"] - np.exp(pred) * smear) ** 2))
        pred = np.exp(pred)
    error = val["target"] - pred
    se = f"{res.bse['s5']:8.1f}" if not use_log else f"{'(log)':>8}"
    print(f"{name:<16}{np.sqrt(np.mean(error ** 2)):>9.2f}{np.abs(error).mean():>9.2f}"
          f"{max(vifs(columns).values()):>9.1f}{het_breuschpagan(res.resid, res.model.exog)[1]:>8.3f}"
          f"{jarque_bera(res.resid)[1]:>9.6f}{se}")
    if use_log:
        print(f"{'':<16}V3 with 'smearing' factor {smear:.3f}: val RMSE {smeared:.2f}")
```
```output
drop s1 (VIF 59.7)
drop s4 (VIF 7.5)

version          val RMSE  val MAE  max VIF    BP p     JB p   s5 SE
V1 raw              48.53    39.24     59.7   0.030 0.461954    20.2
V2 drop             48.67    38.83      1.5   0.028 0.388424     7.8
V3 V2 + log y       52.30    40.70      1.5   0.095 0.000026   (log)
                V3 with 'smearing' factor 1.084: val RMSE 55.66
V4 V2 + bmi^2       48.71    39.63      2.0   0.003 0.472462     7.8
```

| Step | What really happened |
|---|---|
| V1 → V2 | validation RMSE about the **same** (48.53 → 48.67). But the weights are much **steadier**: the SE of `s5` fell from 20.2 to 7.8. Good for **explaining** |
| V2 → V3 | **worse**: RMSE rose to 52.30. The residuals are now **clearly not normal**. The BP p-value rose above 0.05, but one better number does not pay for the rest. We **reject** V3 |
| V2 → V4 | about the **same** RMSE (48.71), and the BP p-value got **smaller** (0.003): even **more** evidence of unequal variance. No reason to keep it |

**No step improved the validation score in a clear way.** That is a real and useful result. Checking assumptions mainly tells you **how much to trust** a model.
A transform is a **tool to test**, not a cure. It helped the funnel in the food data, and it hurt here.

Two traps with a log target:
- Do **not** compare its R² or AIC with a raw-target model. The targets are different. Compare errors **in the original units**.
- `exp(predicted log)` estimates something nearer the **median** than the mean. The **smearing** factor (the average of `exp(residual)`) corrects toward the mean. It assumes similar residual spread everywhere, and here it made validation RMSE even worse.

**Quick check:** after a log transform, R² went from 0.48 to 0.60. Is the model better?

**Interview answer:**
> "I check diagnostics after every change and compare errors in the original units on validation data. A transform that fixes one assumption can break another."

---

## 14. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `sm.OLS(y, X).fit()` | regression with a full report | you need SEs, p-values, intervals | `y` comes **first**; add the constant yourself |
| `sm.add_constant` | adds the column of 1s | before `sm.OLS` | on one row it may think a column is already constant: use `has_constant="add"` |
| `.get_robustcov_results("HC3")` | robust standard errors | unequal variance | does not fix a wrong model |
| `variance_inflation_factor` | VIF of one column | checking collinearity | pass the matrix **with** the constant (safe in every version) |
| `sm.qqplot` | Q–Q plot | checking normality | use `fit=True, line="45"` to compare with the line |
| `het_breuschpagan`, `jarque_bera`, `durbin_watson` | diagnostic tests | support for the plots | large samples flag tiny problems; small samples miss big ones |
| `scipy.stats` | t, chi-square, ANOVA | comparing groups | check each test's assumptions |
| `sklearn.LinearRegression` | prediction | machine learning pipelines | gives **no** p-values or SEs |

---

## 15. Summary

| Idea | One line |
|---|---|
| p-value | how surprising the data is **if H₀ is true** |
| SE | how much a weight varies from sample to sample |
| t, CI | `t = ŵ / SE`; `ŵ ± t* × SE` |
| F-test | are all slopes zero? |
| LINE | linearity, independence, normal errors, equal variance |
| VIF | `1 / (1 − R²ⱼ)`: collinearity inflates variance |
| Test family | z, t, chi-square, ANOVA: H₀ → statistic → p |
| CI vs prediction interval | average response vs one new row |
| Diabetes | 4 features significant; mild unequal variance; no ladder step clearly better |

**Done when:** you can read an OLS table line by line, aloud, without the table in section 6.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
