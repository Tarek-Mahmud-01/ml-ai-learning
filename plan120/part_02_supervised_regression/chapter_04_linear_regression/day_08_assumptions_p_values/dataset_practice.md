# Day 8 — Practice by topic with real datasets

[← Day page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this day folder.

| Dataset | One row is... | From |
|---|---|---|
| diabetes | one patient | built into scikit-learn (Day 1 split, training rows only) |
| `datasets/tips.csv` | one restaurant bill | seaborn example data (the same file as Day 3) |
| `datasets/titanic.csv` | one passenger | seaborn example data (the same file as Day 2) |

---

## Lesson 1 — What a p-value counts (a coin simulation)
**Predict:** a **fair** coin is flipped 10 times, and you repeat this 100,000 times. How often do you see 9 or more heads, or 9 or more tails?

```python
import numpy as np

rng = np.random.default_rng(0)
heads = rng.binomial(n=10, p=0.5, size=100_000)       # heads in each experiment
extreme = np.mean((heads >= 9) | (heads <= 1))
print("share of fair-coin experiments this extreme:", round(extreme, 4))
print("exact value 22 / 1024:                      ", round(22 / 1024, 4))
```

<details><summary>Check after you try</summary>

The simulation gives a share close to **0.0215**. This **is** the meaning of the p-value: how often a world where H₀ is true produces data this extreme.
The coin in this simulation was fair every time. So even a fair coin sometimes looks "significant".
</details>

---

## Lesson 2 — Formula SE or bootstrap SE? (diabetes)
**Predict:** will the standard error from the formula be close to the spread of the weight over 1,000 bootstrap re-samples?

```python
import numpy as np
import statsmodels.api as sm
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
X = sm.add_constant(train.drop(columns="target")).to_numpy()
y = train["target"].to_numpy()
names = ["const", *data.columns[:-1]]
res = sm.OLS(y, X).fit()

rng = np.random.default_rng(0)
weights = []
for _ in range(1_000):
    rows = rng.integers(0, 309, 309)                  # re-sample rows with repeats
    weights.append(np.linalg.lstsq(X[rows], y[rows], rcond=None)[0])
spread = np.std(weights, axis=0, ddof=1)
for name in ["bmi", "bp", "s1", "s5"]:
    i = names.index(name)
    print(f"{name:<4}formula SE {res.bse[i]:7.3f}   bootstrap SE {spread[i]:7.3f}")
```

<details><summary>Check after you try</summary>

They are **close** for all four (for example `bmi`: about 0.89 by formula and about 0.88 by bootstrap).
The bootstrap does not use the formula. It copies the idea "what if we had another sample?"
Two different methods agree, which gives more trust in the SEs here. It still assumes that rows are independent.
</details>

---

## Lesson 3 — Many tests give false alarms (diabetes)
**Predict:** add 20 columns of **pure random numbers** to the model. How many will get p < 0.05?

```python
import numpy as np
import statsmodels.api as sm
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True, scaled=False).frame
train = data.iloc[np.random.default_rng(42).permutation(442)[:309]]
X = train.drop(columns="target").copy()
rng = np.random.default_rng(0)
for k in range(20):
    X[f"noise{k}"] = rng.normal(size=309)
res = sm.OLS(train["target"], sm.add_constant(X)).fit()

noise = res.pvalues.filter(like="noise")
print("noise columns with p < 0.05:", noise[noise < 0.05].round(3).to_dict())
print("R squared:", round(res.rsquared, 3), " adjusted:", round(res.rsquared_adj, 3))
```

<details><summary>Check after you try</summary>

**2 of the 20** random columns look "significant" (`noise4` and `noise5`). With α = 0.05 you **expect** about 1 false alarm in 20 on average, so 2 is not strange.
R² rose from 0.486 to 0.523 although the new columns are useless. Adjusted R² rose much less (0.469 to 0.472), and here it still went **up** a little. It is a penalty, not a guarantee.
</details>

---

## Lesson 4 — Read a small OLS table (tips)
**Predict:** in `tip ~ total_bill + size`, which feature will have a p-value below 0.05?

```python
import pandas as pd
import statsmodels.api as sm

tips = pd.read_csv("datasets/tips.csv")
res = sm.OLS(tips["tip"], sm.add_constant(tips[["total_bill", "size"]])).fit()
table = pd.DataFrame({"coef": res.params, "std err": res.bse, "t": res.tvalues, "p": res.pvalues})
table[["CI low", "CI high"]] = res.conf_int()
print(table.round(4).to_string())
print("R squared:", round(res.rsquared, 3), " F p-value:", f"{res.f_pvalue:.1e}")
```

<details><summary>Check after you try</summary>

`total_bill` (weight about 0.093) has a very small p-value. `size` (about 0.19) has p about **0.025**: smaller than 0.05, but much weaker evidence.
Its interval starts just above 0. R² is 0.468.
Reading for `total_bill`: "For the same group size, one more money unit on the bill goes with a tip about 0.09 higher."
Wait before you trust these numbers: lesson 5 checks an assumption.
</details>

---

## Lesson 5 — Check the funnel (tips)
**Predict:** do the tip errors have the same spread for small and large bills? What happens with the log of both money columns?

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

tips = pd.read_csv("datasets/tips.csv")
bill_third = pd.qcut(tips["total_bill"], 3, labels=["small", "middle", "large"])
for label, y, X in [
    ("raw", tips["tip"], tips[["total_bill", "size"]]),
    ("log", np.log(tips["tip"]), tips[["size"]].assign(log_bill=np.log(tips["total_bill"]))),
]:
    X = sm.add_constant(X)
    res = sm.OLS(y, X).fit()
    robust = res.get_robustcov_results(cov_type="HC3")
    print(label, "Breusch-Pagan p:", f"{het_breuschpagan(res.resid, res.model.exog)[1]:.2g}")
    print("  residual std by bill size:", res.resid.groupby(bill_third, observed=True).std().round(3).to_dict())
    print("  usual SE: ", res.bse.round(4).to_dict())
    print("  robust SE:", dict(zip(X.columns, robust.bse.round(4).tolist())))
```

<details><summary>Check after you try</summary>

In the raw model the spread **grows** with the bill, and the Breusch–Pagan p-value is tiny: unequal variance.
After the log, the spreads are **much more alike**, and the test no longer gives clear evidence of unequal variance.
Robust SEs in the raw model are **larger** than the usual ones. So the usual table was too sure of itself.
</details>

---

## Lesson 6 — VIF uses only the features (tips)
**Predict:** `total_bill` and `size` have r = 0.6. Will their VIF be large?

```python
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

tips = pd.read_csv("datasets/tips.csv")
X = sm.add_constant(tips[["total_bill", "size"]])
r = tips["total_bill"].corr(tips["size"])
print("r:", round(r, 3))
print("VIF from the formula 1 / (1 - r^2):", round(1 / (1 - r ** 2), 3))
for i, name in enumerate(["total_bill", "size"], start=1):
    print(name, round(variance_inflation_factor(X.values, i), 3))
```

<details><summary>Check after you try</summary>

No. The VIF is only about **1.56**. With just **two** features, `R²ⱼ` is `r²`, so you can check the formula.
A correlation of 0.6 inflates the SE by only about √1.56 ≈ 1.25.
</details>

---

## Lesson 7 — Pick the test (tips and titanic)
**Predict:** name the test for each question before you run the code.
A. Are dinner bills different from lunch bills on average?
B. Are `sex` and survival linked on the Titanic?
C. Does the average passenger age differ between the three classes?

```python
import pandas as pd
from scipy import stats

tips = pd.read_csv("datasets/tips.csv")
dinner = tips.loc[tips["time"] == "Dinner", "total_bill"]
lunch = tips.loc[tips["time"] == "Lunch", "total_bill"]
a = stats.ttest_ind(dinner, lunch, equal_var=False)
print(f"A: means {dinner.mean():.2f} and {lunch.mean():.2f}, t {a.statistic:.2f}, p {a.pvalue:.1e}")

titanic = pd.read_csv("datasets/titanic.csv")
b = stats.chi2_contingency(pd.crosstab(titanic["sex"], titanic["survived"]))
print(f"B: chi2 {b.statistic:.1f}, p {b.pvalue:.1e}")

ages = titanic.dropna(subset=["age"])
c = stats.f_oneway(*[g["age"] for _, g in ages.groupby("pclass")])
print(f"C: rows with age {len(ages)} of {len(titanic)}, F {c.statistic:.1f}, p {c.pvalue:.1e}")
```

<details><summary>Check after you try</summary>

A is a **t-test** (two means). B is a **chi-square** test (two categories). C is **ANOVA** (three means).
All three give small p-values. A small p-value says the difference is hard to explain by chance alone. It does not tell you **why**, and not how big or important it is. Look at the means and counts too.
In C, only passengers with a known age are used. On Day 2 you saw that age is missing more often in class 3. That can bias the comparison (Day 9).
</details>

---

## Final task — answer a manager
A manager shows a model of tips and says: **"The p-value for `smoker` is 0.68, so we have proved that smoking has no effect on tips."**

Write 4 sentences:
1. What does a p-value of 0.68 mean?
2. Why is "proved no effect" wrong?
3. What would you look at as well as the p-value?
4. Why can this data not show an **effect** of smoking at all?

Put your answer in [results_log.md](results_log.md).
