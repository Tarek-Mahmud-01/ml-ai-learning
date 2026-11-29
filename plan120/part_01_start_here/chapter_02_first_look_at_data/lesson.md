# Day 2: First look at data (EDA and basic statistics)

> **How to study:** read **one section**, answer its **Quick check**, then stop and rest.
> You do not need to finish everything in one sitting.

| Section | Topic |
|---|---|
| 1 | What is EDA? |
| 2 | The first look |
| 3 | Types of data |
| 4 | Data quality |
| 5 | Centre: mean, median, mode |
| 6 | Spread: variance, standard deviation, IQR |
| 7 | Shape and charts |
| 8 | Outliers |
| 9 | Population, sample and the Central Limit Theorem |
| 10 | Libraries |
| 11 | From findings to decisions |

## Opening: a story

A restaurant manager gives you a file of bills and says, "Tell me about our customers."
You do not build a model. First you **look**. How many rows? Is anything missing? What is a normal bill?
Are there very large bills? This first look is today's lesson.

**Run the code in this lesson from the chapter folder:**

```text
cd "plan120\part_01_start_here\chapter_02_first_look_at_data"
```

---

## 1. What is EDA?

### Definition
**EDA (Exploratory Data Analysis)** means **studying data with numbers and charts, to understand it,
find problems and get ideas, before you decide on a model.**

### Why and when
| Question | Answer |
|---|---|
| **Why?** | A model trained on wrong data can give wrong results without any error message |
| **When?** | After you know the question, and before modelling. You come back to it after errors too |
| **Who?** | You. Libraries calculate, but **you** decide what a number means |

### Seven steps
```text
1. know the question
2. look at rows and columns
3. check the data type of each column
4. check data quality
5. describe: centre, spread, shape
6. draw charts and study unusual values
7. write findings and decisions
```

> **When you build a model:** split the data first. Use the **training data** to make modelling choices.
> Basic quality checks (types, impossible values) are needed for every part. Do not use test results to choose.

**Interview answer:** "EDA is exploring data with statistics and charts to understand it and find
problems before modelling."

**Quick check:** why should you look at data before you train a model?

---

## 2. The first look

We use `tips.csv`: restaurant bills.

```python
import pandas as pd

tips = pd.read_csv("datasets/tips.csv")
print(tips.shape)
print(tips.head(3).to_string())
```
```output
(244, 7)
   total_bill   tip     sex smoker  day    time  size
0       16.99  1.01  Female     No  Sun  Dinner     2
1       10.34  1.66    Male     No  Sun  Dinner     3
2       21.01  3.50    Male     No  Sun  Dinner     3
```

| Code | Question it answers |
|---|---|
| `shape` | How many rows and columns? Here: 244 rows, 7 columns |
| `head(3)` | What do the first 3 rows look like? |

**Always ask: what does one row mean?** Here, one row looks like **one restaurant bill**.
`size` is the number of people in the group. In a real project, confirm this with the data owner.

**Quick check:** which command tells you the number of columns?

---

## 3. Types of data

The type decides **which calculation makes sense**.

| Type | Simple meaning | Example | Useful summary |
|---|---|---|---|
| **Numeric, continuous** | Measured; can have decimals | `total_bill` | mean, median, spread |
| **Numeric, discrete** | Counted | `size` (1, 2, 3 people) | median, counts |
| **Categorical, nominal** | Names with **no order** | `day of week` as a label, `smoker` | counts, percentages |
| **Categorical, ordinal** | Names **with an order** | small, medium, large | counts; median level |
| **Date-time** | A time | order date | range, trend over time |
| **Text** | Free words | a review | length, common words |

> Days of the week have a calendar order. Whether you use that order depends on your question.

```python
print(tips.dtypes.to_string())
```
```output
total_bill    float64
tip           float64
sex            object
smoker         object
day            object
time           object
size            int64
```

| pandas type | Usually means |
|---|---|
| `float64` | number with decimals |
| `int64` | whole number |
| `object` | usually text (it can also hold mixed values) |

### A trap: numbers that are really categories
In the diabetes data, `sex` is stored as `1.0` and `2.0`. The computer sees numbers. But they are **codes for
two groups**. "Average sex = 1.47" does **not** describe a person. Treat it as a category.

> **Remember:** the stored type (`dtype`) and the **meaning** of a column can be different.

**Interview question:** "Is a postcode numeric?"
**Answer:** "It may look like a number, but it is a category. Adding or averaging postcodes has no meaning."

**Quick check:** what type is `size`? What type is `smoker`?

---

## 4. Data quality

### 4.1 Missing values
```python
titanic = pd.read_csv("datasets/titanic.csv")
missing_percent = titanic.isna().mean() * 100
print(missing_percent[missing_percent > 0].round(2).to_string())
```
```output
age            19.87
embarked        0.22
deck           77.22
embark_town     0.22
```

**Equation**
```text
missing % = (number of missing values / number of rows) × 100
```
For `age`: `177 / 891 × 100 = 19.87%`.

`isna()` gives `True` for a missing value. `True` counts as 1, so the **mean** of True/False is the **share** of True.

**Before you fill or delete, ask why the value is missing.** Compare groups:

```python
by_class = titanic.groupby("pclass")["age"].apply(lambda s: s.isna().mean() * 100)
print(by_class.round(1).to_string())
```
```output
pclass
1    13.9
2     6.0
3    27.7
```

Age is missing much more often in class 3. So the missing values are **not spread evenly** across classes.
This does not tell us the cause.

| Choice | When it may be reasonable | Risk |
|---|---|---|
| Delete rows | Very few are missing and removal does not bias the data | You lose data; groups may change |
| Delete the column | Much is missing and it does not help | You may lose a useful signal |
| Fill (**impute**) with median or mode | You need a simple, clear method | It makes the values look less varied |
| Add a "was missing" column | Being missing may carry information | It may learn a data-collection habit |

When modelling, **learn the fill value from training data only**. Otherwise you leak information.

### 4.2 Duplicate rows
```python
print("tips duplicates:", tips.duplicated().sum())
print("titanic duplicates:", titanic.duplicated().sum())
```
```output
tips duplicates: 1
titanic duplicates: 107
```

`duplicated()` counts rows that **repeat an earlier row** in all columns.

> **Careful:** these files have **no ID column**. Two people can have the same values.
> Two equal rows are a **question**, not proof of an error. Do not delete them without a reason.

### 4.3 Other checks
| Check | Example of a problem |
|---|---|
| Impossible values | age = −5; a bill below zero |
| Constant column | every row has the same value, so it cannot separate rows |
| Different spellings | `Male`, `male`, `M` |
| Wrong type | a number stored as text |
| Units | some weights in grams, others in kilograms |

**Interview question:** "How do you handle missing values?"
**Answer:** "First I measure how much is missing and where, and ask why. Then I choose to remove or impute,
and I learn imputation values from training data only. I check the effect on validation data."

**Quick check:** 50 of 200 values are missing. What is the missing percentage?

---

## 5. Centre: what is a typical value?

We use five numbers: `2, 4, 4, 6, 9`.

| Measure | Meaning | Equation or rule | Here |
|---|---|---|---|
| **Mean** | The balance point | `x̄ = Σx / n` | `25 / 5 = 5` |
| **Median** | The middle value after sorting | middle (with an even count: average of the two middle values) | `4` |
| **Mode** | The most frequent value | count each value | `4` |
| **Trimmed mean** | Mean after cutting some of the lowest and highest values | cut both ends, then average | see below |

### One strange value
Change `9` to `90`: `2, 4, 4, 6, 90`.

| | Before | After |
|---|---|---|
| Mean | 5 | **21.2** (moved a lot) |
| Median | 4 | **4** (did not move) |

The median is **robust**: a few extreme values change it little.

**Trimmed mean:** cut the lowest and the highest value from `2, 4, 4, 6, 90`. Left: `4, 4, 6`.
Mean = `14 / 3 = 4.67`.

### When to use which
| Situation | Good first choice | Why |
|---|---|---|
| Roughly symmetric data, no strong outliers | Mean | Uses every value |
| Skewed data, such as income | Median | Shows the middle person |
| A category, such as the day | Mode | You cannot average names |
| You need the **total** (budget = mean × count) | Mean | The median does not give the total |

### On real data
```python
bill = tips["total_bill"]
print(f"mean   {bill.mean():.2f}")
print(f"median {bill.median():.2f}")
print(tips["day"].value_counts().to_string())
```
```output
mean   19.79
median 17.80
day
Sat     87
Sun     76
Thur    62
Fri     19
```
The mean is higher than the median. Some large bills pull the mean up. The **mode** of `day` is `Sat`.

**Interview question:** "Mean or median: which do you report?"
**Answer:** "It depends on the question and the shape. For skewed data I report the median as the typical
value. If the total matters, I also report the mean. Often I show both."

**Quick check:** for `1, 3, 5, 7, 100`, find the mean and the median.

---

## 6. Spread: how different are the values?

Two groups can have the **same mean** but be very different: `5, 5, 5` and `0, 5, 10`.

### 6.1 Variance, step by step
Data: `2, 4, 4, 6, 9` (mean 5).

| x | x − mean | (x − mean)² |
|---|---|---|
| 2 | −3 | 9 |
| 4 | −1 | 1 |
| 4 | −1 | 1 |
| 6 | 1 | 1 |
| 9 | 4 | 16 |
| **sum** | **0** | **28** |

```text
population variance  σ² = 28 / n     = 28 / 5 = 5.6
sample variance      s² = 28 / (n−1) = 28 / 4 = 7
sample standard deviation  s = √7 = 2.65
```

- We **square** because the plain differences always add to 0.
- **Variance** has squared units (dollars²).
- **Standard deviation (std)** is the square root, so it has the **same unit** as the data.
  Think of it as the **typical size of the distance from the mean** (it is not the simple average distance).

> **Link to Day 1:** population variance is the MSE when you predict the **mean** for every row.

### 6.2 Why divide by n − 1?
Usually we have a **sample** and want the variance of the **whole population**.
We measure distances from the **sample mean**. The sample mean is the point **closest** to the sample values
(you proved this on Day 1). So the distances look a little **too small**. Dividing by `n − 1` corrects this.

Let us test it. Treat the 244 bills as the whole population. Take 100,000 random samples of 5 bills.

```python
import numpy as np

values = bill.to_numpy()
rng = np.random.default_rng(42)
samples = rng.choice(values, size=(100_000, 5), replace=True)
print(f"true population variance   {values.var():.2f}")
print(f"average when we divide n   {samples.var(axis=1, ddof=0).mean():.2f}")
print(f"average when we divide n-1 {samples.var(axis=1, ddof=1).mean():.2f}")
```
```output
true population variance   78.93
average when we divide n   63.20
average when we divide n-1 79.00
```
Dividing by `n` is too small on average. Dividing by `n − 1` is very close to the truth.
(This makes the **variance** estimate unbiased for independent random samples. It does not make `s` exactly unbiased.)

> **Library trap:** NumPy `var()` and `std()` divide by `n` by default (`ddof=0`).
> pandas divides by `n − 1` (`ddof=1`). `ddof` means "delta degrees of freedom": we divide by `n − ddof`.

### 6.3 Quartiles and IQR
**Quartiles** cut sorted data into four parts.

| Name | Meaning |
|---|---|
| **Q1** (25th percentile) | about 25% of values are at or below it |
| **Q2** | the median |
| **Q3** (75th percentile) | about 75% of values are at or below it |

```text
IQR = Q3 − Q1          (the width of the middle half)
```

```python
q1, q3 = bill.quantile([0.25, 0.75])
print(f"Q1 {q1:.2f}  Q3 {q3:.2f}  IQR {q3 - q1:.2f}")
print(f"std {bill.std():.2f}")
```
```output
Q1 13.35  Q3 24.13  IQR 10.78
std 8.90
```
(There are several ways to calculate quartiles. Different tools can give slightly different answers.)

| Use | When |
|---|---|
| **Std** | With the mean; data without strong skew or extreme values is easiest to read |
| **IQR** | With the median; skewed data or outliers |
| **Range** (max − min) | A quick limit check; one value can change it completely |

**Interview question:** "Why do we divide by n − 1 for sample variance?"
**Answer:** "We use the sample mean, which is calculated from the same data. This makes squared distances
too small on average. Dividing by n − 1 corrects the bias for independent random samples."

**Quick check:** for `1, 2, 3`, find the sample variance.

---

## 7. Shape and charts

### 7.1 Skewness
| Shape | What you see | Often (not always) |
|---|---|---|
| **Symmetric** | both sides look similar | mean ≈ median |
| **Right-skewed** (positive) | a long tail to the **right** (large values) | mean > median |
| **Left-skewed** (negative) | a long tail to the **left** | mean < median |

> The **tail** gives the name, not the big hill.

**Equation (idea)**
```text
skewness = average of ((x − mean) / std)³
```
Cubing keeps the sign. Large values far on the right make the result positive.

```python
from scipy import stats

print(f"pandas skew {bill.skew():.3f}")
print(f"scipy skew  {stats.skew(bill):.3f}")
```
```output
pandas skew 1.133
scipy skew  1.126
```
The bill is **right-skewed**. The two tools differ a little because pandas applies a small-sample correction
and SciPy does not by default. Always check how a tool calculates.

### 7.2 Charts
Create the charts:
```text
..\..\..\venv\Scripts\python.exe make_plots.py
```

**Histogram:** puts values into ranges (**bins**) and counts each range. Use it to see the **shape**.

![Histogram of total bill](plots/bill_histogram.png)

**Box plot:** a short summary picture.

![Box plot of total bill](plots/bill_boxplot.png)

| Part of the box plot | Meaning |
|---|---|
| Left edge of the box | Q1 |
| Line inside the box | Median |
| Right edge of the box | Q3 |
| Lines outside ("whiskers") | Reach the furthest values within 1.5 × IQR of the box |
| Separate dots | Values outside that limit |

| Chart | Use it for |
|---|---|
| Histogram | The shape of one numeric column |
| Box plot | Comparing centre and spread, also between groups |
| Bar chart | Counts of categories |
| Scatter plot | The relation between two numeric columns (Day 3) |
| Line chart | Change over time |

> Always look at a chart. Very different datasets can have the same mean and std.

### 7.3 What does skew do to a model?
It depends on the model. In linear models, rare large values can have a strong effect. A **log transform**
(`log(x)` for positive values) can shorten a long right tail. Tree models care mostly about the **order**
of input values. Test any change on validation data. Linear regression does **not** require its inputs
to be normally distributed.

**Quick check:** the mean is 80 and the median is 50. Which skew do you **suspect**? How will you check?

---

## 8. Outliers

An **outlier** is a value **far from most of the others**. It is **not automatically wrong**.

### 8.1 The IQR rule
```text
low limit  = Q1 − 1.5 × IQR
high limit = Q3 + 1.5 × IQR
```
For the bills: `13.35 − 16.17 = −2.82` and `24.13 + 16.17 = 40.30`.

```python
q1, q3 = bill.quantile([0.25, 0.75])
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"limits {low:.2f} to {high:.2f}")
print("outliers:", ((bill < low) | (bill > high)).sum())
```
```output
limits -2.82 to 40.30
outliers: 9
```

### 8.2 z-score
```text
z = (x − mean) / std
```
It says **how many standard deviations** a value is from the mean.

```python
z = (bill - bill.mean()) / bill.std()
print(f"largest bill {bill.max():.2f}  z = {z.max():.2f}")
```
```output
largest bill 50.81  z = 3.48
```

A common rule of thumb is to check values with `|z| > 3`. Careful: extreme values change the mean and std,
so they can **hide** themselves. The rule also reads best when data is roughly bell-shaped.

### 8.3 What to do
```text
find → investigate → decide → write down the reason
```

| What you find | Possible action |
|---|---|
| A typing or unit error you can confirm | Correct it |
| An impossible value you cannot correct | Mark it as missing |
| A real but rare value | **Keep it**; consider a robust method or a transform |

A bill of 50.81 can be a real large group. **Do not delete it just because a rule marked it.**

**Interview question:** "How do you treat outliers?"
**Answer:** "I detect them with charts and rules such as IQR. Then I investigate. I correct confirmed errors,
and keep real values unless I have a clear reason. I compare the result with and without the change."

**Quick check:** Q1 = 10 and Q3 = 20. What are the two limits?

---

## 9. Population, sample and the Central Limit Theorem

### 9.1 Words
| Word | Meaning | Example |
|---|---|---|
| **Population** | Everyone or everything you want to know about | all bills of the restaurant |
| **Sample** | The part you actually have | the bills in the file |
| **Sampling bias** | The way of choosing favours some cases | collecting only weekend bills |

A **large biased sample is still biased**. More rows do not fix a bad way of collecting them.

### 9.2 Standard error
If you take another sample, the mean will be a little different. The **standard error (SE)** tells how much
the **sample mean** usually varies.

```text
SE of the mean ≈ s / √n
```

| | Describes |
|---|---|
| **Standard deviation** | how different the **individual values** are |
| **Standard error** | how uncertain the **sample mean** is |

To make the SE **half** as big, you need **4 times** as many rows.

### 9.3 Central Limit Theorem (CLT)
**Simple statement:** take many independent random samples of size `n` from a population with a finite variance.
As `n` grows, the distribution of the **sample means** becomes closer to a **normal** (bell) shape,
even if the original data is not normal.

The CLT does **not** say that your raw data becomes normal.

```python
rng = np.random.default_rng(42)
for n in (2, 5, 30, 100):
    means = rng.choice(values, size=(10_000, n), replace=True).mean(axis=1)
    expected = values.std() / np.sqrt(n)
    print(f"n={n:>3}  average {means.mean():.2f}  spread {means.std():.2f}"
          f"  expected {expected:.2f}  skew {stats.skew(means):.2f}")
```
```output
n=  2  average 19.80  spread 6.28  expected 6.28  skew 0.76
n=  5  average 19.81  spread 3.99  expected 3.97  skew 0.49
n= 30  average 19.77  spread 1.61  expected 1.62  skew 0.20
n=100  average 19.78  spread 0.88  expected 0.89  skew 0.11
```

![Sample means for n = 2, 5, 30 and 100](plots/clt.png)

**Read the result:**
1. The average of the means stays near the population mean, 19.79.
2. The spread gets **smaller** as `n` grows, close to `σ / √n`.
3. The skew moves toward **0**: the shape becomes more like a bell.

There is **no magic number**. "n = 30" is only a rough habit. Strongly skewed data may need much more.

**Interview question:** "Explain the CLT."
**Answer:** "For many independent samples from a population with finite variance, the distribution of the
sample mean approaches a normal distribution as the sample size grows, even when the data is not normal."

**Quick check:** `s = 10` and `n = 100`. What is the standard error?

---

## 10. Libraries

| Library | What it is | Why / when | When not |
|---|---|---|---|
| **pandas** | Tables with column names | Load, inspect, group, find missing values | Heavy number-only algorithms |
| **NumPy** | Fast arrays | Maths from scratch, random sampling | Mixed tables with names |
| **SciPy** (`scipy.stats`) | Statistics functions | Skewness and other statistics | Simple means (pandas is enough) |
| **Matplotlib** | Basic charts | Full control of a chart | When one quick pandas plot is enough |
| **seaborn** | Statistical charts on top of Matplotlib | Quick charts with groups | When you need very special drawing |

You may also hear about **Polars** (a fast table library) and **Plotly** (interactive charts). You do not need
them today.

---

## 11. From findings to decisions

A number is useful only when it leads to a **decision** or a **next question**.

| Finding | What it may mean | Next step |
|---|---|---|
| Bill: mean 19.79 > median 17.80, skew 1.13 | A tail of large bills | Report the median as typical; keep the mean for totals |
| 9 bills above the IQR limit | Unusual, not proven wrong | Investigate; do not delete automatically |
| `deck` is 77% missing | Little information about deck | Study it; consider dropping it or marking "missing" |
| `age` missing more in class 3 | Missingness differs between groups | Check bias; do not delete rows blindly |
| 107 repeated Titanic rows | No ID, so unknown | Ask the data owner |
| `sex` stored as 1 and 2 | A category stored as a number | Treat it as a category |

### Your EDA report
Write one page in [eda_report.md](eda_report.md).

---

## Summary
```text
EDA        →  understand the data before deciding on a model
Types      →  the meaning decides the calculation
Quality    →  missing, duplicates, impossible values: investigate first
Centre     →  mean (uses all values), median (robust), mode (categories)
Spread     →  std with mean, IQR with median
n − 1      →  corrects the bias of sample variance
Shape      →  the tail names the skew; always draw a chart
Outlier    →  find, investigate, decide
CLT        →  sample means become more bell-shaped as n grows
```

**Next:** [dataset_practice.md](dataset_practice.md), then [practice.py](practice.py),
then [interview_notes.md](interview_notes.md).
