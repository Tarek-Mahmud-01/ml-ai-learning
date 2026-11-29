# Day 2 dataset practice: topic by topic

**Rule:** first **guess**, then run, then explain in **one sentence**. Look at the answers only after you try.

Work in the chapter folder. Start Python by typing `..\..\..\venv\Scripts\python.exe`, and leave it with `exit()`.

All datasets are real public datasets that come with the seaborn library: `penguins`, `titanic`, `tips`.

---

## Lesson 1: First look (penguins) — lesson section 2
```python
import pandas as pd
p = pd.read_csv("datasets/penguins.csv")
print(p.shape)
print(p.head().to_string())
```
1. How many rows and columns?
2. What does one row seem to mean?

## Lesson 2: Types of data (penguins) — section 3
```python
print(p.dtypes.to_string())
print(p["species"].value_counts())
```
1. Which columns are categories?
2. Is `body_mass_g` continuous or discrete? Why?
3. What is the mode of `species`?

## Lesson 3: Missing values (penguins) — section 4
```python
print((p.isna().mean() * 100).round(2))
print(p[p.isna().any(axis=1)].to_string())
```
1. Which column is missing most often?
2. Are there rows where **all four body measurements** are missing?
3. Would you delete every row with any missing value? Why or why not?

## Lesson 4: Centre (penguins) — section 5
```python
print(p["body_mass_g"].mean(), p["body_mass_g"].median())
print(p.groupby("species")["body_mass_g"].agg(["count", "mean", "median"]).round(1))
```
1. Is the overall mean above or below the overall median?
2. Does any species have a "typical weight" close to the overall mean?
3. Why can **one** average for all penguins mislead?

## Lesson 5: Spread (penguins) — section 6
```python
g = p.groupby("species")["body_mass_g"]
print(g.std().round(1))
print(g.quantile(0.75) - g.quantile(0.25))
```
1. Which species varies the most by std? By IQR?
2. The overall std is about 802 g. Why is it bigger than the std inside each species?

## Lesson 6: Skew and outliers (titanic fare) — sections 7 and 8
```python
t = pd.read_csv("datasets/titanic.csv")
fare = t["fare"]
print(fare.describe().round(2))
print(round(fare.skew(), 2))
q1, q3 = fare.quantile([0.25, 0.75])
high = q3 + 1.5 * (q3 - q1)
print(round(high, 2), (fare > high).sum())
print(t[fare > high]["pclass"].value_counts())
```
1. Compare the mean and the median. What shape do you expect?
2. How many fares are above the IQR limit?
3. Which class do most of them belong to? Should you delete them?

## Lesson 7: A transform (titanic fare) — section 7.3
```python
import numpy as np
print(round(np.log1p(fare).skew(), 2))     # log(1 + x), safe when x is 0
print((fare == 0).sum())
```
1. What happened to the skew?
2. Why use `log1p` here and not `log`?

## Lesson 8: Sampling bias (tips) — section 9
```python
tips = pd.read_csv("datasets/tips.csv")
weekend = tips[tips["day"].isin(["Sat", "Sun"])]
print(round(tips["total_bill"].mean(), 2), round(weekend["total_bill"].mean(), 2), len(weekend))
```
1. How different is the weekend mean from the mean of all rows?
2. A report uses only weekend bills and says "our average bill". What is wrong?

## Lesson 9: Standard error (tips) — section 9
1. The std of `total_bill` is 8.90 and there are 244 rows. Calculate `s / √n`.
2. About how many rows would make the standard error half as big?

---
---

# Check after you try

| Lesson | Answers |
|---|---|
| **1** | 344 rows, 7 columns. One row looks like one penguin observation. |
| **2** | `species`, `island`, `sex`. Body mass is a measured amount, so it is continuous in meaning, even if recorded in rounded grams. Mode: `Adelie` (152). |
| **3** | `sex` (3.20%). Yes: 2 rows miss all four measurements. 11 rows have at least one missing value. It depends on the task: a body-mass question does not need `sex`, so deleting for missing `sex` would waste data. |
| **4** | Mean 4201.8 is above median 4050. Adelie (mean 3700.7) and Chinstrap (3733.1) are about 500 g below the overall mean; Gentoo (5076.0) is about 870 g above. The data mixes groups with different weights. |
| **5** | By std: Gentoo (504.1). By IQR: Gentoo (800). The overall std also includes the differences **between** species. |
| **6** | Mean 32.20, median 14.45, skew 4.79: strongly right-skewed. Limit 65.63; 116 fares (13%) are above it; 104 are first class. They are not automatically errors, so do not delete them just because of the rule. |
| **7** | Skew falls from 4.79 to 0.39. There are 15 zero fares, and `log(0)` is not a finite number. |
| **8** | All: 19.79. Weekend: 20.89 (163 bills). Weekdays are left out, so it does not describe all bills. |
| **9** | `8.90 / √244 = 0.57`. About 4 × 244 = 976 rows, if the spread stays similar and rows are independent. |
