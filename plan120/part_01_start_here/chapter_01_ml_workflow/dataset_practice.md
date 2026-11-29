# Day 1 — Dataset practice, lesson by lesson

> Read each lesson after the same topic in [lesson.md](lesson.md).
> Every lesson has: **the dataset → the discussion → try it → your questions.**
> All data here comes from well-known public practice datasets.

**Run the code from this chapter folder.** Put your own work in `dataset_practice_work.py`.
Run the code blocks in order, because later blocks use earlier names.

| Lesson | Topic | Dataset | File |
|---|---|---|---|
| 1 | What is ML: rule or learned? | Restaurant tips (244 rows) | `datasets/tips.csv` |
| 2 | Discovery work | Restaurant tips | `datasets/tips.csv` |
| 3 | Data mapping and leakage | Titanic passengers (891) | `datasets/titanic.csv` |
| 4 | Understanding data | Penguins (344) | `datasets/penguins.csv` |
| 5 | Splitting | Monthly air passengers (144) | `datasets/flights.csv` |
| 6 | Baseline | Air passengers and Titanic | both |
| 7 | Equations by hand | First 5 tips | `datasets/tips.csv` |
| 8 | Libraries | Penguins | `datasets/penguins.csv` |
| 9 | Error analysis and decision | Restaurant tips | `datasets/tips.csv` |
| 10 | Your own full project | Car fuel use (398) | `datasets/mpg.csv` |

The files were downloaded once with seaborn's `load_dataset`, so you can now work offline.

---

## Lesson 1 — Rule or learned? (tips)

### The dataset
Each row is one restaurant bill: `total_bill`, `tip`, `sex`, `smoker`, `day`, `time`, `size` (number of people).

```python
import numpy as np
import pandas as pd

tips = pd.read_csv("datasets/tips.csv")
print(tips.head(3).to_string(index=False))
```

```text
 total_bill  tip    sex smoker day   time  size
      16.99 1.01 Female     No Sun Dinner     2
      10.34 1.66   Male     No Sun Dinner     3
      21.01 3.50   Male     No Sun Dinner     3
```

### The discussion
A waiter says, "People tip 15%." That is a **rule** written by a person. A computer can instead look at old
bills and **learn** the share: all tips divided by all bills. Both give a prediction. Which is better? We do not
guess. We measure, in Lesson 9.

Notice the first row: a bill of 16.99 and a tip of only 1.01. That is about 6%. People do not follow rules
exactly, so **no model will be perfect here.**

### Try it
1. Add a column `tip_share = tip / total_bill`.
2. Find the smallest, middle and largest share.

### Your questions
- Is "tip = 15% of the bill" machine learning? Why?
- When would a learned share be better than the waiter's rule?

---

## Lesson 2 — Discovery work (tips)

### The discussion
The restaurant owner says: **"Predict the tips."** This is a wish, not a question yet. Ask:

| Question | Why it changes your work |
|---|---|
| What will you do with the answer? | Plan staff income? Choose shifts? Check cash? |
| When do you need it? | **Before** the meal you do not know `total_bill`. **After** the meal you do |
| One bill, or the total of an evening? | These are two different targets |
| What do you do today? | This is what you must beat |

The second question is the big one. `tip` is strongly linked to `total_bill` (correlation 0.676). If the owner
needs a forecast **before** guests order, you cannot use that column, and the model will be much weaker.

### Try it
Write two specifications, one paragraph each: (a) predict at the moment the bill is printed;
(b) predict at the moment the guests sit down. List the allowed columns for each.

### Your questions
- Which columns are known when the guests sit down?
- Should a business use `sex` to make decisions? What risk do you see?

---

## Lesson 3 — Data mapping and leakage (Titanic)

### The dataset
Each row is a passenger. The target is `survived` (1 = yes, 0 = no). This is **classification**.

```python
ship = pd.read_csv("datasets/titanic.csv")
print(list(ship.columns))
print((ship["alive"].eq("yes") == ship["survived"].eq(1)).mean())
```

```text
['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked', 'class', 'who', 'adult_male', 'deck', 'embark_town', 'alive', 'alone']
1.0
```

### The discussion
The result `1.0` means `alive` agrees with the target in **every row**. It *is* the answer, written with other
words. If you use it, your model gets a perfect score and learns nothing. **This is real target leakage, in a
very popular practice dataset.**

Other columns repeat each other: `class` says the same as `pclass`. `embark_town` and `embarked` describe the
same port. `who`, `adult_male` and `alone` are made from other columns.

### Try it: make the data map

| Column | Meaning | Type | Known before the accident? | Role (feature / target / drop) | Reason |
|---|---|---|---|---|---|
| survived | lived or not | category | no | target | |
| alive | | | | | |
| pclass | | | | | |
| class | | | | | |
| ... fill all 15 | | | | | |

If a meaning is not clear from the name, for example `sibsp` or `parch`, look it up. Do not guess.

### Your questions
- Which column must you drop first, and why?
- A model on this data gets 100% accuracy. What do you check?
- Is a repeated column leakage? What is the difference between **repeated** and **leaking**?

---

## Lesson 4 — Understand the data (penguins)

### The dataset
Each row is one penguin: species, island, bill size, flipper length, body mass and sex.

```python
pen = pd.read_csv("datasets/penguins.csv")
print(pen.isna().sum().to_string())
print(len(pen), "->", len(pen.dropna()))
```

```text
species               0
island                0
bill_length_mm        2
bill_depth_mm         2
flipper_length_mm     2
body_mass_g           2
sex                  11
344 -> 333
```

### The discussion
Dropping every row with a missing value loses 11 penguins. Before you delete or fill, ask **why** the value is
missing. A penguin with no measurements at all is a different problem from a penguin with only the sex missing.

Now a surprise. Is a longer bill also a deeper bill?

```python
print(round(pen["bill_length_mm"].corr(pen["bill_depth_mm"]), 3))
for name, group in pen.groupby("species"):
    print(name, round(group["bill_length_mm"].corr(group["bill_depth_mm"]), 3))
```

```text
-0.235
Adelie 0.391
Chinstrap 0.654
Gentoo 0.643
```

For all penguins together, the link is **negative**. Inside **every** species, it is **positive**. Mixing
different groups can turn a result upside down. This is called **Simpson's paradox**.

### Try it
Draw it: `seaborn.scatterplot(data=pen, x="bill_length_mm", y="bill_depth_mm", hue="species")`.

### Your questions
- Explain the paradox to a friend using the picture.
- Where could mixed groups mislead you in business data?

Titanic gives a second lesson: `deck` is missing in 19% of first-class rows, but in 98% of third-class rows.
So missing data is **not random** here. Could "deck is missing" tell a model something by itself?

---

## Lesson 5 — Splitting (air passengers)

### The dataset
One row per month from 1949 to 1960: `year`, `month`, `passengers`.

### The discussion
This data has an **order in time**. In real life you know the past and predict the future. So we split by time:

```text
1949 ───────────── 1958 │ 1959        │ 1960
       train (120)      │ validation  │ test (keep closed)
```

```python
fly = pd.read_csv("datasets/flights.csv")
train = fly[fly["year"] <= 1958]
val = fly[fly["year"] == 1959]
print(len(train), len(val), len(fly[fly["year"] == 1960]))
print(round(train["passengers"].mean(), 2), round(val["passengers"].mean(), 2))
```

```text
120 12 12
245.91 428.33
```

The validation year is far above the training average, because the business **grows**. A random split would put
months from 1958 and 1960 into training and ask about months in between. That is much easier than predicting a
real future, so the score would look too good.

### Your questions
- Draw a random split on a time line. Which rows "see the future"?
- You train until 1958 and predict 1960. Is that harder than predicting 1959? Why?

---

## Lesson 6 — Baselines (air passengers and Titanic)

### Part A: forecasting
Three simple baselines for the 12 months of 1959:

```python
actual = val["passengers"].to_numpy()
guesses = {
    "training mean": np.full(12, train["passengers"].mean()),
    "last known month": np.full(12, train["passengers"].iloc[-1]),
    "same month last year": train["passengers"].iloc[-12:].to_numpy(),
}
for name, guess in guesses.items():
    err = actual - guess
    print(f"{name:22s} MAE {np.abs(err).mean():7.2f}   RMSE {np.sqrt((err ** 2).mean()):7.2f}")
```

```text
training mean          MAE  182.43   RMSE  194.29
last known month       MAE   91.33   RMSE  113.19
same month last year   MAE   47.33   RMSE   49.25
```

All three are "simple", but their results are very different. The mean forgets that the business grows. "Same
month last year" keeps the **season**. A clever model must beat **49.25**, not 194.29. If you compare it only
with the weak baseline, you fool yourself.

### Part B: classification
On Titanic, the first baseline is "predict the most common answer in training". With a shuffled 70/15/15 split
and seed 42:

| Method | Validation accuracy |
|---|---|
| Always "did not survive" | 0.549 |
| One rule: "female survived, male did not" | 0.752 |

In the full data, 74.2% of women and 18.9% of men survived. One simple rule is already strong. This is a result
about **this event**, not a general law.

### Your questions
- Why is "same month last year" so much better than the mean?
- A model gets 0.77 accuracy on Titanic validation. Is it impressive? There are only 134 validation rows. How
  many more correct answers is 0.77 than 0.752?

---

## Lesson 7 — Equations by hand (five tips)

Take the first five tips: **1.01, 1.66, 3.50, 3.31, 3.61**. Use paper and a calculator.

| i | y | error from the mean | size | square |
|---|---|---|---|---|
| 1 | 1.01 | | | |
| 2 | 1.66 | | | |
| 3 | 3.50 | | | |
| 4 | 3.31 | | | |
| 5 | 3.61 | | | |

1. Find the mean and the median.
2. Fill the table. Compute MAE, MSE and RMSE for the mean.
3. Repeat for the median.
4. Which has the smaller MAE? Which has the smaller MSE? Match your result with sections 7.7 and 7.8 of the chapter.
5. Which one tip pulls the mean down the most?

Check your numbers at the [bottom of this page](#check-after-you-try) only when you finish.

---

## Lesson 8 — Libraries in action (penguins)

One dataset, three tools, three jobs:

```python
raw = pen["body_mass_g"].to_numpy()                      # NumPy: numbers only
print(np.mean(raw), round(np.nanmean(raw), 1))

table = pen.groupby("species")[["body_mass_g", "flipper_length_mm"]].mean().round(1)   # pandas: groups by name
print(table.to_string())
```

```text
nan 4201.8
           body_mass_g  flipper_length_mm
species                                  
Adelie          3700.7              190.0
Chinstrap       3733.1              195.8
Gentoo          5076.0              217.2
```

### The discussion
- `np.mean` returns `nan`, because one missing value spreads into the result. `np.nanmean` skips missing values.
  pandas `mean()` skips them by default. **The same question, but different default behaviour.** Always know it.
- pandas works well here because we think in **names** ("by species").
- The table says Gentoo penguins are heavier. A **picture** also shows how much the groups overlap:
  `seaborn.boxplot(data=pen, x="species", y="body_mass_g")`.

### Your questions
- Why is it dangerous when a library skips missing values silently?
- Which two species are hard to separate by body mass? Which column may help more?

---

## Lesson 9 — Error analysis and decision (tips)

### The experiment
We predict `tip` when the bill is known. We compare four methods on the same validation rows.

```python
order = np.random.default_rng(42).permutation(len(tips))
tr, va = order[:170], order[170:206]                     # 170 train, 36 validation, rest is test
tip, bill = tips["tip"].to_numpy(), tips["total_bill"].to_numpy()
share = tip[tr].sum() / bill[tr].sum()                   # learned from training rows only

methods = {
    "mean tip": np.full(len(va), tip[tr].mean()),
    "median tip": np.full(len(va), np.median(tip[tr])),
    "waiter rule 15%": 0.15 * bill[va],
    "learned share": share * bill[va],
}
print("learned share:", round(float(share), 4))
for name, guess in methods.items():
    err = tip[va] - guess
    print(f"{name:16s} MAE {np.abs(err).mean():.3f}   RMSE {np.sqrt((err ** 2).mean()):.3f}")
```

```text
learned share: 0.1518
mean tip         MAE 1.220   RMSE 1.663
median tip       MAE 1.220   RMSE 1.662
waiter rule 15%  MAE 0.794   RMSE 1.087
learned share    MAE 0.801   RMSE 1.094
```

### The discussion
1. Using the bill is a big step: RMSE falls from about 1.66 to about 1.09.
2. **The waiter's rule is a little better than the learned share on these rows.** The difference is tiny, and
   there are only 36 rows. We cannot say that either one is truly better.
3. The decision: use the **15% rule**. It is as good as the learned one here, and anyone can understand it.
   Good engineers do not use ML only because they can.

### Now find where it fails

```python
err = tip[va] - 0.15 * bill[va]
worst = np.argsort(-np.abs(err))[:5]
report = tips.iloc[va[worst]][["total_bill", "tip", "day", "time", "size"]].copy()
report["error"] = (tip[va[worst]] - 0.15 * bill[va[worst]]).round(2)
print(report.to_string(index=False))
```

```text
 total_bill  tip day   time  size  error
      38.73  3.0 Sat Dinner     4  -2.81
      30.46  2.0 Sun Dinner     5  -2.57
      26.41  1.5 Sat Dinner     2  -2.46
      14.31  4.0 Sat Dinner     2   1.85
      48.33  9.0 Sat Dinner     4   1.75
```

Read it: the three largest errors are **negative**. These guests had large or medium bills but tipped much
less than 15%, so the rule predicted too much. All five are dinners. Five rows are only a clue. To test it,
you must compare errors for lunch and dinner on the training rows.

### Your questions
- Compare the errors of the 15% rule for small bills and large bills on the training rows. Is one group harder?
- Which extra column would you like to collect to explain tips better?

---

## Lesson 10 — Your own full project (car fuel use)

`datasets/mpg.csv` has 398 cars. **Target:** `mpg`, miles per gallon (a higher number means less fuel used).
Work alone and follow the full road:

| Step | Your task |
|---|---|
| 1 Discovery | Who needs this prediction, when, and for what action? |
| 2 Data map | All 9 columns. Is `name` a good feature? (There are 305 different names.) |
| 3 Understand | Missing values, target spread, one histogram, cars per `origin` |
| 4 Split | Use your `split_indices` function with seed 42. Also think: when would you split by `model_year`? |
| 5 Baseline | Mean and median, learned from train |
| 6 Measure | MAE and RMSE on validation |
| 7 Errors | The 10 worst cars. What do they have in common? |
| 8 Idea | Which one column will you try next, and why? |
| 9 Report | Five easy sentences for a manager |
| 10 Log | Add your scores to [results_log.md](results_log.md) |

Send me your answer step by step. I will check it like a coach.

---

## Check after you try

**Lesson 6:** 0.752 and 0.77 on 134 rows are about 101 and 103 correct answers. Two passengers is a very small
difference.

**Lesson 7:** mean = 2.618, MAE = 1.026, MSE = 1.149, RMSE = 1.072. Median = 3.31, MAE = 0.888, MSE = 1.628.
The median wins on MAE and the mean wins on MSE. The tip 1.01 pulls the mean down the most.

**Lesson 10 (baselines only):** mean 23.78 gives MAE 7.036 and RMSE 8.251. Median 23.0 gives MAE 6.907 and
RMSE 8.136.
