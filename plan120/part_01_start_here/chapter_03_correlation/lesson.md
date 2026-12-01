# Chapter 3 — Correlation: do two columns move together?

[← Chapter page](README.md)

In Chapter 2 you looked at **one column at a time**. Now you look at **two columns together**.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.

**Code:** run the Python blocks from this chapter folder. Each result is shown under its code.

---

## 1. The idea

**Two stories.**
- A student studies more hours. Their exam score is often higher.
- A car gets older. Its price is often lower.

In both stories, two things **move together**.

**Definition:** **Correlation** is a number that shows **how strongly two numeric columns move together**, and **in which direction**.

| Type | Meaning | Example |
|---|---|---|
| **Positive** | when one is higher, the other **tends to be higher** | study hours and score |
| **Negative** | when one is higher, the other **tends to be lower** | car age and price |
| **Near zero** | **no straight-line** pattern | shoe size and exam score of adults (you would expect this) |

"**Tends to**" matters. It describes the usual pattern, not every row.

### First tool: the scatter plot
A **scatter plot** draws **one dot for each row**. One column goes left to right (**x**), the other goes bottom to top (**y**).

```text
 positive               negative               no pattern
 y        • •           y • •                  y  •    •   •
        • •                 • •                    •    •
     • •                         • •             •    •    •
   •                                  •           •     •
   ────────── x           ────────── x           ────────── x
```

**Always look at the scatter plot** before you trust a correlation number. Section 7 shows why.

**Quick check:** The temperature goes up and the sales of hot soup go down. Is this positive or negative?

**Interview answer:**
> "Correlation measures the strength and direction of the relationship between two variables. I always check it with a scatter plot."

---

## 2. Covariance: the direction

We use 5 students. These are **tiny practice numbers**, so you can calculate by hand.

| Student | Study hours (x) | Quiz score (y) |
|---|---|---|
| 1 | 1 | 2 |
| 2 | 2 | 4 |
| 3 | 3 | 5 |
| 4 | 4 | 4 |
| 5 | 5 | 5 |

**Definition:** **Covariance** shows whether two columns usually move in the **same** direction or in **opposite** directions.

### Steps
**Step 1: find both means.** x: 15 ÷ 5 = **3**. y: 20 ÷ 5 = **4**.

**Step 2: subtract the mean** from each value (as you did for variance).

**Step 3: multiply** the two differences in each row.

| x | y | x − 3 | y − 4 | product |
|---|---|---|---|---|
| 1 | 2 | −2 | −2 | **4** |
| 2 | 4 | −1 | 0 | **0** |
| 3 | 5 | 0 | 1 | **0** |
| 4 | 4 | 1 | 0 | **0** |
| 5 | 5 | 2 | 1 | **2** |

**Step 4: add** the products: 4 + 0 + 0 + 0 + 2 = **6**.

**Step 5: divide by n − 1** (for a sample): 6 ÷ 4 = **1.5**.

```text
cov(x, y) = Σ (x − mean of x) × (y − mean of y) ÷ (n − 1)
```

(`Σ` means "add them all".)

### Why multiply?

| x is... | y is... | product | Meaning |
|---|---|---|---|
| above its mean (+) | above its mean (+) | **+** | move together |
| below its mean (−) | below its mean (−) | **+** | move together |
| above (+) | below (−) | **−** | move opposite |
| below (−) | above (+) | **−** | move opposite |

Mostly positive products give a **positive** covariance. Mostly negative products give a **negative** one.

**Nice link:** the covariance of a column **with itself** is its **variance**.

### The weak point of covariance
Change the unit of x from **hours** to **minutes** (multiply by 60). The students are the same, but:

```text
covariance in hours:    1.5
covariance in minutes: 90
```

The number became 60 times bigger. So the **size** of covariance does not tell you how **strong** the relationship is. We need a number with **no unit**.

**Quick check:** All products are negative. Is the covariance positive or negative?

**Interview answer:**
> "Covariance shows the direction in which two variables move together. Its size depends on the units, so it is hard to judge strength from it."

---

## 3. Pearson r: direction and strength

**Definition:** **Pearson correlation (r)** is the covariance **divided by both standard deviations**. It shows the direction and strength of a **straight-line (linear)** relationship.

```text
r = cov(x, y) ÷ (std of x × std of y)
```

Dividing removes the units. So r is **always from −1 to +1**.

```text
-1 ─────────────── 0 ─────────────── +1
perfect            no                 perfect
negative line      straight-line      positive line
                   pattern
```

### By hand, same 5 students

| Step | x | y |
|---|---|---|
| squared differences | 4, 1, 0, 1, 4 | 4, 0, 1, 0, 1 |
| their sum | 10 | 6 |
| variance (÷ 4) | 2.5 | 1.5 |
| standard deviation (√) | 1.581 | 1.225 |

```text
r = 1.5 ÷ (1.581 × 1.225) = 1.5 ÷ 1.936 = 0.7746
```

Now use minutes: the covariance is 60 times bigger, and the std of x is also 60 times bigger. They cancel, so **r stays 0.7746**.

### How to read r
- **Sign** (+ or −) gives the **direction**.
- **Distance from 0** gives the **strength**. So −0.8 is **stronger** than +0.5.

A rough guide is: below 0.3 weak, 0.3 to 0.7 medium, above 0.7 strong. This is **not a fixed rule**. In physics 0.7 may be poor; in human behaviour it may be very strong.

**r is not a percent.** r = 0.6 does not mean "60% related". It also is **not the slope**: r does not tell you how many points the score rises for one more hour.

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])

print("covariance:", np.cov(x, y)[0, 1])
print("r:", round(np.corrcoef(x, y)[0, 1], 4))
print("r with minutes:", round(np.corrcoef(x * 60, y)[0, 1], 4))
```
```output
covariance: 1.5
r: 0.7746
r with minutes: 0.7746
```

`np.cov` and `np.corrcoef` return a **small table** (matrix). `[0, 1]` picks the value for "x with y".

**Quick check:** Which is stronger: r = −0.9 or r = +0.4?

**Interview answer:**
> "Pearson r is the covariance divided by the product of the standard deviations. It is between −1 and +1 and measures the linear relationship. It has no unit."

---

## 4. The second formula

Books and exams often show this formula. It gives **the same r**, using only **sums**.

```text
              n·Σxy − Σx·Σy
r = ───────────────────────────────────────────
     √[ (n·Σx² − (Σx)²) × (n·Σy² − (Σy)²) ]
```

| x | y | x·y | x² | y² |
|---|---|---|---|---|
| 1 | 2 | 2 | 1 | 4 |
| 2 | 4 | 8 | 4 | 16 |
| 3 | 5 | 15 | 9 | 25 |
| 4 | 4 | 16 | 16 | 16 |
| 5 | 5 | 25 | 25 | 25 |
| **15** | **20** | **66** | **55** | **86** |

```text
top    = 5×66 − 15×20 = 330 − 300 = 30
x part = 5×55 − 15²   = 275 − 225 = 50
y part = 5×86 − 20²   = 430 − 400 = 30
bottom = √(50 × 30)   = √1500     = 38.73
r      = 30 ÷ 38.73   = 0.7746
```

Be careful: **Σx²** means "square first, then add" (55). **(Σx)²** means "add first, then square" (225).

| Formula | Good for |
|---|---|
| covariance ÷ stds | **understanding** the idea |
| sums formula | **hand exams**: no need to calculate means first |

In real code, use the library. With very large numbers, the sums formula can lose accuracy on a computer.

**Quick check:** For x = 1, 2, what are Σx² and (Σx)²?

**Interview answer:**
> "Both formulas are the same calculation written in two ways, so they give the same r."

---

## 5. r = 0 does not mean "no relationship"

| x | −2 | −1 | 0 | 1 | 2 |
|---|---|---|---|---|---|
| y = x² | 4 | 1 | 0 | 1 | 4 |

If you know x, you know y **exactly**. But:

```python
import numpy as np

x = np.array([-2, -1, 0, 1, 2])
y = x ** 2
print("r:", round(np.corrcoef(x, y)[0, 1], 4))
```
```output
r: 0.0
```

**Why?** The left side goes **down** and the right side goes **up**. The negative and positive products cancel.

```text
 y  •               •
       •         •
            •
    ───────────────── x
```

**Rule:** r = 0 means **no linear relationship**. A curve may still be there. A scatter plot shows it.

**Quick check:** Name a real relationship that goes up and then down.

**Interview answer:**
> "r = 0 means there is no linear relationship. There can still be a strong non-linear one, such as a U shape."

---

## 6. Spearman: use the ranks

Look at this data:

| x | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| y | 1 | 4 | 9 | 16 | 100 |

y **always goes up**, but not in a straight line.

**Definition:** **Spearman correlation** is **Pearson r calculated on the ranks** of the values.

A **rank** is the **position after sorting**: smallest = 1, next = 2, and so on.

| value of y | 1 | 4 | 9 | 16 | 100 |
|---|---|---|---|---|---|
| rank | 1 | 2 | 3 | 4 | 5 |

The ranks of x are also 1 to 5. Both ranks match exactly, so **Spearman = 1**.

**Monotonic** means: when x goes up, y **keeps moving in one direction**.

### Equal values (ties)
In our 5 students, y = 2, 4, 5, 4, 5. Equal values **share the average** of their positions.

| sorted value | 2 | 4 | 4 | 5 | 5 |
|---|---|---|---|---|---|
| position | 1 | 2 | 3 | 4 | 5 |
| rank | 1 | 2.5 | 2.5 | 4.5 | 4.5 |

```python
import numpy as np
from scipy import stats

x = np.array([1, 2, 3, 4, 5])
y = np.array([1, 4, 9, 16, 100])
print("Pearson: ", round(stats.pearsonr(x, y)[0], 4))
print("Spearman:", round(stats.spearmanr(x, y)[0], 4))
print("ranks with ties:", stats.rankdata([2, 4, 5, 4, 5]))
```
```output
Pearson:  0.7952
Spearman: 1.0
ranks with ties: [1.  2.5 4.5 2.5 4.5]
```

### Which one when?

| Situation | Better choice | Why |
|---|---|---|
| roughly straight line, no extreme values | **Pearson** | measures the straight line directly |
| curve that keeps going up (or down) | **Spearman** | only the order matters |
| ordered categories (low, medium, high) | **Spearman** | they have an order, but the gaps may not be equal |
| extreme values | **Spearman** is often safer | a huge value becomes just the last rank |
| U shape | **neither** | not monotonic: use a plot |

**Quick check:** What is the rank of 100 in 1, 4, 9, 16, 100? What would its rank be if it were 1,000,000?

**Interview answer:**
> "Pearson measures a linear relationship. Spearman is Pearson on the ranks, so it measures a monotonic relationship and is usually less affected by outliers."

---

## 7. One outlier, and always plot

### One point can change the story
| | Pearson | Spearman |
|---|---|---|
| 5 points: x = 1,2,3,4,5 and y = 5,3,4,2,1 | **−0.90** | **−0.90** |
| add one far point (20, 20) | **+0.92** | **−0.09** |

**One point** turned a strong negative Pearson r into a strong positive one. Spearman also changed a lot. So Spearman is **less** affected, but **not immune**.

**What to do:** plot, check whether the point is an error or real (Chapter 2), and report the result **with and without** it. Do not delete it only to get a nicer number.

### Anscombe's quartet
In 1973 the statistician Francis Anscombe made four small datasets to show why plots matter. All four have almost the same means, and each has **r of about 0.82**.

```python
import pandas as pd

a = pd.read_csv("datasets/anscombe.csv")
for name, g in a.groupby("set"):
    print(name, "mean y:", round(g.y.mean(), 2),
          "Pearson:", round(g.x.corr(g.y), 3),
          "Spearman:", round(g.x.corr(g.y, method="spearman"), 3))
```
```output
I mean y: 7.5 Pearson: 0.816 Spearman: 0.818
II mean y: 7.5 Pearson: 0.816 Spearman: 0.691
III mean y: 7.5 Pearson: 0.816 Spearman: 0.991
IV mean y: 7.5 Pearson: 0.817 Spearman: 0.5
```

![Anscombe's four datasets](plots/anscombe.png)

| Set | What the plot shows |
|---|---|
| I | a normal straight-line cloud: r is a fair summary |
| II | a smooth **curve**: a straight line is the wrong shape |
| III | a tight line plus **one outlier** |
| IV | almost all x are the same: **one point** creates the correlation |

**Quick check:** Which sets should not be summarised by r alone?

**Interview answer:**
> "Very different datasets can have the same r, as in Anscombe's quartet. So I always plot the data."

---

## 8. Correlation is not causation

**Causation** means: **changing** one thing **makes** the other change.

Example story: ice cream sales and drowning accidents can both be high on the same days. Ice cream does not cause drowning. **Hot weather** can raise both: more people buy ice cream, and more people swim.

A hidden third thing like this is called a **confounder**.

| If x and y are correlated, maybe... |
|---|
| x causes y |
| y causes x |
| a third thing causes both (**confounder**) |
| the way we **selected** the data created the pattern |
| it happened **by chance** (more likely with little data, or after testing many columns) |

**To test for a cause,** the strongest common method is a **randomised experiment** (for example an A/B test). When that is not possible, special causal methods are used, with extra assumptions.

### A real example: groups can hide the pattern (penguins)
Do penguins with **longer** bills have **deeper** bills?

```python
import pandas as pd

p = pd.read_csv("datasets/penguins.csv").dropna(subset=["bill_length_mm", "bill_depth_mm"])
print("all penguins:", round(p.bill_length_mm.corr(p.bill_depth_mm), 3))
for name, g in p.groupby("species"):
    print(name, len(g), round(g.bill_length_mm.corr(g.bill_depth_mm), 3))
```
```output
all penguins: -0.235
Adelie 151 0.391
Chinstrap 68 0.654
Gentoo 123 0.643
```

![Penguin bill length and depth, all together and by species](plots/penguins_groups.png)

All together, r is **negative**. Inside **each species**, r is **positive**. The species have different typical bill shapes, and mixing them reverses the pattern. This kind of reversal is known as **Simpson's paradox**.

Here, **species** explains the surprising overall result. This does not show that bill length **causes** bill depth.

**Quick check:** Towns with more firefighters at a fire often have more damage. What could be the third thing?

**Interview answer:**
> "Correlation alone does not prove causation, because of confounders, reverse causation, selection or chance. A randomised experiment is the usual way to test a cause."

---

## 9. Correlation in machine learning

### Use 1: a first look at features
We use the diabetes data from Day 1. We calculate on the **training rows only**. Using validation or test rows to choose features would be **data leakage**.

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True).frame
order = np.random.default_rng(42).permutation(len(data))
train = data.iloc[order[:309]]

r = train.corr()["target"].drop("target")
print(r.sort_values(key=abs, ascending=False).round(3))
```
```output
bmi    0.555
s5     0.534
bp     0.432
s4     0.414
s6     0.381
s3    -0.372
s1     0.189
s2     0.161
age    0.158
sex    0.068
Name: target, dtype: float64
```

`key=abs` sorts by **distance from 0**, so a strong negative value is ranked high too.

**This ranking is a hint, not a decision.** It looks at **one feature at a time**. It can miss:
- a **curved** relationship (section 5),
- a feature that is useful **only together with another** feature.

### Use 2: find features that repeat each other
![Correlation heat-map of the diabetes training rows](plots/diabetes_heatmap.png)

A **heat-map** is a table where **colour** shows the number. Here blue means positive, red means negative, and pale means near zero.

In the training rows, **s1 and s2** have r = **0.892**: they carry much of the same information. In a **linear model**, strongly related features can make the weights **unstable and hard to explain**. This is called **multicollinearity**. You will meet it again in regression.

Do not delete a column only because of this number. Test the model with and without it on **validation** data.

### Use 3: warning sign for leakage
A feature with r **very close to 1** with the target is suspicious. Ask: **"Do we really know this value at prediction time?"** It may be real, or it may be the answer in disguise.

**Quick check:** Why did we use only the training rows?

**Interview answer:**
> "I use correlation to explore features and to find redundant ones, on the training data only. I don't select features by correlation alone, because it misses non-linear effects and interactions."

---

## 10. Libraries: what, why and when

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `np.cov(x, y)` | covariance table | numeric arrays | divides by n − 1 by default |
| `np.corrcoef(x, y)` | Pearson r table | quick r for arrays | one missing value gives `nan` |
| `df.corr()` (pandas) | r for **every pair** of columns | exploring a table | skips missing values **pair by pair**; use `numeric_only=True` if there are text columns |
| `df.corr(method="spearman")` | Spearman table | curves or ranked data | |
| `stats.pearsonr`, `stats.spearmanr` (SciPy) | r **and a p-value** | statistical testing (later) | missing values need handling first |
| `plt.scatter` (Matplotlib) | scatter plot | **always**, before trusting r | many dots overlap: use transparency (`alpha`) |
| `sns.heatmap` (seaborn) | coloured table | many columns at once | set the colour range from −1 to 1, centre 0 |

A **p-value** is part of hypothesis testing. You will study it later. A small p-value does **not** mean the correlation is **strong**.

---

## 11. The workflow and chapter summary

```text
1. Plot the two columns
2. Look at the shape: line? curve? groups? outliers?
3. Choose: Pearson (line) or Spearman (monotonic)
4. Calculate r
5. Check groups and outliers
6. Say what it shows, and what it does NOT show
```

| Idea | One line |
|---|---|
| Covariance | direction; its size depends on units |
| Pearson r | −1 to +1; straight-line relationship |
| r = 0 | no **linear** relationship |
| Spearman | Pearson on ranks; monotonic relationship |
| Outliers | one point can change r a lot |
| Causation | correlation alone does not prove it |
| Groups | the overall r can differ from the r inside groups |
| ML | explore on training rows; a hint, not a decision |

**Done when:** your two formulas give the same r (difference smaller than 0.000000000001), and you can explain all eight lines of this table aloud.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
