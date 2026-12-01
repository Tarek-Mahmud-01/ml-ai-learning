# Chapter 3 — Practice by topic with real datasets

[← Chapter page](README.md)

For each lesson: **predict first**, then run the code, then open "Check after you try".
Run the code from this chapter folder.

| Dataset | One row is... | From |
|---|---|---|
| `tips.csv` | one restaurant bill | seaborn example data |
| `penguins.csv` | one penguin | Palmer Penguins |
| diabetes | one patient | built into scikit-learn |

---

## Lesson 1 — Direction (tips)
**Predict:** when the bill is bigger, is the tip usually bigger or smaller?

```python
import pandas as pd
import matplotlib.pyplot as plt

t = pd.read_csv("datasets/tips.csv")
plt.scatter(t["total_bill"], t["tip"], alpha=0.6)
plt.xlabel("Total bill")
plt.ylabel("Tip")
plt.show()
```

<details><summary>Check after you try</summary>

The dots go **up** from left to right: a **positive** relationship. The dots spread out more for big bills, so a big bill does not tell you the tip exactly.
</details>

---

## Lesson 2 — Pearson and Spearman (tips)
**Predict:** which moves more closely with `tip`: `total_bill` or `size` (number of people)?

```python
import pandas as pd

t = pd.read_csv("datasets/tips.csv")
print(t[["total_bill", "tip", "size"]].corr().round(3))
print(t[["total_bill", "tip", "size"]].corr(method="spearman").round(3))
```

<details><summary>Check after you try</summary>

With `tip`, Pearson r is **0.676** for `total_bill` and **0.489** for `size`. So the bill has the stronger straight-line relationship. The diagonal is 1 because each column matches itself.
</details>

---

## Lesson 3 — A new column can show a new story (tips)
**Predict:** do bigger bills give a bigger tip **percent**?

```python
import pandas as pd

t = pd.read_csv("datasets/tips.csv")
t["tip_percent"] = t["tip"] / t["total_bill"] * 100
print(round(t["total_bill"].corr(t["tip_percent"]), 3))
```

<details><summary>Check after you try</summary>

r is **−0.339**. Bigger bills tend to have **bigger tips in money** but a **smaller percent**. The two questions are different.

Be careful: `tip_percent` is calculated **from** `total_bill`. This link in the formula can itself push the correlation negative. It does not show why people tip this way.
</details>

---

## Lesson 4 — Groups (penguins)
**Predict:** is the relationship between `flipper_length_mm` and `body_mass_g` positive inside every species?

```python
import pandas as pd

p = pd.read_csv("datasets/penguins.csv")
cols = ["flipper_length_mm", "body_mass_g"]
print("all:", round(p[cols[0]].corr(p[cols[1]]), 3))
for name, g in p.groupby("species"):
    print(name, round(g[cols[0]].corr(g[cols[1]]), 3))
```

<details><summary>Check after you try</summary>

Overall r is **0.871**. It is positive inside every species too, but **weaker** than overall. Differences **between** the species make the overall pattern look stronger. Compare this with the bill example in lesson section 8, where the sign **reversed**.
</details>

---

## Lesson 5 — Missing values (penguins)
**Predict:** what does NumPy return when a column has an empty value?

```python
import numpy as np
import pandas as pd

p = pd.read_csv("datasets/penguins.csv")
x, y = p["flipper_length_mm"], p["body_mass_g"]
print("missing:", x.isna().sum(), y.isna().sum())
print("numpy: ", np.corrcoef(x, y)[0, 1])
print("pandas:", round(x.corr(y), 3))
```

<details><summary>Check after you try</summary>

NumPy returns **nan**. pandas **skips** the rows with a missing value in the pair. Always report how many rows you used.
</details>

---

## Lesson 6 — Ranking features (diabetes)
**Predict:** if you rank by r **without** `key=abs`, where does a strong negative feature go?

```python
import numpy as np
from sklearn.datasets import load_diabetes

data = load_diabetes(as_frame=True).frame
order = np.random.default_rng(42).permutation(len(data))
train = data.iloc[order[:309]]
r = train.corr()["target"].drop("target")

print(r.sort_values(ascending=False).round(3))
print(r.sort_values(key=abs, ascending=False).round(3))
```

<details><summary>Check after you try</summary>

Without `key=abs`, **s3** (r = −0.372) goes to the **bottom**, although it is stronger than s1, s2, age and sex. With `key=abs`, it moves up to its correct place.
</details>

---

## Final task — report to a manager
A manager says: **"Bigger bills cause bigger tips. Correct?"**

Write 4 sentences:
1. What does the data show? (use the number)
2. What does it **not** show?
3. What other thing could be involved?
4. What would you check next?

Put your answer in [results_log.md](results_log.md).
