# Day 38 — Feature selection or feature extraction? Choosing the columns

[← Day page](README.md)

On Day 37 PCA built **new** columns from the old ones. Today we do the other thing: we **keep some of the old columns** and drop the rest. Both ways give a smaller table. They answer the question "which columns does the model need?" in different ways.

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [select_tools.py](select_tools.py): it holds the data tables, the Day 1 split and the model that all scores use.
**Your class notes** list the problems of high-dimensional data, the difference between selection, transformation, creation and extraction, and the three families of selection methods (filter, wrapper, embedded) with their limits. All are here.
**Labels:** feature selection **uses the labels** (it is a supervised step), so it must be fitted on the training rows only, and **inside** cross-validation (section 10).

---

## 1. The idea: too many columns

**A story.** A doctor gets a form with 72 questions about a tumour. Ten of them matter. About forty are random numbers. Some repeat the same answer in other words (radius, perimeter and area). A good doctor ignores the noise. A model must be **taught** to do the same.

**Definition:** the **dimension** of a table is its number of columns. A table is **high-dimensional** when it has many columns compared with its rows (10,000 word columns for a few thousand e-mails). The problems are:

| Problem | Why |
|---|---|
| memory and time | every column costs space and training time |
| overfitting | a useless column can fit the noise of the training rows (Day 13) |
| sparse data | rows are far apart, and "nearest" means little (curse of dimensionality, Day 23) |
| hard to see | you cannot plot 72 columns |
| hard to explain | which of the 72 matters? |

**Four words that sound alike** (your class notes):

| Name | What happens | Example | Old columns kept? |
|---|---|---|---|
| **Selection** | choose some of the existing columns | keep age and income, drop a random ID | **yes** |
| Transformation | change how one column is written | log(income) | one for one |
| Creation | build a meaningful new column | BMI = weight ÷ height² | adds |
| **Extraction** | build new columns that **mix** the old ones | PCA, LDA (Day 37) | no |

**Three families of selection methods:**

| Family | How it chooses | Examples | Cost | Weak point |
|---|---|---|---|---|
| **Filter** | a score for each column, from the data alone, before any model | variance, correlation, mutual information, chi² | cheap | misses columns that work only together; ignores the model |
| **Wrapper** | tries sets of columns with the model and keeps the best set | forward, backward, RFE | high: many model fits | slow; can overfit the choice |
| **Embedded** | the model chooses while it trains | L1 penalty, tree importance | medium | depends on the model |

Selection keeps the **original** columns, so the answer is easy to explain. Extraction can compress more, but its columns are mixtures (section 11 compares them).

**Quick check:** a model uses `BMI = weight ÷ height²` made from two columns, and then you drop weight and height. Is this selection or extraction?

**Interview answer:**
> "Feature selection keeps a subset of the original columns. Feature extraction, like PCA, builds new columns from all the old ones. Selection is easier to explain, and extraction can compress more."

---

## 2. The data and the rules

**The data:** the breast cancer table of Day 23: 569 rows, 30 numbers from a cell image. In scikit-learn the target 0 means **malignant** (we check it in the code), and we make **malignant = 1** the positive class. The split is Day 1 (seed 42): 398 training, 85 validation and 86 test rows. **The test rows are not used today**: every choice uses the training rows (with cross-validation) and the validation rows.

To **know the truth** about which columns are useless, we add **42 made-up columns** (a simulation, fixed seeds): 40 columns of pure random noise, one column that is always 1, and one column that is 1 in only 3 rows. This gives the **extended table** of 72 columns. Sections 3 to 9 use it. The ladder of section 11 uses the 30 real columns only.

**The score:** the model is always a scaled logistic regression (Day 18), and the score is the **AUC** (Day 20: 1.0 is perfect, 0.5 is guessing; it needs no threshold) from 5-fold stratified cross-validation (CV) on the training rows. Every selection step is fitted on the training part of each fold only.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from select_tools import cancer_tables, cv_splitter, scaled_logistic

print("scikit-learn target 0 =", load_breast_cancer().target_names[0])
real, extended, y, names, train, val = cancer_tables()
print("rows: train", len(train), "| validation", len(val), "| malignant in train:", int(y[train].sum()))
print("columns: real", real.shape[1], "| extended", extended.shape[1], "(the last 42 are made up)")
for name, table in [("30 real columns", real), ("72 columns, extended", extended)]:
    auc = cross_val_score(scaled_logistic(), table[train], y[train], cv=cv_splitter(), scoring="roc_auc").mean()
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
    acc = cross_val_score(knn, table[train], y[train], cv=cv_splitter()).mean()
    print(f"{name:22s} logistic AUC {auc:.4f} | KNN accuracy {acc:.4f}")
```
```output
scikit-learn target 0 = malignant
rows: train 398 | validation 85 | malignant in train: 152
columns: real 30 | extended 72 (the last 42 are made up)
30 real columns        logistic AUC 0.9936 | KNN accuracy 0.9598
72 columns, extended   logistic AUC 0.9903 | KNN accuracy 0.9246
```

Forty useless columns cost the logistic regression 0.3 points of AUC. They cost KNN, which uses distances, **3.5 points of accuracy**. A model that adds all columns to its distance suffers more from noise than a model that can give a noise column a weight near 0.

**Quick check:** why does the day use the AUC and not the accuracy as the score for choosing columns?

**Interview answer:**
> "Extra useless columns hurt most the models that treat all columns alike, such as KNN. I add the selection step inside the pipeline, fit it on the training data, and compare with the model that uses all columns."

---

## 3. Filters 1: variance and correlation

**Variance threshold.** The **variance** of a column is `Σ (x − mean)² ÷ n` (Day 2). A column that never changes (variance 0) cannot help. The filter removes every column with variance **at or below** a limit.

**Correlation with the target (Day 3).** For each column we calculate `|r|` with the label. The columns with the biggest `|r|` are the best by this filter. It sees **one column at a time** and only straight-line links.

```python
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from select_tools import cancer_tables

real, extended, y, names, train, val = cancer_tables()
X, labels = extended[train], y[train]
for limit in [0.0, 0.01]:
    gone = ~VarianceThreshold(limit).fit(X).get_support()
    print(f"limit {limit}: removed {int(gone.sum())} columns | always_one: {bool(gone[70])} | rare_flag: {bool(gone[71])} | real: {int(gone[:30].sum())} | noise: {int(gone[30:70].sum())}")
print("after scaling (every variance is 1), limit 0.01 removes:", int((~VarianceThreshold(0.01).fit(StandardScaler().fit_transform(X)).get_support()).sum()), "column")
spread = X.std(axis=0)
z = (X - X.mean(axis=0)) / np.where(spread == 0, 1, spread)
r = np.abs(z.T @ (labels - labels.mean())) / (len(labels) * labels.std())      # |Pearson r| with the label
print("best 4 by |r|:", [(str(names[j]), round(float(r[j]), 2)) for j in np.argsort(-r)[:4]])
print("biggest |r| among the 40 noise columns:", round(float(r[30:70].max()), 2))
```
```output
limit 0.0: removed 1 columns | always_one: True | rare_flag: False | real: 0 | noise: 0
limit 0.01: removed 18 columns | always_one: True | rare_flag: True | real: 16 | noise: 0
after scaling (every variance is 1), limit 0.01 removes: 1 column
best 4 by |r|: [('worst concave points', 0.79), ('worst perimeter', 0.79), ('worst radius', 0.78), ('mean concave points', 0.78)]
biggest |r| among the 40 noise columns: 0.13
```

- Limit **0** removes only the column that is always 1. That is its real job: **constant columns**.
- Limit **0.01** is a trap. The variance depends on the **unit**. It removes 16 **real** columns (smoothness and similar numbers are small) and keeps all 40 noise columns (variance about 1). After scaling, every variance is 1 (a constant column stays at 0), so the filter can only remove the constant column. So: use it only for (nearly) constant columns.
- The correlation filter works well here: the best columns have `|r|` about 0.8, and the biggest `|r|` of a noise column is 0.13. By chance, a noise column is never exactly 0 (Day 3).

**Quick check:** a column is measured in metres. You change it to millimetres. Does its variance change? Does its `|r|` with the target change?

**Interview answer:**
> "A variance threshold removes constant or nearly constant columns, but the variance depends on the unit, so I do not use it to rank columns. The correlation filter ranks columns by their linear link with the target, one at a time, and can miss curves and teamwork between columns."

---

## 4. Filters 2: mutual information

**New maths.** The **mutual information (MI)** of a column X and the label Y says **how much knowing X reduces the doubt about Y**. It is 0 when they are independent, and it grows with any kind of link, **not only a straight line**.

```text
I(X; Y) = Σ_x Σ_y  p(x, y) × ln( p(x, y) ÷ ( p(x) × p(y) ) )          (ln: natural logarithm; the unit is "nat")
p(x, y) = share of rows with both values        p(x), p(y) = shares of rows with each value
```

If X and Y are independent, `p(x, y) = p(x) p(y)`, the fraction is 1, `ln 1 = 0`, and `I = 0`.

**By hand.** 100 rows, a yes/no column X and a yes/no label Y, with counts 40, 10, 10, 40:

| | Y = 1 | Y = 0 |
|---|---|---|
| X = 1 | 40 | 10 |
| X = 0 | 10 | 40 |

```text
p(x, y) = 0.4, 0.1, 0.1, 0.4          p(x) = 0.5 and p(y) = 0.5 for both values, so p(x) p(y) = 0.25
I = 2 × 0.4 × ln(0.4 ÷ 0.25) + 2 × 0.1 × ln(0.1 ÷ 0.25) = 0.8 × 0.4700 + 0.2 × (−0.9163) = 0.3760 − 0.1833 = 0.1927
independent table 25, 25, 25, 25:  I = 4 × 0.25 × ln(0.25 ÷ 0.25) = 0
```

For a **number** column, we first cut it into 10 groups with the same number of rows (10 **equal-frequency bins**, with the cut points learned on the training rows). We write the function, and check it.

```python
import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import mutual_info_score
from select_tools import cancer_tables

def mutual_information(x, y):
    total = 0.0
    for a in np.unique(x):
        for b in np.unique(y):
            p_ab = np.mean((x == a) & (y == b))
            if p_ab > 0:
                total += p_ab * np.log(p_ab / (np.mean(x == a) * np.mean(y == b)))
    return total

x = np.array([1] * 50 + [0] * 50)                                  # made up: the table above
y = np.array([1] * 40 + [0] * 10 + [1] * 10 + [0] * 40)
print("by hand 0.1927 | mine:", round(mutual_information(x, y), 4), "| sklearn:", round(mutual_info_score(x, y), 4))

real, extended, labels, names, train, val = cancer_tables()
X, t = extended[train], labels[train]
def binned(column):
    return np.digitize(column, np.quantile(column, np.linspace(0, 1, 11)[1:-1]))
mi = np.array([mutual_information(binned(X[:, j]), t) for j in range(X.shape[1])])
print("best 4:", [(str(names[j]), round(float(mi[j]), 2)) for j in np.argsort(-mi)[:4]])
print(f"40 noise columns: biggest {mi[30:70].max():.3f}, mean {mi[30:70].mean():.3f} | always_one: {mi[70]:.3f}")
library = mutual_info_classif(X, t, random_state=0)               # a different estimate: nearest neighbours, no bins
print("rank agreement with sklearn's mutual_info_classif (Spearman):", round(float(spearmanr(mi, library)[0]), 2))

rng = np.random.default_rng(1)                                    # a curve that Pearson r cannot see (Day 3, section 5)
u = rng.uniform(-1, 1, 2000)
v = (np.abs(u) > 0.5).astype(int)
print("curve: |r| =", round(abs(float(np.corrcoef(u, v)[0, 1])), 2), "| MI =", round(mutual_information(binned(u), v), 2),
      "| MI with shuffled u =", round(mutual_information(binned(rng.permutation(u)), v), 3))
```
```output
by hand 0.1927 | mine: 0.1927 | sklearn: 0.1927
best 4: [('worst perimeter', 0.5), ('worst radius', 0.47), ('worst area', 0.47), ('worst concave points', 0.45)]
40 noise columns: biggest 0.022, mean 0.011 | always_one: 0.000
rank agreement with sklearn's mutual_info_classif (Spearman): 0.75
curve: |r| = 0.02 | MI = 0.55 | MI with shuffled u = 0.001
```

- Our function equals scikit-learn's `mutual_info_score`. For numbers, scikit-learn's `mutual_info_classif` uses nearest neighbours instead of bins, so the values differ a little, but the **ranking** is similar.
- The best columns by MI are real columns, and the 40 noise columns are small (0.022 at most) but **not exactly 0**: MI from a sample of noise is almost always a little positive. Do not read a small MI as "zero".
- The curve at the end shows what correlation misses: `|r|` is near 0, MI is clearly above the shuffled value.

**When MI is best:** as a filter when links may be curved, and for categories. **When not:** it still looks at **one column at a time**, so it misses two columns that help only together, and it is noisy with few rows.

**Quick check:** what is I(X; Y) when X is a copy of Y with 50% "yes" and 50% "no"? (Use the formula with p = 0.5 and 0.5.)

**Interview answer:**
> "Mutual information measures how much a column tells me about the target, with any kind of link, not only a line. It is zero for independent columns and positive otherwise. I use it as a filter, but it scores one column at a time."

---

## 5. Filters 3: chi-square

**Idea.** For columns that are counts or other **non-negative** numbers (word counts, pixel values), the **chi-square** score asks: "is this column's total spread over the classes the way it would be if the column ignored the class?"

```text
for each class c:   observed O_c = the total of the column over the rows of class c
                    expected E_c = (share of rows in class c) × (total of the column over all rows)
chi² = Σ_c (O_c − E_c)² ÷ E_c
```

**By hand.** One column x = 1, 1, 0, 1, 0, 0 and the label y = 1, 1, 1, 0, 0, 0. The total of x is 3. Class 1 has O = 1 + 1 + 0 = 2, class 0 has O = 1 + 0 + 0 = 1. Each class has half the rows, so E = 3 × 0.5 = 1.5 for both.

```text
chi² = (2 − 1.5)² ÷ 1.5 + (1 − 1.5)² ÷ 1.5 = 0.1667 + 0.1667 = 0.3333
```

Big when the column is large mostly in one class. **It depends on the unit** of the column, so we first scale every column to the range 0 to 1 (`MinMaxScaler`, Day 11), fitted on the training rows.

```python
import numpy as np
from sklearn.feature_selection import chi2
from sklearn.preprocessing import MinMaxScaler
from select_tools import cancer_tables

def chi2_scores(X, y):
    classes = np.unique(y)
    observed = np.array([X[y == c].sum(axis=0) for c in classes])
    expected = np.outer([np.mean(y == c) for c in classes], X.sum(axis=0))
    return ((observed - expected) ** 2 / expected).sum(axis=0)

x, label = np.array([[1], [1], [0], [1], [0], [0]]), np.array([1, 1, 1, 0, 0, 0])
print("by hand 0.3333 | mine:", chi2_scores(x, label).round(4), "| sklearn:", chi2(x, label)[0].round(4))

real, extended, y, names, train, val = cancer_tables()
X, t = real[train], y[train]
for title, table in [("raw columns", X), ("columns scaled to 0..1", MinMaxScaler().fit_transform(X))]:
    score = chi2_scores(table, t)
    print(f"{title:22s} best 3:", [str(names[j]) for j in np.argsort(-score)[:3]], "| same as sklearn:", bool(np.allclose(score, chi2(table, t)[0])))
```
```output
by hand 0.3333 | mine: [0.3333] | sklearn: [0.3333]
raw columns            best 3: ['worst area', 'mean area', 'area error'] | same as sklearn: True
columns scaled to 0..1 best 3: ['mean concave points', 'worst concave points', 'mean concavity'] | same as sklearn: True
```

On raw columns the winners are the **area** columns, only because their numbers are in the hundreds. After scaling, the concave-points columns lead, as in the other filters. **Chi-square is for non-negative columns** (it fails on negative numbers). The label must be a class: for a number target, use another score.

**Quick check:** the column is a copy of the label: x = 1, 1, 1, 0, 0, 0. What is chi²?

**Interview answer:**
> "Chi-square compares, for each class, the total of a non-negative feature with what we would expect if the feature ignored the class. It is a fast filter for counts such as words, and it depends on the unit, so I scale first."

---

## 6. Multicollinearity and VIF

Two columns that say the same thing (radius and perimeter) add little, and in a linear model they make the weights jump (Day 7 and Day 8). A filter that finds them **does not need the label**: the **variance inflation factor (VIF)** of Day 8.

```text
VIF_j = 1 ÷ (1 − R²_j)       R²_j = how well the OTHER columns predict column j
```

**By hand.** Two columns with correlation r = 0.9: each is predicted by the other with `R² = r² = 0.81`, so `VIF = 1 ÷ (1 − 0.81) = 5.26`. With r = 0.99, `VIF = 1 ÷ 0.0199 = 50`. A shortcut: **the VIFs are the diagonal of the inverse of the correlation matrix.** The usual limit is 5 or 10 (a habit, not a law).

**The recipe:** remove the column with the biggest VIF, calculate all VIFs again, repeat until all are below 10.

```python
import numpy as np
from sklearn.model_selection import cross_val_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from select_tools import cancer_tables, cv_splitter, scaled_logistic

real, extended, y, names, train, val = cancer_tables()
X, t = real[train], y[train]
def vif(table):
    return np.diag(np.linalg.inv(np.corrcoef(table.T)))

first = vif(X)
check = [variance_inflation_factor(np.column_stack([np.ones(len(X)), X]), j + 1) for j in range(30)]
print("same as statsmodels:", bool(np.allclose(first, check)), "| columns with VIF above 10:", int((first > 10).sum()), "of 30")
print("biggest:", [(str(names[j]), round(float(first[j]))) for j in np.argsort(-first)[:3]])
keep = list(range(30))
while vif(X[:, keep]).max() > 10:
    keep.pop(int(np.argmax(vif(X[:, keep]))))
print("columns left:", len(keep), "of 30")
for title, columns in [("all 30 columns", list(range(30))), (f"{len(keep)} columns, all VIF below 10", keep)]:
    print(f"{title:28s} CV AUC {cross_val_score(scaled_logistic(), X[:, columns], t, cv=cv_splitter(), scoring='roc_auc').mean():.4f}")
```
```output
same as statsmodels: True | columns with VIF above 10: 24 of 30
biggest: [('mean perimeter', 4456), ('mean radius', 4146), ('worst radius', 887)]
columns left: 16 of 30
all 30 columns               CV AUC 0.9936
16 columns, all VIF below 10 CV AUC 0.9925
```

24 of the 30 real columns have a VIF above 10: radius, perimeter and area are almost the same number (`mean perimeter` has a VIF of about 4,500). After the recipe, 16 columns are left (**47% removed**) and the CV score is almost the same. VIF **never looks at the target**, so it can remove a column that predicts well but is copied by another one, and it cannot tell noise from signal: a pure noise column has a VIF near 1 and survives.

**Quick check:** a column has VIF = 1. What does this tell you about the other columns?

**Interview answer:**
> "Multicollinearity means that input columns are strongly related to each other. VIF measures it as one over one minus R squared, where R squared comes from predicting the column from the others. I drop the highest VIF, repeat, and check the model score. VIF ignores the target and does not remove noise columns."

---

## 7. Wrappers: ask the model

A **wrapper** uses the model itself as the judge. It tries sets of columns, scores each set by CV, and keeps the best.

| Method | How | Fits (for d columns, k to keep) |
|---|---|---|
| **Forward selection** | start with nothing; add the one column that helps most; repeat k times | about `d × k` sets |
| **Backward elimination** | start with all; remove the least useful column; repeat | about `d × (d − k)` sets |
| **RFE** (recursive feature elimination) | fit the model, remove the columns with the smallest weights, fit again | `d − k` fits (cheap) |

Each set is scored with 5-fold CV, so multiply by 5. We write forward selection and compare with scikit-learn's `SequentialFeatureSelector` (72 columns, keep 5 → `(72 + 71 + 70 + 69 + 68) × 5 = 1,750` model fits).

```python
import numpy as np
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from select_tools import cancer_tables, cv_splitter

real, extended, y, names, train, val = cancer_tables()
scaler = StandardScaler().fit(extended[train])
Z, t = scaler.transform(extended[train]), y[train]
def model():
    return LogisticRegression(max_iter=5000)

chosen = []
for step in range(5):
    best_score, best_j = max((cross_val_score(model(), Z[:, chosen + [j]], t, cv=cv_splitter(), scoring="roc_auc").mean(), -j)
                             for j in range(Z.shape[1]) if j not in chosen)
    chosen.append(-best_j)
    print(f"step {step + 1}: add {names[-best_j]:22s} CV AUC {best_score:.4f}")
library = SequentialFeatureSelector(model(), n_features_to_select=5, direction="forward", scoring="roc_auc", cv=cv_splitter()).fit(Z, t)
print("same 5 columns as scikit-learn:", set(chosen) == set(np.where(library.get_support())[0]))
fitted = model().fit(Z[:, chosen], t)
print("validation AUC with these 5 columns:", round(roc_auc_score(y[val], fitted.decision_function(scaler.transform(extended[val])[:, chosen])), 4))
```
```output
step 1: add worst perimeter        CV AUC 0.9806
step 2: add worst concave points   CV AUC 0.9898
step 3: add worst texture          CV AUC 0.9934
step 4: add area error             CV AUC 0.9952
step 5: add compactness error      CV AUC 0.9961
same 5 columns as scikit-learn: True
validation AUC with these 5 columns: 0.9908
```

All five columns are real, and the CV AUC (0.9961) is higher than the CV AUC of all 30 columns (0.9936). **A warning in the numbers:** on the validation rows the same 5 columns give 0.9908, lower than 0.9961. Forward selection compared 72 columns many times, always with the **same folds**, and kept the winner, so the winner's CV score is partly luck. This is the **optimism of the search**. The cure is a check on rows that did not take part in the search (the validation rows), or a second, outer CV. (With 85 validation rows, 0.9908 is itself noisy: it is still above the 0.9840 of the 30-column model on the same rows.)

```python
import numpy as np
from sklearn.feature_selection import RFE, SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from select_tools import cancer_tables, cv_splitter

real, extended, y, names, train, val = cancer_tables()
Z, t = StandardScaler().fit_transform(real[train]), y[train]
def model():
    return LogisticRegression(max_iter=5000)

sets = {"forward": SequentialFeatureSelector(model(), n_features_to_select=8, direction="forward", scoring="roc_auc", cv=cv_splitter()).fit(Z, t),
        "backward": SequentialFeatureSelector(model(), n_features_to_select=8, direction="backward", scoring="roc_auc", cv=cv_splitter()).fit(Z, t),
        "RFE": RFE(model(), n_features_to_select=8).fit(Z, t)}
chosen = {name: set(np.where(s.get_support())[0]) for name, s in sets.items()}
for name, s in chosen.items():
    print(f"{name:9s}", sorted(str(names[j]) for j in s))
print("in all three:", len(chosen["forward"] & chosen["backward"] & chosen["RFE"]), "| forward and backward share:", len(chosen["forward"] & chosen["backward"]), "of 8")
```
```output
forward   ['area error', 'compactness error', 'mean radius', 'smoothness error', 'worst concave points', 'worst concavity', 'worst perimeter', 'worst texture']
backward  ['compactness error', 'mean concavity', 'mean perimeter', 'radius error', 'smoothness error', 'symmetry error', 'worst symmetry', 'worst texture']
RFE       ['area error', 'radius error', 'worst area', 'worst concave points', 'worst perimeter', 'worst radius', 'worst smoothness', 'worst texture']
in all three: 1 | forward and backward share: 3 of 8
```

The three wrappers pick **different** sets from the same 30 columns, because the columns are related (radius, perimeter, area are interchangeable) and each method is **greedy**: it never goes back. So when two columns are copies of each other, which one is chosen is partly chance. This is why we measure **stability** in section 9.

**Quick check:** forward selection of 5 columns from 100 columns, 5-fold CV. About how many model fits?

**Interview answer:**
> "A wrapper tries sets of columns with the real model. Forward selection adds the best column one at a time, backward elimination removes the worst, and RFE removes the columns with the smallest weights. They find sets that suit the model, but they are slow, greedy, and the search itself can overfit, so I check on data that did not take part."

---

## 8. Embedded: the model chooses

An **embedded** method selects columns **while the model trains**.

**L1 (Lasso) logistic regression** (Day 14): the penalty `λ Σ |wⱼ|` pushes the weights of useless columns **to exactly 0**. In scikit-learn the strength is `C = 1 ÷ λ`: a **small C** is a strong penalty and keeps few columns. **Tree importance** (Day 27, Day 29): how much a column lowered the impurity in the forest. **Permutation importance** (Day 29): shuffle one column of the **validation** rows and see how much the score drops.

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from select_tools import cancer_tables

real, extended, y, names, train, val = cancer_tables()
scaler = StandardScaler().fit(extended[train])
Z, Zv, t, tv = scaler.transform(extended[train]), scaler.transform(extended[val]), y[train], y[val]
print("   C   columns kept   of them noise   validation AUC")
for C in [0.01, 0.03, 0.1, 0.3, 1]:
    m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000, random_state=0).fit(Z, t)
    kept = np.where(m.coef_[0] != 0)[0]
    print(f"{C:5.2f}   {len(kept):11d}   {int(np.sum((kept >= 30) & (kept < 70))):13d}   {roc_auc_score(tv, m.decision_function(Zv)):14.4f}")
forest = RandomForestClassifier(300, random_state=0, n_jobs=-1).fit(Z, t)
permutation = permutation_importance(forest, Zv, tv, scoring="roc_auc", n_repeats=20, random_state=0).importances_mean
for title, score in [("tree importance", forest.feature_importances_), ("permutation importance", permutation)]:
    top = np.argsort(-score)[:10]
    print(f"{title:22s} noise columns in the top 10: {int(np.sum((top >= 30) & (top < 70)))} | best 3:", [str(names[j]) for j in top[:3]])
print("noise columns with a permutation importance of 0 or less:", int(np.sum(permutation[30:70] <= 0)), "of 40")
```
```output
   C   columns kept   of them noise   validation AUC
 0.01             2               0           0.9698
 0.03             4               0           0.9754
 0.10             7               0           0.9821
 0.30            20              10           0.9840
 1.00            39              26           0.9889
tree importance        noise columns in the top 10: 0 | best 3: ['worst area', 'worst perimeter', 'mean concave points']
permutation importance noise columns in the top 10: 0 | best 3: ['mean concave points', 'area error', 'worst concave points']
noise columns with a permutation importance of 0 or less: 22 of 40
```

- **C is the dial.** A small C keeps 2 to 7 columns and **no** noise. At C = 0.3 and C = 1, the model lets 10 and 26 noise columns in, **and the validation AUC only moves a little** (0.982, 0.984, 0.989). A weaker penalty is not always better for selection: you must also **look at what enters**.
- The forest finds no noise column in its top 10, with both scores.
- **Permutation importance** can say "this column is useless": for 22 of the 40 noise columns it is 0 or below (it can be a little negative by chance). Tree importance never says 0: every column that is used at least once gets some credit.

**Limit of embedded methods:** they depend on the model. A column dropped by an L1 logistic regression may be useful to a tree. (scikit-learn 1.8 prints a `FutureWarning` for `penalty="l1"`: the setting will be renamed in version 1.10. The code still works.)

**Quick check:** C is made smaller. Will the L1 model keep more or fewer columns?

**Interview answer:**
> "Embedded methods select columns while the model trains. L1 regularisation sets the weights of useless columns to exactly zero, and tree importance counts how much a column reduces the impurity. Permutation importance, calculated on validation rows, is a more honest check. They are cheap, but they depend on the model."

---

## 9. Measure: the score against the number of columns, and the stability

We take the top k columns of four methods, **inside the pipeline**: each fold selects its columns from the training part only. The four selectors are in `method_makers()` of [select_tools.py](select_tools.py): mutual information (a filter), RFE with a logistic regression (a wrapper), L1 logistic regression and forest importance (both embedded). The score is the CV AUC on the training rows.

```python
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from select_tools import cancer_tables, cv_splitter, method_makers, scaled_logistic

real, extended, y, names, train, val = cancer_tables()
X, t = extended[train], y[train]
sizes = [1, 2, 3, 5, 8, 10, 15, 20, 30, 72]
print(f"{'columns kept':18s}" + "".join(f"{k:>7d}" for k in sizes))
for name, make in method_makers().items():
    row = [cross_val_score(make_pipeline(StandardScaler(), make(k), scaled_logistic()[-1]), X, t, cv=cv_splitter(), scoring="roc_auc").mean() for k in sizes]
    print(f"{name:18s}" + "".join(f"{value:7.3f}" for value in row))
```
```output
columns kept            1      2      3      5      8     10     15     20     30     72
mutual info         0.978  0.981  0.984  0.992  0.991  0.992  0.991  0.995  0.994  0.990
RFE                 0.971  0.985  0.985  0.990  0.993  0.994  0.992  0.990  0.987  0.990
L1 logistic         0.980  0.993  0.991  0.992  0.993  0.994  0.993  0.994  0.993  0.990
forest importance   0.978  0.980  0.992  0.991  0.990  0.992  0.991  0.995  0.990  0.990
```

![CV AUC against the number of columns kept, for four methods](plots/score_curve.png)

- Every method reaches 0.99 with **8 columns**. From there the curves are flat. Most values are at or a little **above** the 0.990 of all 72 columns (the last column): fewer columns, and not worse. (Only RFE with 30 columns is clearly below it: 0.987.)
- The differences between methods (a few thousandths) are **smaller than the noise** of CV. We do not rank the methods by this table.
- With **1 or 2 columns** the scores differ more (0.971 to 0.993): the first columns are the best columns of each method, and these are not the same.

**Stability.** A good selection should not change when the training rows change a little. We select 10 columns inside each of the 5 training folds and compare the 5 sets with the **Jaccard index**: `|A ∩ B| ÷ |A ∪ B|` (1 = the same set, 0 = nothing in common), averaged over all pairs of folds.

```python
import itertools
import numpy as np
from sklearn.preprocessing import StandardScaler
from select_tools import cancer_tables, cv_splitter, method_makers

real, extended, y, names, train, val = cancer_tables()
X, t = extended[train], y[train]
print("method              mean Jaccard   noise columns chosen in the 5 folds")
for name, make in method_makers().items():
    sets = []
    for fold_train, _ in cv_splitter().split(X, t):
        Z = StandardScaler().fit_transform(X[fold_train])
        sets.append(set(np.where(make(10).fit(Z, t[fold_train]).get_support())[0]))
    jaccard = np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)])
    print(f"{name:18s} {jaccard:12.2f}   {[int(sum(30 <= j < 72 for j in s)) for s in sets]}")
```
```output
method              mean Jaccard   noise columns chosen in the 5 folds
mutual info                1.00   [0, 0, 0, 0, 0]
RFE                        0.61   [0, 0, 0, 0, 0]
L1 logistic                0.79   [0, 0, 0, 0, 1]
forest importance          0.89   [0, 0, 0, 0, 0]
```

**Mutual information is the most stable** (1.00: the same 10 columns in every fold), then the forest (0.89), L1 (0.79) and **RFE (0.61)**. RFE changes most because radius, perimeter and area are interchangeable (section 7): a small change in the rows changes which one wins. Mutual information is stable because it scores each column **alone**, and so it keeps all the copies. **Stable does not mean best**, and unstable does not mean useless: the columns that are **always** chosen are the safest part of the set. Only L1 chose a noise column, once.

**Quick check:** two selectors give the same CV score. One has a Jaccard of 0.95 across folds and the other 0.5. Which one would you trust more to explain the model to a doctor?

**Interview answer:**
> "I plot the CV score against the number of columns and keep the smallest set at the start of the plateau. I also check the stability: how much the chosen set changes across folds. A set that changes a lot is a sign that the columns are interchangeable or the data is small."

---

## 10. Why select inside cross-validation

Day 21 showed a leak with the labels. Selection is exactly that leak. A pure-noise table (made for practice: 60 rows, 500 random columns, random labels, so the true accuracy is 50%):

```python
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
X, y = rng.normal(size=(60, 500)), rng.integers(0, 2, 60)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
outside = cross_val_score(LogisticRegression(max_iter=1000), SelectKBest(f_classif, k=10).fit_transform(X, y), y, cv=cv).mean()
inside = cross_val_score(make_pipeline(SelectKBest(f_classif, k=10), LogisticRegression(max_iter=1000)), X, y, cv=cv).mean()
print("choose 10 columns on ALL rows, then CV:", round(outside, 2), "| choose inside each fold:", round(inside, 2), "| truth: 0.50")
```
```output
choose 10 columns on ALL rows, then CV: 0.77 | choose inside each fold: 0.53 | truth: 0.50
```

Choosing the 10 columns on **all** rows lets the validation rows of each fold vote on which columns look good. Out of 500 random columns, a few look good on these 60 rows by chance. They were chosen with the labels of **all** rows, so they also look good on the held-out rows of every fold. The model "learns" a pattern that is not there, and the score is far above 0.5. With the selection inside the pipeline, the score goes back to about 0.5, as it should. **Rule:** any step that uses the labels (selection, LDA, target encoding) belongs inside the pipeline, fitted on the training part only.

**Quick check:** is the VIF filter of section 6 also a leak when it is fitted on all the rows? (Hint: does it read the labels?)

**Interview answer:**
> "Feature selection uses the labels, so if I select columns on all the data before cross-validation, the held-out rows influence the choice. The score becomes too good, and with many columns and few rows it can be pure chance. I put the selector inside a pipeline, so it is fitted on the training part of each fold only."

---

## 11. The improve ladder: all columns → filter → wrapper → embedded, and PCA

We use the **30 real columns** now. Every version is scored by CV on the training rows (the choice rule) and once on the validation rows (the check). The rule from the map: **keep the smallest set whose CV AUC is within 0.01 of the best CV AUC of its family**, k from 1 to 30.

```python
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from select_tools import cancer_tables, cv_splitter, scaled_logistic, vif_keep

warnings.filterwarnings("ignore")
real, extended, y, names, train, val = cancer_tables()
X, t, Xv, tv = real[train], y[train], real[val], y[val]
def logistic():
    return LogisticRegression(max_iter=5000)
def mi_scores(A, b):
    return mutual_info_classif(A, b, random_state=0)
families = {
    "V2 filter: mutual information": lambda k: make_pipeline(StandardScaler(), SelectKBest(mi_scores, k=k), logistic()),
    "V3 wrapper: RFE": lambda k: make_pipeline(StandardScaler(), RFE(logistic(), n_features_to_select=k), logistic()),
    "V4 embedded: L1 logistic": lambda k: make_pipeline(StandardScaler(), SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=5000, random_state=0), max_features=k, threshold=-np.inf), logistic()),
    "V5 extraction: PCA": lambda k: make_pipeline(StandardScaler(), PCA(k), logistic()),
}
def report(name, model, columns, width=None):
    folds = cross_val_score(model, X[:, columns], t, cv=cv_splitter(), scoring="roc_auc")
    model.fit(X[:, columns], t)
    print(f"{name:34s}{width or len(columns):8d}{folds.mean():9.4f}{roc_auc_score(tv, model.decision_function(Xv[:, columns])):12.4f}")

print(f"{'version':34s}{'columns':>8}{'CV AUC':>9}{'validation':>12}")
report("V0 all 30 columns", scaled_logistic(), list(range(30)))
report("V1 filter: VIF below 10", scaled_logistic(), vif_keep(X))                 # the recipe of section 6: no labels read
for name, make in families.items():
    scores = {k: cross_val_score(make(k), X, t, cv=cv_splitter(), scoring="roc_auc").mean() for k in [1, 2, 3, 5, 8, 10, 15, 20, 30]}
    k = min(size for size, s in scores.items() if s >= max(scores.values()) - 0.01)      # the smallest set within 0.01 of the best
    report(name, make(k), list(range(30)), width=k)
```
```output
version                            columns   CV AUC  validation
V0 all 30 columns                       30   0.9936      0.9840
V1 filter: VIF below 10                 16   0.9925      0.9815
V2 filter: mutual information            5   0.9915      0.9723
V3 wrapper: RFE                          2   0.9919      0.9698
V4 embedded: L1 logistic                 3   0.9846      0.9741
V5 extraction: PCA                       2   0.9922      0.9846
```

Read the ladder:
- **V1 (VIF) removes 14 of 30 columns (47%) and keeps the score**: CV 0.9925 against 0.9936, validation 0.9815 against 0.9840. The losses are 0.1 and 0.25 points of AUC. The five CV folds themselves differ by about 0.6 points (their standard deviation), so we cannot measure a loss. This is the day's goal: more than 30% of the columns removed with **no loss** in the score that we can measure.
- **The 1% rule picks very small sets** (2 to 5 columns): the AUC is already near 1, so every family is above 0.98 with a handful of columns. On the validation rows, **V2, V3 and V4 are 1.0 to 1.4 points below V0**. So "within 0.01" is **not** "no loss" here, and for a cancer screening 1% may be too much. The tolerance depends on the cost of a mistake (Day 22).
- **V5 (PCA, 2 axes)** matches V0 on the validation rows: the first two axes of the scaled data hold 64% of the variance (Day 37). But its 2 columns are **mixtures** of all 30, so we cannot say which measurement matters. Selection gives a list of names.
- The validation set has 85 rows (29 malignant), so a gap of a point or two in AUC is not reliable. Do not rank V2 to V5 from this table.

**Error analysis (V1, validation rows).** Which rows does the model get wrong, and are they the same rows as with all 30 columns?

```python
import numpy as np
from select_tools import cancer_tables, scaled_logistic, vif_keep

real, extended, y, names, train, val = cancer_tables()
X, t, Xv, tv = real[train], y[train], real[val], y[val]
keep = vif_keep(X)
for name, columns in [("all 30 columns", list(range(30))), (f"VIF filter, {len(keep)} columns", keep)]:
    model = scaled_logistic().fit(X[:, columns], t)
    wrong = np.where(model.predict(Xv[:, columns]) != tv)[0]
    print(f"{name:26s} wrong rows (validation positions): {wrong.tolist()} | missed malignant: {int(np.sum(tv[wrong] == 1))} | false alarms: {int(np.sum(tv[wrong] == 0))}")
```
```output
all 30 columns             wrong rows (validation positions): [5, 58] | missed malignant: 2 | false alarms: 0
VIF filter, 16 columns     wrong rows (validation positions): [5] | missed malignant: 1 | false alarms: 0
```

The 30-column model makes two mistakes, and the 16-column model makes one of them (row 5): row 58 is right with fewer columns. One row is 1.2 points of accuracy, so this is **not** a difference to trust. Row 5 is wrong with both column sets, so dropping the 14 columns did not cause this mistake. All mistakes are **missed malignant** tumours, the costly kind. For a screening test we would lower the threshold (Day 22), whatever the column set.

**Quick check:** V5 uses PCA. Can you tell a doctor which measurement the model looks at?

**Interview answer:**
> "I improve step by step: all columns, a filter, a wrapper, an embedded method, and I compare with PCA. I choose the smallest set within a tolerance of the best CV score, then check once on validation. The tolerance depends on the cost of a mistake, and one or two rows of a small validation set are not a reliable difference."

---

## 12. Libraries, the workflow and the day summary

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `VarianceThreshold` | removes columns with variance at or below a limit | constant columns | depends on the unit |
| `SelectKBest(score_func, k)` | keeps the k best by `f_classif`, `chi2`, `mutual_info_classif` | a fast filter | `chi2` needs non-negative columns; put it in a `Pipeline` |
| `statsmodels … variance_inflation_factor` | VIF of one column | linear models | add a constant column; ignores the target |
| `RFE`, `RFECV` | recursive elimination (`RFECV` chooses k by CV) | a model with weights or importances | greedy and not very stable |
| `SequentialFeatureSelector` | forward or backward search | few columns, a cheap model | many fits; the search can overfit |
| `SelectFromModel` | keeps columns by weights or importance | L1 models, forests | depends on the model; `max_features` to fix the size |
| `permutation_importance` | drop of the score when a column is shuffled | an honest check on validation rows | slow; split importance between copies |

| Idea | One line |
|---|---|
| Selection | keeps original columns; easy to explain |
| Extraction | builds mixed columns (PCA, LDA); compresses more |
| Filter | score per column, no model; fast; misses teamwork |
| Wrapper | tries sets with the model; slow; greedy |
| Embedded | the model chooses; depends on the model |
| Mutual information, chi², VIF | MI: any link; chi²: non-negative, scale first; VIF: copies among columns |
| Inside CV | selection uses labels, so it belongs in the pipeline |

**Done when:** you removed at least 30% of the columns with no loss in the score (V1 removed 47%), and you can explain all seven lines of the idea table aloud.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
