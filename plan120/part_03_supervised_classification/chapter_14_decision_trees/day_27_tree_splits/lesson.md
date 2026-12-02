# Day 27 — How a decision tree chooses a split

[← Day page](README.md)

Until now, each model drew a boundary with distances, probabilities or a margin. Today we meet a model that asks **yes/no questions**, one column at a time. It is easy to read, and it is the base of Random Forest and boosting (Days 29 to 33).

**How to read:** read one section, answer the Quick check, then say the interview answer aloud.
**Code:** run the Python blocks from this day folder. Each result is shown under its code. Some blocks import [tree_tools.py](tree_tools.py): it holds the data loading and the same split functions that you write in the lesson.
**Your class notes** list entropy, Gini, information gain and gain ratio, and the two kinds of tree. All of them are here. Pruning and overfitting are Day 28.

---

## 1. The idea: a flowchart of questions

**A story.** In the game "20 questions" you ask "Is it an animal?" Each answer cuts the possible things in two. A good question cuts them into two **clear** groups. A bad question, such as "Does the name have a letter e?", cuts almost nothing.

**Definition:** a **decision tree** is a flowchart of yes/no questions. Each question looks at **one** column. A row follows the answers down the tree until it reaches the end, and the end gives the prediction.

| Word | Meaning |
|---|---|
| **node** | one box with a question (or an end) |
| **root** | the first node, at the top |
| **split** | the question in a node, and the act of dividing the rows with it |
| **branch** | one answer to a question, and the line that follows it |
| **leaf** | an end node: no question, only a prediction |
| **depth** | how many questions you can meet on the longest path |
| **pure** | a group in which all rows have the same answer |

Here is the tree we will build in section 4, for the question "do we play outside?":

```text
                 Outlook?
          /         |         \
       sunny     overcast     rain
         |           |          |
     Humidity?      YES       Wind?
      /     \                 /    \
   high   normal           weak   strong
    NO      YES             YES     NO
```

**How the tree learns** (the idea of the whole day): (1) at a node, list every question you could ask; (2) score each question by how much **purer** the groups become; (3) keep the best one and split the rows; (4) do the same inside each new group, until a group is pure or a stop rule says halt (Day 28).

The tree is **greedy**: at each node it takes the best question for **now**. It never looks ahead. The rest of today is about step 2: how to give a score to a question.

**Quick check:** in the picture, how many leaves are there, and what is the depth?

**Interview answer:**
> "A decision tree is a flowchart of yes/no questions on single columns. It learns by choosing, at each node, the question that makes the groups purest, and then repeating inside each group."

---

## 2. Impurity: how mixed is a group?

**A story.** A bag has 14 balls: 9 green ("yes") and 5 red ("no"). A bag with only green balls is **pure**. A bag with 7 and 7 is as mixed as it can be. We want a number for "how mixed".

**Definition:** **impurity** is a number that is **0 for a pure group** and bigger for a more mixed group. Two famous choices:

```text
Gini      = 1 − Σ pᵢ²
entropy   = − Σ pᵢ · log₂(pᵢ)
```

`Σ` means "add up over all classes". `pᵢ` is the **share** of class i in the group (a number from 0 to 1).

**New math: log₂.** `log₂(x)` answers: "2 to which power gives x?" Examples: `log₂(8) = 3` because 2³ = 8; `log₂(1) = 0`; `log₂(½) = −1`. A share `p` is at most 1, so `log₂(p)` is zero or negative. The minus sign in front makes entropy positive. If a class has p = 0, we count `p·log₂(p)` as 0. You met entropy on Day 18. Entropy is measured in **bits**: roughly, the average number of yes/no questions you need to learn the class of a random row.

### By hand: 9 yes and 5 no
```text
p(yes) = 9 ÷ 14 = 0.6429          p(no) = 5 ÷ 14 = 0.3571

Gini    = 1 − (0.6429² + 0.3571²) = 1 − (0.4133 + 0.1276) = 0.4592
entropy = −(0.6429 × log₂ 0.6429 + 0.3571 × log₂ 0.3571)
        = −(0.6429 × (−0.6374) + 0.3571 × (−1.4854))
        = 0.4098 + 0.5305 = 0.9403
```

For **two classes** with the share p of "yes": a pure group (p = 0 or 1) gives 0. The 50 / 50 group is the worst: Gini = 0.5 and entropy = 1.

```python
import numpy as np


def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()                      # the share of each class
    return 1 - np.sum(p ** 2)


def entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p)) + 0.0           # + 0.0 only turns -0.0 into 0.0


def show(name, labels):
    print(f"{name:13s}Gini {gini(labels):.4f}   entropy {entropy(labels):.4f}")


show("9 yes, 5 no", ["yes"] * 9 + ["no"] * 5)
show("14 yes", ["yes"] * 14)
show("7 yes, 7 no", ["yes"] * 7 + ["no"] * 7)
show("3 classes", [0, 1, 2])
print("share of yes   Gini  entropy")
for share in [0.1, 0.25, 0.5, 0.75, 0.9]:
    group = ["yes"] * int(share * 100) + ["no"] * (100 - int(share * 100))
    print(f"   {share:4.2f}       {gini(group):.3f}  {entropy(group):.3f}")
```
```output
9 yes, 5 no  Gini 0.4592   entropy 0.9403
14 yes       Gini 0.0000   entropy 0.0000
7 yes, 7 no  Gini 0.5000   entropy 1.0000
3 classes    Gini 0.6667   entropy 1.5850
share of yes   Gini  entropy
   0.10       0.180  0.469
   0.25       0.375  0.811
   0.50       0.500  1.000
   0.75       0.375  0.811
   0.90       0.180  0.469
```

![Gini and entropy for two classes](plots/impurity_curves.png)

Both curves have the same shape. Entropy is just bigger (its top is 1, the Gini top is 0.5). With three equal classes the top values are larger still (Gini 0.667, entropy 1.585).

Gini uses squares and is a little faster. Entropy uses logarithms. In scikit-learn, `criterion="gini"` is the default and `criterion="entropy"` is the other choice.

**When it is a bad choice:** impurity says nothing about **which class is the costly one**. A group of 99 healthy and 1 sick has a tiny impurity, yet the sick one may matter most (see section 9).

**Quick check:** group A has 10 rows, all "yes". Group B has 5 "yes" and 5 "no". What is the Gini impurity of each?

**Interview answer:**
> "Impurity measures how mixed a group is. Gini is one minus the sum of squared class shares, and entropy is minus the sum of share times log base 2 of the share. Both are zero for a pure group and highest for an even mix."

---

## 3. Information gain: how good is a question?

**A story.** Before the question, the bag is mixed. The question sorts the balls into two or three smaller bags. If the small bags are **purer** than the big bag, the question helped. We measure how much impurity **dropped**.

**Definition:** **information gain (IG)** is the impurity of the parent group minus the **weighted average** impurity of the child groups. With Gini instead of entropy, we call it **Gini gain**.

```text
IG = H(parent) − Σ (nᵢ ÷ n) · H(childᵢ)
```

`H` is the impurity (entropy here). `n` is the number of rows in the parent. `nᵢ` is the number of rows in child i. The factor `nᵢ ÷ n` is the **weight**: a big child counts more than a small one.

### The data: 14 days (a classic teaching table)
This tiny table is **made for practice** (it is a classic textbook example by J. R. Quinlan). The goal `play` says if we play outside.

| Day | outlook | temperature | humidity | wind | play |
|---|---|---|---|---|---|
| 1 | sunny | hot | high | weak | no |
| 2 | sunny | hot | high | strong | no |
| 3 | overcast | hot | high | weak | yes |
| 4 | rain | mild | high | weak | yes |
| 5 | rain | cool | normal | weak | yes |
| 6 | rain | cool | normal | strong | no |
| 7 | overcast | cool | normal | strong | yes |
| 8 | sunny | mild | high | weak | no |
| 9 | sunny | cool | normal | weak | yes |
| 10 | rain | mild | normal | weak | yes |
| 11 | sunny | mild | normal | strong | yes |
| 12 | overcast | mild | high | strong | yes |
| 13 | overcast | hot | normal | weak | yes |
| 14 | rain | mild | high | strong | no |

### Steps
(1) List the questions: for a text column, one branch for each value. (2) Split the rows into groups with each question. (3) Find the impurity of each group. (4) Take the weighted average, with the share of rows as weight. (5) IG = parent impurity − that average. (6) The tree keeps the question with the **highest** IG. The code does steps 2 to 5; you do them by hand once.

### By hand: the question "outlook?"
```text
parent: 9 yes, 5 no                      H = 0.9403   (section 2)
sunny:    5 days, 2 yes, 3 no            H = −(0.4 × log₂0.4 + 0.6 × log₂0.6) = 0.9710
overcast: 4 days, 4 yes                  H = 0
rain:     5 days, 3 yes, 2 no            H = 0.9710

weighted average = 5/14 × 0.9710 + 4/14 × 0 + 5/14 × 0.9710 = 0.3468 + 0 + 0.3468 = 0.6935
IG(outlook)      = 0.9403 − 0.6935 = 0.2467
```

```python
import numpy as np
from tree_tools import entropy, gini, play_tennis


def information_gain(parent, groups, kind="entropy"):
    impurity = {"gini": gini, "entropy": entropy}[kind]
    n = sum(len(g) for g in groups)
    return impurity(parent) - sum(len(g) / n * impurity(g) for g in groups)


table = play_tennis()
play = table["play"].to_numpy()
print(f"parent: {(play == 'yes').sum()} yes, {(play == 'no').sum()} no | entropy {entropy(play):.4f}, Gini {gini(play):.4f}")
print("question      groups (yes/no)                        info gain  Gini gain")
for column in ["outlook", "temperature", "humidity", "wind"]:
    values = sorted(table[column].unique())
    groups = [play[(table[column] == v).to_numpy()] for v in values]
    shape = " | ".join(f"{v} {(g == 'yes').sum()}/{(g == 'no').sum()}" for v, g in zip(values, groups))
    print(f"{column:12s}  {shape:38s} {information_gain(play, groups):.4f}     {information_gain(play, groups, 'gini'):.4f}")
```
```output
parent: 9 yes, 5 no | entropy 0.9403, Gini 0.4592
question      groups (yes/no)                        info gain  Gini gain
outlook       overcast 4/0 | rain 3/2 | sunny 2/3    0.2467     0.1163
temperature   cool 3/1 | hot 2/2 | mild 4/2          0.0292     0.0187
humidity      high 3/4 | normal 6/1                  0.1518     0.0918
wind          strong 3/3 | weak 6/2                  0.0481     0.0306
```

Outlook has the highest gain under **both** measures, so it is the root. Its group "overcast" is already **pure**: all 4 days are "yes".

**When it is a bad choice:** IG only tells which question is best **now**. A question that looks weak alone may be strong after another question (a greedy tree can miss it). And IG likes columns with many different values (section 7).

**Quick check:** a question sends all 14 days to the same child. What is its information gain?

**Interview answer:**
> "Information gain is the parent's entropy minus the weighted average entropy of the children. It shows how much a question reduces uncertainty. The tree picks the question with the highest gain."

---

## 4. The whole tree by hand, and the same table in scikit-learn

We repeat the steps inside each child. A pure child becomes a leaf.

```python
from tree_tools import entropy, play_tennis

table = play_tennis()
for value in ["sunny", "rain"]:
    part = table[table["outlook"] == value]
    labels = part["play"].to_numpy()
    gains = {}
    for column in ["temperature", "humidity", "wind"]:
        children = [labels[(part[column] == v).to_numpy()] for v in part[column].unique()]
        gains[column] = entropy(labels) - sum(len(c) / len(labels) * entropy(c) for c in children)
    print(f"outlook = {value}: {len(part)} days, entropy {entropy(labels):.3f} | gain of", {k: round(g, 3) for k, g in gains.items()})
```
```output
outlook = sunny: 5 days, entropy 0.971 | gain of {'temperature': 0.571, 'humidity': 0.971, 'wind': 0.02}
outlook = rain: 5 days, entropy 0.971 | gain of {'temperature': 0.02, 'humidity': 0.02, 'wind': 0.971}
```

- **sunny** (5 days): humidity has gain 0.971, the whole entropy. Both children are pure: "high" is all no, "normal" is all yes. Done.
- **rain** (5 days): wind has gain 0.971: "weak" is all yes, "strong" is all no. Done.
- **overcast** (4 days): pure at once.

That is the tree of section 1: **5 leaves**, depth 2, and it is right on all 14 days.

### The same table in scikit-learn
scikit-learn trees need **numbers**, so we turn each text value into a 0/1 column (one-hot, Day 10). It also asks only **binary** questions ("is outlook = overcast?"), never a three-way question. So its tree can have another shape. Let us see which questions it picks first.

```python
import itertools

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from tree_tools import information_gain, play_tennis

table = play_tennis()
X = pd.get_dummies(table.drop(columns="play"), prefix_sep="=").astype(int)    # one 0/1 column for each value
play = table["play"].to_numpy()


def best_questions(rows):
    gains = {}
    for column in X.columns:
        yes = (X[column] == 1).to_numpy() & rows
        no = (X[column] == 0).to_numpy() & rows
        if yes.any() and no.any():
            gains[column] = information_gain(play[rows], [play[yes], play[no]])
    return [(c, round(g, 4)) for c, g in sorted(gains.items(), key=lambda item: -item[1])[:3]]


print("best questions, all 14 days:      ", best_questions(np.ones(14, dtype=bool)))
print("best questions, not-overcast days:", best_questions((X["outlook=overcast"] == 0).to_numpy()))

tree = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(X, play)
node = tree.tree_
print("scikit-learn asks first:", X.columns[node.feature[0]], "| then, on the not-overcast days:", X.columns[node.feature[node.children_left[0]]])
print("scikit-learn tree: leaves", tree.get_n_leaves(), "| right on the 14 days:", tree.score(X, play))


def hand_tree(day):                                  # our tree from section 1
    if day.outlook == "overcast":
        return "yes"
    if day.outlook == "sunny":
        return "yes" if day.humidity == "normal" else "no"
    return "yes" if day.wind == "weak" else "no"


print("hand tree = scikit-learn tree on the 14 days:", all(hand_tree(d) == p for d, p in zip(table.itertuples(), tree.predict(X))))
every = pd.DataFrame(list(itertools.product(["sunny", "overcast", "rain"], ["hot", "mild", "cool"],
                                            ["high", "normal"], ["weak", "strong"])), columns=table.columns[:4])
codes = pd.get_dummies(every, prefix_sep="=").astype(int).reindex(columns=X.columns, fill_value=0)
agree = sum(hand_tree(d) == p for d, p in zip(every.itertuples(), tree.predict(codes)))
print(f"on all {len(every)} possible days the two trees agree on {agree}")
```
```output
best questions, all 14 days:       [('outlook=overcast', 0.226), ('humidity=high', 0.1518), ('humidity=normal', 0.1518)]
best questions, not-overcast days: [('humidity=high', 0.2781), ('humidity=normal', 0.2781), ('temperature=hot', 0.2365)]
scikit-learn asks first: outlook=overcast | then, on the not-overcast days: humidity=normal
scikit-learn tree: leaves 7 | right on the 14 days: 1.0
hand tree = scikit-learn tree on the 14 days: True
on all 36 possible days the two trees agree on 33
```

**Reading the output.**
- The first question is the same idea as ours: **outlook**. Because scikit-learn asks only yes/no, it cuts out "overcast" first (gain 0.226, a little less than the three-way gain 0.2467, because a binary question sees less).
- Among the other days, **humidity** wins. ("humidity=high" and "humidity=normal" are the same question seen from two sides, so they tie.) This agrees with our "sunny" step.
- Our tree and the scikit-learn tree give the **same answer on all 14 days**. They **differ** on some days that are not in the table: the table has no rows for those, so no tree can know. With few rows, different trees can fit equally well. The count 33 also depends on `random_state`, which breaks ties between questions with equal gain: with the seeds 0 to 4 we saw 33 or all 36 days in agreement.

**Quick check:** why does scikit-learn's first question say "outlook=overcast <= 0.50" and not "outlook = overcast"?

**Interview answer:**
> "At each node the tree tries all questions, computes the information gain of each, and keeps the best one. Then it repeats inside each child until the groups are pure or a stop rule applies. scikit-learn trees ask binary questions only."

---

## 5. Numeric columns: where to cut?

**A story.** "Does the student pass?" depends on hours of study, a **number**. A tree cannot make one branch for each value. It asks: "hours **≤ some number**?" Which number?

**Steps:** (1) sort the values of the column and carry the labels along. (2) The candidate cuts are the **halfway points** between each two neighbours with **different** values: a column with k different values has k − 1 candidates. (3) For each candidate, find the left rows (≤ cut), the right rows (> cut) and the gain. (4) Keep the cut with the highest gain; if two tie, keep the first.

### By hand (made-up numbers)
Six students, hours 1 to 6, and `passed` = 0, 0, 0, 1, 0, 1. Parent Gini = 1 − ((4/6)² + (2/6)²) = **0.4444**.

| Cut | Left labels | Right labels | Gini left | Gini right | Weighted | Gain |
|---|---|---|---|---|---|---|
| 1.5 | 0 | 0 0 1 0 1 | 0 | 0.48 | 5/6 × 0.48 = 0.4 | 0.0444 |
| 2.5 | 0 0 | 0 1 0 1 | 0 | 0.5 | 4/6 × 0.5 = 0.3333 | 0.1111 |
| **3.5** | 0 0 0 | 1 0 1 | 0 | 0.4444 | 3/6 × 0.4444 = 0.2222 | **0.2222** |
| 4.5 | 0 0 0 1 | 0 1 | 0.375 | 0.5 | 0.25 + 0.1667 = 0.4167 | 0.0278 |
| 5.5 | 0 0 0 1 0 | 1 | 0.32 | 0 | 5/6 × 0.32 = 0.2667 | 0.1778 |

(The right group of cut 1.5 is 0, 0, 1, 0, 1. Gini = 1 − ((3/5)² + (2/5)²) = 0.48.) The best question is "hours ≤ 3.5".

```python
import numpy as np
from tree_tools import gini


def all_cuts(x, y):
    """Every halfway point between neighbouring different values, with its Gini gain."""
    order = np.argsort(x)
    x, y = np.asarray(x)[order], np.asarray(y)[order]
    result = []
    for i in range(1, len(x)):
        if x[i] != x[i - 1]:
            left, right = y[:i], y[i:]
            weighted = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
            result.append(((x[i - 1] + x[i]) / 2, gini(y) - weighted))
    return result


hours = [1, 2, 3, 4, 5, 6]
passed = [0, 0, 0, 1, 0, 1]
for cut, gain in all_cuts(hours, passed):
    print(f"cut {cut}: gain {gain:.4f}")
print("best cut:", max(all_cuts(hours, passed), key=lambda pair: pair[1])[0])
```
```output
cut 1.5: gain 0.0444
cut 2.5: gain 0.1111
cut 3.5: gain 0.2222
cut 4.5: gain 0.0278
cut 5.5: gain 0.1778
best cut: 3.5
```

Now a real column: `worst radius` of the breast-cancer data (Day 1 split, **training rows only**). In scikit-learn the number 0 means malignant (the first line of the output checks it). `cancer_split` turns the labels around, so **1 = malignant** is the positive class.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from tree_tools import best_threshold, cancer_split

names = load_breast_cancer().target_names
print(f"scikit-learn: 0 = {names[0]}, 1 = {names[1]}. In our table 1 = malignant (the positive class).")
X, y, _, _ = cancer_split()
x = X["worst radius"].to_numpy()
cut, gain = best_threshold(x, y, "gini")
print(f"{len(y)} training rows, {len(np.unique(x))} different values -> {len(np.unique(x)) - 1} candidate cuts")
print(f"my best cut: worst radius <= {cut:.3f} (Gini gain {gain:.4f})")
stump = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X[["worst radius"]], y)
print(f"scikit-learn's one-question tree: worst radius <= {stump.tree_.threshold[0]:.3f}")
left = x <= cut
print(f"left: {left.sum()} rows, {y[left].sum()} malignant | right: {(~left).sum()} rows, {y[~left].sum()} malignant")
```
```output
scikit-learn: 0 = malignant, 1 = benign. In our table 1 = malignant (the positive class).
398 training rows, 338 different values -> 337 candidate cuts
my best cut: worst radius <= 16.795 (Gini gain 0.3471)
scikit-learn's one-question tree: worst radius <= 16.795
left: 265 rows, 23 malignant | right: 133 rows, 129 malignant
```

Scikit-learn does the same search. A one-question tree is called a **stump**. Its numbers may differ after the sixth digit, because scikit-learn works with 32-bit numbers.

**Why it works for any scale:** the cut is a place **in the order** of the values. If you multiply the column by 1000, the order does not change, so the same rows go left and right (see section 10).

**When it is a bad choice:** a column with thousands of different values gives thousands of candidates, and some cut may look good only by luck on a small training set. Day 28 shows the damage.

**Quick check:** a column has the values 1, 2, 2, 3. How many candidate cuts are there, and which?

**Interview answer:**
> "For a numeric column, the tree sorts the values and tries the midpoint between each two different neighbours as a cut. It computes the gain for each and keeps the best. The question is then 'value ≤ cut?'."

---

## 6. Gini or entropy: do they choose the same split?

**Measure it.** We find the best cut of **each** of the 30 columns with Gini and with entropy, and compare. Then we grow two small trees.

```python
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from tree_tools import best_threshold, cancer_split

X, y, X_val, y_val = cancer_split()
best = {kind: {c: best_threshold(X[c], y, kind) for c in X.columns} for kind in ["gini", "entropy"]}
same_cut = sum(np.isclose(best["gini"][c][0], best["entropy"][c][0]) for c in X.columns)
gains = pd.DataFrame({kind: {c: v[1] for c, v in found.items()} for kind, found in best.items()})
print(f"same best cut under both criteria: {same_cut} of {len(X.columns)} columns")
print("rank correlation of the 30 best gains:", round(gains["gini"].corr(gains["entropy"], method="spearman"), 3))
print("top 3 by Gini gain:   ", list(gains["gini"].nlargest(3).index))
print("top 3 by entropy gain:", list(gains["entropy"].nlargest(3).index))
trees = {k: DecisionTreeClassifier(criterion=k, max_depth=3, random_state=0).fit(X, y) for k in ["gini", "entropy"]}
for kind, tree in trees.items():
    print(f"{kind:8s} depth 3: nodes {tree.tree_.node_count:2d}, train {tree.score(X, y):.4f}, validation {tree.score(X_val, y_val):.4f}")
same = (trees["gini"].predict(X_val) == trees["entropy"].predict(X_val)).sum()
print(f"the two depth-3 trees give the same answer for {same} of {len(y_val)} validation rows")
```
```output
same best cut under both criteria: 21 of 30 columns
rank correlation of the 30 best gains: 0.995
top 3 by Gini gain:    ['worst radius', 'mean concave points', 'worst perimeter']
top 3 by entropy gain: ['worst radius', 'mean concave points', 'worst area']
gini     depth 3: nodes 15, train 0.9799, validation 0.8824
entropy  depth 3: nodes 13, train 0.9749, validation 0.8941
the two depth-3 trees give the same answer for 84 of 85 validation rows
```

![Gini gain and entropy gain along the cuts of worst radius](plots/gain_curve.png)

What the numbers show:
- The best cut is the **same** for most columns, the **ranking** of the columns is almost the same, and both criteria choose the same root question.
- The trees **do** differ below the root: the numbers of nodes are different, and the validation scores differ by one row. One row is more than one point of accuracy (1 ÷ 85), so this does **not** show that one criterion is better.

This is a **usual** result, not a law: on the three-class wine data, in lesson 4 of [dataset_practice.md](dataset_practice.md), the two criteria choose different root questions. Do not choose between them by a story. Try both with cross-validation if it matters, as you did with models on Day 26.

**Quick check:** the two trees agree on the root question but not on the rest. Does this mean one of them is wrong?

**Interview answer:**
> "Gini and entropy are two impurity measures with the same shape. They usually choose the same or very similar splits, so the choice rarely matters much. Gini is the scikit-learn default and a little faster."

---

## 7. Gain ratio: when many values cheat

Imagine a column with a **different value in every row**, such as a day number. Each group has one row, so each group is **pure**. The information gain is the **whole** parent entropy, the highest possible. But the question is useless for a new row.

**Definition:** **gain ratio** divides the gain by the **split information**, which is the entropy of the **group sizes**:

```text
split information = − Σ (nᵢ ÷ n) · log₂(nᵢ ÷ n)          gain ratio = IG ÷ split information
```

Many small groups give a large split information, so the ratio punishes them. (C4.5, a classic tree algorithm of J. R. Quinlan, uses it.)

**By hand, outlook** (groups of 5, 4 and 5 days): split information = 2 × (5/14 × 1.4854) + 4/14 × 1.8074 = 1.0609 + 0.5164 = 1.5774. Gain ratio = 0.2467 ÷ 1.5774 = **0.1564**.

```python
import numpy as np
from tree_tools import gain_ratio, information_gain, play_tennis

table = play_tennis()
table["day_number"] = range(1, 15)                    # an ID: a different value in every row
play = table["play"].to_numpy()
print("column        groups  info gain  split information  gain ratio")
for column in ["outlook", "temperature", "humidity", "wind", "day_number"]:
    groups = [play[(table[column] == v).to_numpy()] for v in table[column].unique()]
    share = np.array([len(g) / len(play) for g in groups])
    split_info = -np.sum(share * np.log2(share))
    print(f"{column:12s}{len(groups):7d}  {information_gain(play, groups):9.4f}  {split_info:17.4f}  {gain_ratio(play, groups):10.4f}")
```
```output
column        groups  info gain  split information  gain ratio
outlook           3     0.2467             1.5774      0.1564
temperature       3     0.0292             1.5567      0.0188
humidity          2     0.1518             1.0000      0.1518
wind              2     0.0481             0.9852      0.0488
day_number       14     0.9403             3.8074      0.2470
```

- The ID has the **top** information gain (0.9403) and the top gain ratio (0.2470). The ratio **shrinks** its lead a lot (from 3.8 times the best real column to 1.6 times) but **does not remove** it. Never give an ID column to a tree: remove it before you start.
- For the real columns, the ratio **narrows** the gap between outlook (0.1564) and humidity (0.1518), because outlook has 3 groups and humidity only 2.
- scikit-learn has **no** gain ratio. Its trees ask binary questions, which limits this bias.

**Quick check:** why is a day number a bad question for a tree?

**Interview answer:**
> "Information gain favours columns with many distinct values, because many tiny groups look pure. Gain ratio divides the gain by the entropy of the group sizes to reduce that bias. IDs must still be removed."

---

## 8. Regression trees: variance reduction

A **classification tree** predicts a class. A **regression tree** predicts a **number**. The idea is the same. Only the impurity changes: it is the **variance** of the target in the group, and a leaf predicts the **mean** of its rows.

```text
Var(S) = (1 ÷ n) · Σ (yᵢ − mean)²           reduction = Var(parent) − Σ (nᵢ ÷ n) · Var(childᵢ)
```

This is the same formula as information gain, with variance as the impurity. scikit-learn calls it `criterion="squared_error"` (mean squared error). Note the division by **n**, not n − 1: the leaf's mean is the prediction, so the variance of a leaf is its mean squared error.

### By hand (made-up numbers)
Flat `size` 1 to 6, `price` = 10, 12, 11, 20, 22, 21. Mean = 96 ÷ 6 = 16. Squared differences: 36, 16, 25, 16, 36, 25 → sum 154 → Var = 154 ÷ 6 = **25.667**.
- Cut 3.5: left 10, 12, 11 (mean 11, Var = (1 + 1 + 0) ÷ 3 = 0.667). Right 20, 22, 21 (mean 21, Var 0.667). Weighted = 0.667. Reduction = 25.667 − 0.667 = **25.0**.
- Cut 2.5: left 10, 12 (Var 1). Right 11, 20, 22, 21 (mean 18.5, Var 19.25). Weighted = 2/6 × 1 + 4/6 × 19.25 = 13.167. Reduction = 12.5.

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from tree_tools import best_threshold, variance

size = np.array([1, 2, 3, 4, 5, 6])
price = np.array([10, 12, 11, 20, 22, 21])
print("variance of all prices:", round(variance(price), 3))
for cut in [2.5, 3.5]:
    left, right = price[size <= cut], price[size > cut]
    weighted = (len(left) * variance(left) + len(right) * variance(right)) / len(price)
    print(f"cut {cut}: left mean {left.mean():.0f}, right mean {right.mean():.0f}, reduction {variance(price) - weighted:.3f}")
cut, reduction = best_threshold(size, price, "variance")
print(f"my best cut: {cut} (reduction {reduction:.3f})")
stump = DecisionTreeRegressor(max_depth=1).fit(size.reshape(-1, 1), price)
print("scikit-learn stump: cut", stump.tree_.threshold[0], "| leaf predictions", stump.tree_.value.ravel()[1:])
```
```output
variance of all prices: 25.667
cut 2.5: left mean 11, right mean 18, reduction 12.500
cut 3.5: left mean 11, right mean 21, reduction 25.000
my best cut: 3.5 (reduction 25.000)
scikit-learn stump: cut 3.5 | leaf predictions [11. 21.]
```

The same search works on real data: you run it on the diabetes table in lesson 5 of [dataset_practice.md](dataset_practice.md).

**Quick check:** a leaf holds the target values 10, 12 and 14. What does the leaf predict?

**Interview answer:**
> "A regression tree picks the split that reduces the variance of the target most, which is the same as the squared error. Each leaf predicts the mean of its training rows."

---

## 9. The improve ladder: stump, depth 2, depth 3

We grow trees of growing **depth** on the breast-cancer training rows (398 rows, positive class = malignant) and look at the **validation** rows (85 rows: 29 malignant, 56 benign). The test rows are not used.

```python
from sklearn.tree import DecisionTreeClassifier
from tree_tools import cancer_split

X, y, X_val, y_val = cancer_split()
print(f"V1 always 'benign': validation accuracy {(y_val == 0).mean():.4f}")
for version, depth in [("V2 stump", 1), ("V3 depth 2", 2), ("V4 depth 3", 3)]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y)
    pred = tree.predict(X_val)
    found = ((pred == 1) & (y_val == 1)).sum()
    print(f"{version}: leaves {tree.get_n_leaves()}, train {tree.score(X, y):.4f}, validation {(pred == y_val).mean():.4f}, malignant found {found} of {y_val.sum()}")
```
```output
V1 always 'benign': validation accuracy 0.6588
V2 stump: leaves 2, train 0.9322, validation 0.8471, malignant found 20 of 29
V3 depth 2: leaves 4, train 0.9548, validation 0.8588, malignant found 27 of 29
V4 depth 3: leaves 8, train 0.9799, validation 0.8824, malignant found 24 of 29
```

Read the output as the ladder V1 to V4:
- Every tree beats the baseline by a wide margin. The **training** accuracy rises at every step, as expected.
- The **validation** accuracy rises too, but by only **1 or 2 rows** at each step (one row = 1.2 points), so we should not trust small gaps.
- **Be careful:** from V3 to V4 the accuracy went **up**, but the number of malignant tumours found went **down** (27 to 24). For cancer, a missed tumour is probably worse than a false alarm. Accuracy hides this. Day 20 shows how to choose the metric.

![The depth-3 tree](plots/tree_depth3.png)

### Error analysis: where are the 10 mistakes of V4?
```python
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from tree_tools import cancer_split

X, y, X_val, y_val = cancer_split()
tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
pred = tree.predict(X_val)
tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
print(f"true benign said benign {tn}, false alarms {fp}, missed malignant {fn}, found malignant {tp}")
train_leaf, val_leaf = tree.apply(X), tree.apply(X_val)
for leaf in np.unique(val_leaf[pred != y_val]):
    benign, malignant = np.bincount(y[train_leaf == leaf], minlength=2)
    here = val_leaf == leaf
    wrong = here & (pred != y_val)
    print(f"leaf {leaf:2d}: training rows [benign {benign}, malignant {malignant}] | validation rows {here.sum()}, wrong {wrong.sum()}, truly malignant among the wrong: {y_val[wrong].sum()}")
```
```output
true benign said benign 51, false alarms 5, missed malignant 5, found malignant 24
leaf  3: training rows [benign 231, malignant 3] | validation rows 48, wrong 2, truly malignant among the wrong: 2
leaf  6: training rows [benign 10, malignant 3] | validation rows 8, wrong 3, truly malignant among the wrong: 3
leaf  7: training rows [benign 1, malignant 16] | validation rows 5, wrong 1, truly malignant among the wrong: 0
leaf 13: training rows [benign 1, malignant 3] | validation rows 4, wrong 3, truly malignant among the wrong: 0
leaf 14: training rows [benign 0, malignant 124] | validation rows 20, wrong 1, truly malignant among the wrong: 0
```

The mistakes sit in a few leaves. Some leaves are **mixed already in training** (for example a leaf with 10 benign and 3 malignant rows): a tree with so few questions cannot separate them. Some small leaves (1 benign and 3 malignant rows) rest on **very few training rows**, so their answer is a weak guess. One mistake is in a big leaf (124 training rows, all malignant): a rare benign case. Day 28 asks what happens when we keep asking more questions.

**Quick check:** the tree of V4 has 8 leaves. Why does the training accuracy rise when we add depth?

**Interview answer:**
> "A deeper tree asks more questions, so it fits the training rows better. I check the validation rows to see if it also gets better there, and I look at which class the mistakes belong to, not only at accuracy."

---

## 10. Three practical notes

**1. Trees do not need scaling.** The cut is a place in the **order** of the values, so a change of unit does not change the questions. In lesson 6 of [dataset_practice.md](dataset_practice.md) you check this on the breast-cancer tree: the answers on the validation rows stay the same, and only the cut number changes.

**2. Do not read "feature importance" as the truth.** scikit-learn's `feature_importances_` is each column's share of the total impurity drop in the **one** tree you grew (the shares add up to 1). Many columns measure similar things (size, perimeter, area), so when you remove the top column and grow the tree again, another column takes its place. You see this in lesson 7 of the practice file. Day 29 shows a better method, **permutation importance**.

**3. Imbalanced classes.** A leaf predicts the **majority** class of its rows. If one class is rare (900 against 100), a tree can ignore it. Look at precision and recall (Day 20), consider `class_weight` in scikit-learn, and see Day 21 for resampling. This day does not cover that.

**Quick check:** you multiply a column by 1000. What changes in the tree?

**Interview answer:**
> "Trees do not need scaling, because they compare one column with a cut point and only the order matters. Impurity-based feature importance is unstable, especially when columns are similar, so I check it with permutation importance."

---

## 11. Libraries and day summary

| Tool | What it does | Use it when | Careful |
|---|---|---|---|
| `DecisionTreeClassifier` | classification tree | classes | text columns must be turned into numbers first; binary questions only |
| `DecisionTreeRegressor` | regression tree | a number as target | `criterion="squared_error"` is the variance reduction |
| `criterion="gini"` or `"entropy"` | the impurity | always set it, so it is clear | gain ratio does not exist in scikit-learn |
| `random_state` | breaks ties between equal questions | always | two equal-gain questions can give two different trees |
| `plot_tree`, `export_text` | draw the tree, or print it as text | always | a big tree is not readable |
| `pd.get_dummies` | text column to 0/1 columns | before the tree | one column for each value |

**Remember:** a tree is greedy · the best question now, not later · impurity says nothing about costs · never give an ID column to a tree · check mistakes by class.

**Done when:** your `information_gain` and `best_threshold` give the same numbers as the lesson, you can explain the whole "play tennis" tree on paper, and the first questions of your hand-made tree and scikit-learn's tree are the same.

**Next:** [practice by topic with datasets](dataset_practice.md) → [write the code](practice.py) → [results log](results_log.md).
