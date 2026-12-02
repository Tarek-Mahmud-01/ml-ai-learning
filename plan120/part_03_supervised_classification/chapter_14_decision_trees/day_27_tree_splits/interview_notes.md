# Day 27 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is a decision tree?**
A flowchart of yes/no questions on single columns. A row follows the answers down to a leaf, and the leaf gives the prediction: a class, or a number for a regression tree.

**2. How does a tree choose a split?**
At each node it tries every possible question, scores each one by how much purer the groups become, and keeps the best. Then it repeats inside each group.

**3. What is impurity? What is the difference between entropy and Gini?**
Impurity is a number that is 0 for a pure group and larger for a mixed group. Gini is 1 − Σp². Entropy is −Σ p·log₂p. Both are highest for an even mix and usually choose the same or very similar splits. Gini is a little faster.

**4. What is information gain?**
The parent's impurity (entropy) minus the weighted average impurity of the children. The weight is the share of rows in each child. The tree keeps the question with the highest gain.

**5. Compute the entropy of a group with 9 "yes" and 5 "no".**
p = 9/14 and 5/14. Entropy = −(0.643 · log₂0.643 + 0.357 · log₂0.357) = 0.940. The Gini impurity is 1 − (0.643² + 0.357²) = 0.459.

**6. How are numeric features split?**
The tree sorts the values and tries the midpoint between each two different neighbours as a cut. It computes the gain of each cut and keeps the best. The question is "value ≤ cut?".

**7. How are categorical features split?**
A textbook tree can make one branch for each value. scikit-learn needs numbers (for example one-hot columns) and asks only binary questions such as "outlook = overcast?".

**8. What is gain ratio and why is it used?**
Information gain likes columns with many different values: many tiny groups look pure. Gain ratio divides the gain by the entropy of the group sizes, to reduce this bias. C4.5 uses it. scikit-learn does not offer it. An ID column must still be removed.

**9. What does "greedy" mean for a tree?**
The tree takes the best question at each node and never looks ahead. The final tree is not guaranteed to be the best possible tree. A question that looks weak alone but is strong after another question can be missed.

**10. Do trees need feature scaling?**
No. A question compares one column with a cut, and only the order of the values matters. Scaling changes the cut number but not who goes left or right.

**11. What is the difference between a classification tree and a regression tree?**
A classification tree uses Gini or entropy, and a leaf predicts the majority class. A regression tree uses the variance (squared error) of the target, and a leaf predicts the mean of its rows.

**12. What is a stump?**
A tree with one question only (depth 1). It is a weak but useful baseline, and the building block of AdaBoost.

**13. Gini and entropy gave the same root on one dataset and different roots on another. Is that a problem?**
No. They are close in most cases, but not identical. I can try both with cross-validation. Neither is "right" in theory.

**14. Is feature importance from a tree reliable?**
Not by itself. It depends on the one tree that was grown, and credit moves to other columns when columns carry similar information. I check it with permutation importance on validation data.

**15. A tree on an imbalanced dataset ignores the rare class. What do you do?**
I look at precision and recall, not only accuracy. I can use class weights or resample the training rows, and I may move the decision threshold.

## Last-minute card
```text
Gini    = 1 − Σp²             entropy = −Σ p·log₂p          pure group = 0
IG      = H(parent) − Σ (n_i / n) · H(child_i)
numeric : sort, try midpoints between different neighbours, keep the highest gain
gain ratio = IG ÷ split information (reduces the bias to many values)
regression tree : impurity = variance, leaf = mean
greedy · no scaling needed · remove ID columns · importance is not the truth
```
