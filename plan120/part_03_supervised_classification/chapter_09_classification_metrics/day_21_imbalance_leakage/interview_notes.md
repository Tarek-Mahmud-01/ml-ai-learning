# Day 21 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. Why does accuracy fail on imbalanced data?**
It counts every row the same, so the big class decides it. With 2% fraud, a model that always says "no fraud" has 98% accuracy and finds nothing. I compare with the majority baseline, and I look at recall, precision and PR-AUC.

**2. What is a good metric for a rare positive class?**
PR-AUC (average precision), recall at a precision I can afford, and F1. Their random baseline for PR-AUC is the share of positives. ROC-AUC can look very good because the false-positive rate divides by the huge negative class.

**3. What are class weights?**
A number that multiplies the loss of each class. The balanced rule is `n ÷ (k × n_c)`, so every class has the same total weight. It is the same as copying the rare rows, but cheaper.

**4. What does a class weight do to the model?**
It raises recall and lowers precision, because the model calls more rows positive. It usually does not improve the ranking (PR-AUC): it moves the operating point along the same curve. The probabilities are no longer calibrated.

**5. What is SMOTE?**
It makes new minority rows. It picks a minority row, picks one of its k nearest minority neighbours, and puts a new point on the line between them: `x_new = x + λ(x_nn − x)`, with λ between 0 and 1.

**6. What are the weak points of SMOTE?**
It uses distances, so I scale the columns first. A point between two rows can be nonsense for a yes/no or cyclic column (use `SMOTENC` or encode). It adds no new information. It needs more than `k` minority rows. And it must only be used inside the training folds.

**7. Random over-sampling or under-sampling?**
Over-sampling copies minority rows: it keeps all the data, but a flexible model can memorise the copies. Under-sampling deletes majority rows: it is fast, but it throws data away. I try class weights first, and the other methods when they do not help.

**8. What is a Tomek link?**
Two rows of different classes that are each other's nearest neighbour. They sit on the border (or one is noise). SMOTE-Tomek removes them after SMOTE, to clean the border.

**9. Why must SMOTE be used only inside cross-validation?**
If I make new rows before the folds, the copies or neighbours of one row sit in the fitting folds and the row itself in the scored fold, so the model has seen the answer. The scored rows also become balanced, so precision is wrong. In our test a forest got an F1 of 0.98 with SMOTE before CV, and 0.47 with SMOTE inside the folds.

**10. How do you choose the threshold?**
From the cost of each mistake. I take out-of-fold scores (from `cross_val_predict`), find the cut with the best F1 or the lowest cost, and check it once on the validation rows. The validation rows must not choose the cut.

**11. Do weights, SMOTE and a lower threshold give different results?**
Often they are close, because all three move the point along one precision-recall curve. In our tests, a tuned threshold was as good as weights or SMOTE and the cheapest. SMOTE helped most with a model that was too careful, such as a forest with a rare class.

**12. What is data leakage?**
The model used information that it will not have in real use: information from the validation rows, the test rows or the future, or a column that contains the answer. The score then looks better than the real performance.

**13. Name three examples of leakage.**
(1) A preprocessing step (scaling, imputing, feature selection, SMOTE) fitted on all rows before the split. (2) A column that is known only after the outcome, such as "chargeback filed" in a fraud table. (3) The same row, customer or patient on both sides of the split, or a random split of data in time order.

**14. Which leakage is the most dangerous?**
A step that uses the labels, such as feature selection or target encoding. With 100 rows and 1,000 noise columns, selecting 10 columns before CV gave an accuracy of 0.78 on random labels, where the truth is 0.5. Scaling before the split changed almost nothing on our table.

**15. How do you prevent leakage?**
Split first. Put every step in a `Pipeline`, so that cross-validation fits it on the fitting folds only. Choose with CV, and look at the test rows once. Ask for every column: "do I know this at prediction time?"

**16. How do you catch leakage in someone else's notebook?**
I read the order of the steps: is anything fitted before the split? I check the metric and the baseline. I look for a score that is too good (a single column with an AUC near 1, a test score far above the CV score). I ask how the settings were chosen, and if rows can appear on both sides.

**17. Why use stratified folds for imbalanced data?**
A random fold can contain very few rare rows, or none. A stratified fold keeps the class share, so every fold has about the same number of rare rows.

## Last-minute card
```text
accuracy lies when one class is rare → baseline, recall, PR-AUC (baseline = positive share)
class weight w = n / (k * n_c)   (= copying rows; moves the point, not the curve)
SMOTE: x_new = x + lam * (x_nn - x)   scale first, inside the folds only
Tomek link: nearest to each other, different classes
choose the cut on out-of-fold scores, from the cost
leakage = a step fitted on all rows, a column from the future, twins on both sides
a step that uses labels leaks the most. Use a Pipeline.
```
