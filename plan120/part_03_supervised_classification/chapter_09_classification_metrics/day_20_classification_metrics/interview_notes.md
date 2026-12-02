# Day 20 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is a confusion matrix?**
A table that counts the four outcomes of a yes/no model: true positives, false positives, false negatives and true negatives. Every other metric is calculated from these four numbers. In scikit-learn the rows are the truth and class 0 comes first: `[[TN, FP], [FN, TP]]`.

**2. What are precision and recall?**
Precision is TP ÷ (TP + FP): of the rows we called positive, how many are really positive. Recall is TP ÷ (TP + FN): of the real positives, how many we found.

**3. When is accuracy misleading?**
When one class is rare, or when mistakes have different costs. A model that never finds a rare positive can still have 99% accuracy. I compare it with the majority-class baseline.

**4. What is F1, and why a harmonic mean?**
F1 = 2PR ÷ (P + R). It is the harmonic mean of precision and recall, so it is high only when both are high. A model with precision 1.0 and recall 0.01 has F1 about 0.02, not 0.5.

**5. What is the precision–recall trade-off?**
A lower threshold finds more positives (higher recall) but adds false alarms (lower precision). A higher threshold does the opposite. You cannot raise both by moving the threshold.

**6. What does ROC-AUC mean?**
It is the probability that a random positive row gets a higher score than a random negative row. It measures the ranking quality over all thresholds.

**7. What do ROC-AUC of 0.5 and below 0.5 mean?**
0.5 is a coin: no ranking skill. Below 0.5 means the model ranks the wrong way, so reversing the scores would help (or something is wrong, such as flipped labels).

**8. ROC-AUC or PR-AUC?**
ROC-AUC when the classes are about equal. PR-AUC (average precision) when positives are rare and I care about them, because FPR divides by the many negatives and hides false alarms. I always compare PR-AUC with the positive share.

**9. What PR-AUC does a random model get?**
About the share of positives. For a dataset with 2% positives, a random model gets about 0.02.

**10. What is the false-positive rate?**
FP ÷ (FP + TN): the share of real negatives that raise a false alarm. Specificity is 1 − FPR. It is the x-axis of the ROC curve.

**11. Does AUC depend on the threshold? Does it tell me if my probabilities are right?**
No to both. AUC uses only the order of the scores. Dividing all scores by 10 keeps the AUC but changes every threshold metric. For probability quality I use log loss, the Brier score and a calibration curve (Day 22).

**12. Macro, micro and weighted averages?**
Macro averages the per-class scores, so each class counts equally. Weighted uses the class sizes. Micro pools all counts: for single-label problems it equals accuracy. I use macro when the rare classes matter.

**13. How do you choose the metric?**
From the cost of each mistake. If a miss is expensive (fraud, disease), I watch recall at an affordable precision. If a false alarm is expensive (a good email in spam), I watch precision. With rare positives, PR-AUC and F1.

**14. A fraud model has 99.8% accuracy. What do you ask?**
What the baseline is, how many frauds there are, and what the recall and precision are. If 99.8% of the payments are good, "never fraud" has the same accuracy.

**15. How do you build an ROC curve from scores?**
Sort the rows by score, highest first. Walk down the list: each positive moves the point up by 1 ÷ (all positives), each negative moves it right by 1 ÷ (all negatives). For equal scores, count the whole group at once.

**16. What is average precision?**
The sum over thresholds of (recall now − recall before) × precision now. It is the usual way to compute PR-AUC.

**17. Why does the positive class matter?**
Precision, recall and F1 are calculated for one class. If I swap which class is "positive", their values change. I always say which class is positive, and I set `pos_label` when the labels are not 0 and 1.

**18. Is 0.5 the right threshold?**
Not by default. It is only the value where the model's probability says "more likely yes than no". The best threshold comes from the costs (Day 22), and I choose it on validation data, not on the test set.

**19. Which rows do you use to choose the threshold and the model?**
Validation data (or cross-validation). The test rows are used once, at the end, to report the final number.

## Last-minute card
```text
precision = TP/(TP+FP)     recall = TP/(TP+FN)     FPR = FP/(FP+TN)
F1 = 2PR/(P+R) = 2TP/(2TP+FP+FN)         accuracy = (TP+TN)/n
ROC-AUC = P(random positive scores above random negative)   random = 0.5
PR-AUC (average precision): random = share of positives
scikit-learn confusion matrix = [[TN, FP], [FN, TP]]
macro = classes equal | weighted = by class size | micro = pooled (= accuracy)
```
