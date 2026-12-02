# Day 20 — Answers

[← Day page](README.md)

**Open this only after you try.**

## Quick checks

| Check | Answer |
|---|---|
| 1 | A **false positive** (FP): the model said "cancer", but the person is healthy. It is a false alarm. |
| 2 | 199 of 200 people are healthy, so the accuracy is **0.995**. The recall for the illness is **0**: it finds nobody. |
| 3 | F1 = 2 × 0.5 × 0.5 ÷ (0.5 + 0.5) = **0.5**. When precision and recall are equal, F1 is the same number. |
| 4 | Both go **up** (or stay the same). A lower threshold calls more rows positive, so it can add true positives and false positives, and it can never remove one. |
| 5 | In **80%** of the random pairs (one spam, one good email), the spam email gets the higher score. |
| 6 | **0.02**, the positive share. A random model has precision 0.02 at every recall. |
| 7 | Class C has 2 true rows and the model found 0 of them: recall = 0 ÷ 2 = **0**. |
| 8 | **Recall**. A human check (a false alarm) is cheap, and a missed cheater (a false negative) is the expensive mistake. Look at precision too, so that the humans are not flooded. |
| 9 | ROC-AUC only needs the **order** of the scores, and V1 ranks most churners above most other customers. But its scores for churners are mostly **below 0.5** (two thirds of them), so at threshold 0.5 it calls few of them positive. A lower threshold would find more (Day 22). Its PR-AUC (0.699, against 0.91 and 0.92 for V2 and V3) also shows that its ranking is weaker than the other two. |
| 10 | For example: the change in use over the last months, calls to customer service, the date when the contract ends, or a price change. Any column that shows a change over time. |

## Done when (paper exercise): TP = 30, FP = 20, FN = 10, TN = 940
- precision = 30 ÷ (30 + 20) = **0.60**
- recall = 30 ÷ (30 + 10) = **0.75**
- F1 = 2 × 30 ÷ (2 × 30 + 20 + 10) = 60 ÷ 90 = **0.667** (check: 2 × 0.60 × 0.75 ÷ 1.35 = 0.667)
- FPR = 20 ÷ (20 + 940) = **0.021**
- accuracy = (30 + 940) ÷ 1,000 = **0.97**

## Final task (example answer)
1. The accuracy 0.953 is much better than the baseline 0.837 ("nobody leaves"), a gain of 11.6 points.
2. The model finds 80.5% of the churners (62 of 77), and 90% of its alarms are real (62 of 69).
3. I think a missed churner costs more, because we lose the customer's future income, while a false alarm only costs a discount offer. But I would ask the business for the real numbers.
4. Next I would look at the threshold (many missed churners have scores of 0.10 to 0.45) and at the missed customers, who often did not complain.
5. About 20 of 100 churners would be missed (1 − 0.805), but the validation set has only 77 churners, so the real number could easily be anywhere between 10 and 30. A cross-validation on all the training rows (Day 40) would give a steadier number.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
