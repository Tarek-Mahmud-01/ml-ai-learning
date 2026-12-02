# Day 22 — Interview notes: the 20 questions of the checkpoint (Days 16 to 22)

[← Day page](README.md)

Cover the answer, say yours aloud, then compare. The questions go day by day, so each one reminds you of a day.

**1. (Day 16) Regression and classification: what is the difference, and why predict probabilities?**
Regression predicts a number, classification predicts a category. A probability is more useful than a label: it can be ranked, it can be compared with a cost, and it shows how sure the model is.

**2. (Day 16) Explain Bayes' theorem with an example. What are the prior and the posterior?**
P(A|B) = P(B|A) · P(A) ÷ P(B). In a medical test, the prior is how common the illness is. The posterior is the chance of the illness after a positive test. When the illness is rare, most positive tests can still be false alarms.

**3. (Day 16) Independent or uncorrelated?**
Independent means one variable tells you nothing about the other. Uncorrelated means only that there is no straight-line relationship. Independent variables are uncorrelated, but uncorrelated variables can still depend on each other (for example y = x²).

**4. (Day 17) Why not use linear regression for 0/1 labels? Why the sigmoid?**
A line gives any number, also below 0 and above 1, so it is not a probability. The sigmoid squashes any score into 0 to 1. The model is linear in the log-odds.

**5. (Day 17) How do you read a logistic regression coefficient?**
It is the change of the log-odds for one more unit of the feature. e to the power of the coefficient is the odds ratio: the odds are multiplied by that number. It is not a change in the probability.

**6. (Day 18) Why cross-entropy and not MSE for classification?**
Cross-entropy (log loss) is the negative log-likelihood of yes/no data, so minimizing it is maximum likelihood. It punishes confident mistakes hard, and its gradient is simply p − y.

**7. (Day 18) What is the gradient of the logistic loss, and what does C do?**
The gradient with respect to the weights is Xᵀ(p − y) ÷ n, the same shape as linear regression. In scikit-learn, C is the inverse of the L2 penalty strength: a small C means a strong penalty and small weights.

**8. (Day 19) Softmax or sigmoid? Why subtract the maximum score?**
Softmax when exactly one of K classes is true, one sigmoid per label when several can be true. With two classes softmax is the sigmoid of the score difference. Subtracting the maximum avoids overflow and does not change the result.

**9. (Day 19) One-vs-Rest, One-vs-One or multinomial?**
OvR trains K yes/no models, OvO trains K(K−1)/2 and they vote, multinomial trains all scores together with softmax. I compare them by cross-validation.

**10. (Day 20) What are precision, recall and F1?**
Precision is TP ÷ (TP + FP), recall is TP ÷ (TP + FN), F1 is their harmonic mean 2PR ÷ (P + R). Lowering the threshold raises recall and lowers precision.

**11. (Day 20) What does ROC-AUC mean? ROC-AUC or PR-AUC?**
ROC-AUC is the probability that a random positive row scores higher than a random negative row. It looks too good when positives are rare, because FPR divides by the many negatives. For rare positives I use PR-AUC and compare it with the positive share.

**12. (Day 20) Fraud and spam: which metric for each?**
Fraud: a miss is expensive, so recall at an affordable precision. Spam: a false alarm (a good email in spam) is expensive, so precision or FPR.

**13. (Day 20) Macro, micro and weighted averages?**
Macro averages the per-class scores (every class counts equally), weighted uses the class sizes, micro pools all counts (equal to accuracy for single-label problems).

**14. (Day 21) Why does accuracy fail with 98% "normal" rows? What can you do?**
"Always normal" has 98% accuracy and finds nothing. I use recall, precision and PR-AUC, class weights or resampling, and a threshold chosen from the costs.

**15. (Day 21) Why must SMOTE (and scaling) be done inside the cross-validation? Name a leakage example.**
Otherwise information from the validation rows reaches the training step, and the score is too good. Examples: scaling before the split, resampling before the split, a feature that is only known after the event.

**16. (Day 22) How do you choose a threshold?**
From the costs. For calibrated probabilities, predict positive when p is above C_FP ÷ (C_FP + C_FN). Then I check with a sweep over the validation rows, and I never use the test rows for this.

**17. (Day 22) What is calibration, and when does it matter?**
A model is calibrated if "70%" is right about 70% of the time. It matters when I use the probability as a number: a cost threshold, a risk shown to a person, or a combination with other probabilities. For pure ranking (AUC) it does not matter.

**18. (Day 22) How do you check calibration, and how do you fix it?**
With a reliability diagram (predicted against real share in bins) and the Brier score. I fix it with `CalibratedClassifierCV`: sigmoid for few rows, isotonic for many rows, learned from out-of-fold predictions. It can also make no difference, as it did for the random forest in the lesson.

**19. (Day 22) Brier score or AUC: which tells you if the probabilities are honest?**
The Brier score (and log loss). AUC only looks at the order of the scores. Cubing all the scores keeps the AUC and makes the Brier score much worse.

**20. (Checkpoint) Walk me through your churn project from data to API.**
Split 70/15/15 with a fixed seed, baseline "nobody leaves", compare models by PR-AUC on validation rows, calibrate the best, choose the threshold from the costs, check the test rows once. Then serve it with FastAPI, validate the input with pydantic, and test the routes with a test client.

## Last-minute card
```text
cost = C_FP·FP + C_FN·FN          threshold t* = C_FP / (C_FP + C_FN)   (only for calibrated p)
Brier = mean((p − y)²)            baseline = about s(1 − s), s = share of positives
calibrated: "70%" is right 70% of the time → reliability diagram, Brier, log loss
CalibratedClassifierCV: sigmoid (few rows) | isotonic (many rows) | out-of-fold
AUC = ranking only; calibration = the numbers
choose on validation rows, test rows ONCE
API: GET /health, POST /predict, pydantic input checks (422), TestClient tests
```
