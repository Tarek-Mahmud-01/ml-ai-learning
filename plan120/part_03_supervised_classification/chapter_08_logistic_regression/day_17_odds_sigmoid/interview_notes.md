# Day 17 — Interview notes

[← Chapter page](../README.md)

Cover the answer, say yours aloud, then compare.

**1. Why not use linear regression for classification?**
It can predict values below 0 or above 1, so they are not probabilities. Squared error also lets easy points far from the boundary pull the line and move the boundary. Logistic regression fixes both.

**2. What are odds, and how do they differ from probability?**
Odds are p divided by one minus p. A probability of 0.75 gives odds of 3, or "3 to 1". Probability is between 0 and 1. Odds go from 0 to infinity, and odds of 1 mean 50 percent.

**3. What is the log-odds (logit)?**
The natural log of the odds. It can be any real number, and it is symmetric: p and 1 − p give the same size with opposite signs. That is what a linear score can produce.

**4. Why the sigmoid?**
Logistic regression says that the log-odds are a linear score z. Solving for p gives 1 / (1 + e^(−z)), the sigmoid. It is the inverse of the logit, it squashes any score into 0 to 1, and it is smooth.

**5. What is the derivative of the sigmoid, and why does it matter?**
It is sigma times one minus sigma. It is largest at z = 0 (0.25) and almost zero far away. Training uses it to compute gradients (Day 18).

**6. What exactly does logistic regression model?**
It models the log-odds of the positive class as a linear function of the features. The probability then follows from the sigmoid.

**7. How do you read a coefficient?**
It is the change in the log-odds for a one-unit rise of that feature, with the other features fixed. e to the coefficient is the odds ratio: the factor by which the odds are multiplied.

**8. A coefficient is 0.7. What does it mean?**
e^0.7 is about 2.0, so one more unit doubles the odds, with the other features fixed. It does not double the probability.

**9. Does a one-unit rise change the probability by a fixed amount?**
No. The same odds ratio gives a small change in p near 0 or 1 and a big change near 0.5. In our example the odds ratio was 3.02 each time, but p moved by 0.07, 0.21 and 0.03.

**10. Where is the decision boundary, and what shape is it?**
Where the score is zero, so p = 0.5 with the usual limit. It is a line (or a flat plane) in the features that you give the model. For a curved boundary you add features such as squares, or use another model.

**11. Why is it called regression if it classifies?**
It fits a linear model to the log-odds, which is a number. The final use, with a threshold, is classification.

**12. Why must you check which class is positive?**
The sign of every weight, and the odds ratios, depend on it. If you swap the classes, the weights change sign and the odds ratios become reciprocals. In scikit-learn's breast cancer data 0 means malignant, so I check by code.

**13. Is a threshold of 0.5 the same as z at least 0?**
Yes, because the sigmoid of 0 is 0.5 and the sigmoid always rises. The 0.5 limit itself is a choice, and it can be moved to fit the cost of each mistake.

**14. What baseline do you compare with?**
The majority-class baseline: always answer the most common class of the training rows. On our validation rows it was right 56 of 85 times, so a model must beat 0.6588, not 0.5.

**15. Is a bigger weight a more important feature?**
Not by itself. The size depends on the feature's unit. I compare with a common step, such as one standard deviation, and I am careful with features that are strongly related to each other.

**16. How do you avoid overflow in the sigmoid?**
The formula e^z / (1 + e^z) breaks for large z. I use `scipy.special.expit`, or I compute with e^(−|z|), which is never above 1.

**17. Does logistic regression show cause and effect?**
No. A weight shows a link in this data. Other causes, selection or chance can create it.

**18. What happens when the classes can be split perfectly?**
The likelihood keeps rising when the weights grow, so there is no best finite answer. A penalty on the weights (the `C` setting) stops this. Day 18 explains it.

## Last-minute card
```text
odds = p / (1 - p)           log-odds = ln(odds) = z = w.x + b
p = sigmoid(z) = 1 / (1 + e^(-z))      sigmoid(-z) = 1 - sigmoid(z)
label = 1 if p >= 0.5  (same as z >= 0)     boundary: z = 0 (a straight line)
weight w -> odds multiplied by e^w (one unit, other features fixed)
not a change in probability; depends on the unit; not a cause
compare with the majority baseline; say which class is positive
```
