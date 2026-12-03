# Day 31 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is gradient boosting?**
A model made of many small trees added one after another. It starts from a simple answer (the mean). Each new tree is trained on the residuals of the model so far, and a small part of its answer is added.

**2. Why is it called *gradient* boosting?**
For squared error, the residual `y − F` is the negative slope (gradient) of the loss with respect to the prediction. Adding a tree that fits the residuals is a step of gradient descent, but in the space of functions. With another loss, the tree learns that loss's negative gradient.

**3. Write the update rule and explain each symbol.**
`F_m(x) = F_(m−1)(x) + ν · h_m(x)`. `F_m` is the model after `m` trees, `h_m` is the new tree (fitted to the residuals), and `ν` is the learning rate.

**4. What does the learning rate do? How is it related to the number of trees?**
It shrinks every tree, so no single tree decides much. A smaller rate gives a smoother, safer path but needs more trees: roughly `ν × trees` stays the same. A small rate with many trees usually gives a slightly better and more stable model, at a higher cost in time.

**5. How do you choose the number of trees?**
I plot the validation or cross-validation error against the number of trees: it falls and then rises. I take the lowest point, or I use early stopping, which stops after the validation error has not improved for some rounds.

**6. What is early stopping, and what is its weak point?**
It keeps part of the training rows aside and stops when their error stops improving. With little data the part kept aside is small and noisy, so the stopping point changes from run to run.

**7. Why do boosting models use shallow trees?**
Each tree should be a weak learner that fixes a little of the error. Deep trees fit noise at once. A depth of 3 is common, and depth 1 (stumps) works when the effects simply add up.

**8. Boosting against a random forest?**
A forest averages deep, different trees in parallel to cut the variance, and works well with the defaults. Boosting builds shallow trees one after another to cut the bias, and it needs more tuning. It often wins on tables, but it can overfit with too many trees or noisy labels.

**9. Gradient boosting against AdaBoost?**
Both add weak learners in a sequence. AdaBoost raises the weight of the rows that were wrong and combines the learners in a weighted vote. Gradient boosting fits each new learner to the residuals (the negative gradient) and adds it to a running sum. Gradient boosting works with any loss that has a slope.

**10. What does `subsample` do?**
Each tree sees a random part of the rows, for example 80%, drawn without replacement. The trees become less alike and each is faster to fit. It is a mild form of the forest's idea.

**11. Which loss would you choose with outliers in the target?**
`absolute_error` or `huber`. With squared error, a wild target gives a huge residual that the trees try to fix. With absolute error, only the sign counts.

**12. How does boosting work for classification?**
The model adds up a log-odds score. The start is the log-odds of the class share. Each tree is fitted to `y − p`, where `p` is the sigmoid of the score. The leaf values are rescaled by the second derivative, `p(1 − p)`, which is a Newton step.

**13. Why is accuracy a poor curve to watch while you add trees?**
It counts only the side of 0.5. The model can become over-confident on its mistakes while the accuracy still rises. The log loss shows this, so I watch the metric that matches my cost.

**14. When is boosting a bad choice?**
With very noisy labels, with very few rows, when a simple linear model already fits well (as on diabetes), when I must explain every decision, or when I need very fast training on a huge table without a fast library.

**15. Your boosting model is much better on the training rows than on the validation rows. What do you do?**
It is overfitting. I lower the learning rate and choose fewer trees (or use early stopping), use shallower trees, use `subsample` and a larger minimum leaf size, and compare with a simpler model.

## Last-minute card
```text
start   F0 = mean of y  (log-odds for classes)
round   r = y - F   (negative gradient)  ->  small tree h fits r
update  F = F + nu * h(x)
small nu + many trees; pick the number with CV or early stopping
curve   falls, then RISES: too many trees overfit
classes log-odds, residual y - p, Newton leaf  sum r / sum p(1-p)
```
