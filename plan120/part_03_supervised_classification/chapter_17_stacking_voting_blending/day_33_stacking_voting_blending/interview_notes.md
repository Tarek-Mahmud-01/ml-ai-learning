# Day 33 — Interview notes: 20 questions on Days 27 to 33

[← Day page](README.md)

Cover the answer, say yours aloud, then compare. (Days 16 to 26 have their own 20 questions in the Day 26 notes.)

## Decision trees (Days 27 and 28)

**1. How does a decision tree choose a question?**
At each node it tries every column and every cut, and takes the question whose two groups are the **purest**: the one with the biggest information gain, which is the impurity of the parent minus the weighted impurity of the two children. Impurity is entropy or Gini.

**2. Entropy or Gini?**
They are two measures of impurity. Entropy is `−Σ p log₂ p` and Gini is `1 − Σ p²`. They choose almost the same questions, and Gini is a little faster to compute.

**3. Why do trees overfit, and how do you stop it?**
A tree that may grow until every leaf is pure memorises the training rows, noise included. I limit it while it grows (`max_depth`, `min_samples_leaf`: pre-pruning) or I grow it fully and cut it back (post-pruning). I choose the size with cross-validation.

**4. What is cost-complexity pruning?**
It minimises `R(T) + α·|T|`: the error of the tree plus a price `α` for each leaf. A bigger `α` gives a smaller tree. I choose `α` with cross-validation, and sometimes the simplest tree within one standard error of the best.

## Bagging, random forest and extra trees (Day 29)

**5. Why does a random forest work?**
Each tree sees a random sample of the rows and a random part of the columns at each question, so the trees are different. Averaging many different trees keeps the low bias of deep trees and cuts the variance: the variance of the average is `ρσ² + (1 − ρ)σ²/B`, where `ρ` is the correlation between trees. Random columns lower `ρ`.

**6. What is the out-of-bag (OOB) score?**
A bootstrap sample leaves out about 36.8% of the rows for each tree. Each row is predicted by the trees that did not see it, which gives a free estimate of the score on new rows, close to the CV score.

**7. Extra trees against random forest? Which importance do you trust?**
Extra trees choose the cut points at random, so they are faster and have a lower variance, with a little more bias. Impurity importance is biased toward columns with many different values, so I check with permutation importance.

## AdaBoost and gradient boosting (Days 30 and 31)

**8. How does AdaBoost work, and bagging against boosting?**
It trains weak learners one after another and raises the weight of the rows that the last learner got wrong. The learners vote with weights `αₜ = ½ ln((1 − εₜ)/εₜ)`. Bagging trains independent learners in parallel to cut variance. Boosting trains them in sequence to cut bias, and it is more sensitive to noisy labels.

**9. Why is it called gradient boosting?**
Each new tree is fitted to the negative gradient of the loss with respect to the current predictions. For squared error that is the residual `y − F`. Adding a small part of the tree, `F ← F + ν·h`, is a step of gradient descent in the space of functions.

**10. Learning rate against number of trees. How do you choose the number?**
A smaller rate needs more trees; roughly `rate × trees` stays the same. I use a small rate and pick the number of trees with early stopping or a validation curve, because the error falls and then rises.

**11. Gradient boosting against random forest?**
A forest averages deep, different trees (low variance, few settings, hard to break). Boosting adds shallow trees that fix the mistakes (low bias, more settings). Boosting often wins on tables, but it overfits with too many trees or noisy labels.

## XGBoost, LightGBM, CatBoost (Day 32)

**12. What does XGBoost add to plain gradient boosting?**
A second-order step: the leaf value is `−G/(H + λ)` with `G` and `H` the sums of the first and second derivatives, and a question is made only if its gain minus `γ` is positive. It also has histogram split search, handling of missing values, column sampling and early stopping.

**13. Level-wise, leaf-wise and symmetric trees?**
XGBoost grows level by level up to `max_depth`. LightGBM splits the leaf with the best gain until `num_leaves`, so trees are deeper and lopsided. CatBoost asks the same question on all nodes of a level, which is a strong limit and very fast to predict.

**14. Why is CatBoost good with categories?**
It replaces a category by a target statistic that uses only the rows that come earlier in a random order. A row's own target never leaks into its own feature. In my test a column of 3000 random groups hurt XGBoost's native categories a lot and CatBoost almost not at all.

**15. Name the five parameters you tune first.**
`learning_rate`, the number of trees (with early stopping), `max_depth` or `num_leaves`, `subsample` and `colsample_bytree`, and `reg_lambda` (with `min_child_weight`).

## Voting, stacking and blending (Day 33)

**16. Hard voting against soft voting?**
In hard voting each model votes for a class. In soft voting I average the probabilities and take the biggest. Soft voting uses the confidence of each model and is usually better, if the probabilities are reasonable.

**17. Stacking against blending? Why out-of-fold?**
In stacking, a meta-learner takes the members' predictions as inputs and learns from out-of-fold predictions on all rows. Blending learns the weights on one hold-out part, which is simpler but uses less data. The predictions must be out-of-fold, because a member that has seen a row predicts it too well, and the meta-learner would trust members that memorise.

**18. When does an ensemble not help?**
When the members make the same mistakes (high error correlation), when one member is much better than the others, when the data is small, when the errors come from noisy labels, or when I need a fast, small or explainable model. I always compute the gain over the best single model.

**19. How do you build a fair benchmark?**
The same rows, the same stratified folds, the same metric chosen before, preparation inside each fold, a similar effort for every model, and the test rows locked. I report the spread between folds, the time and the size, not only the mean.

**20. Many models are within noise of the best. How do you choose?**
I write an order of "simple" before I look, and take the simplest model whose score is within one standard error of the best. Then I check it once on the validation rows, and I read its mistakes.

## Last-minute card
```text
tree      best question = biggest gain (entropy or Gini); prune: max_depth, ccp_alpha
forest    variance = rho*s2 + (1-rho)*s2/B ; OOB = free CV ; permutation importance
boosting  F = F + nu*h, h fits the residual ; small nu + early stopping
xgboost   leaf = -G/(H+lambda) ; gain = 1/2[...] - gamma ; hist, level/leaf/symmetric
vote      hard = majority ; soft = mean of probabilities
stack     meta-learner on OUT-OF-FOLD predictions ; blend = hold-out part
benchmark same rows, folds, metric ; simplest within one standard error
```
