# Day 32 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What does XGBoost add over plain gradient boosting?**
A second-order step (it uses the second derivative of the loss), a penalty on the number of leaves and on the leaf values, fast histogram split search, built-in handling of missing values, column sampling and early stopping. LightGBM and CatBoost add similar things.

**2. Why the second derivative? Write the leaf value.**
The slope says which way to go, and the curvature says how far. For a leaf, `w* = −G ÷ (H + λ)`, where `G` and `H` are the sums of the first and second derivatives of the loss over the rows of the leaf. With squared error and `λ = 0` it is the mean residual.

**3. Write the split gain and explain gamma and lambda.**
`gain = ½ [ G_L²/(H_L+λ) + G_R²/(H_R+λ) − (G_L+G_R)²/(H_L+H_R+λ) ] − γ`. The question is made only if the gain is above 0. `λ` shrinks the leaf values and the gains. `γ` is the price of a new leaf, so it prunes weak questions.

**4. What are the first and second derivative for the log loss?**
With `p = sigmoid(F)`, the slope is `p − y` and the curvature is `p(1 − p)`. For squared error they are `F − y` and 1.

**5. Level-wise, leaf-wise and symmetric trees?**
XGBoost grows level by level up to `max_depth`. LightGBM always splits the leaf with the best gain until `num_leaves`, so trees are deeper and lopsided and fit with fewer leaves, but can overfit small data. CatBoost uses the same question on all nodes of a level, which is a strong limit and fast to predict.

**6. Why is LightGBM fast?**
It cuts each column into at most about 255 bins, adds the gradients up for each bin once, and scores only the cuts between bins. It also grows leaf by leaf, so it spends its leaves where the gain is.

**7. How do these libraries treat missing values?**
XGBoost, LightGBM and HistGradientBoosting try sending the missing rows left and right at every question and keep the better side. CatBoost needs text, not empty values, in a categorical column. For numbers it has a rule (`nan_mode`).

**8. Why is CatBoost said to be good with categories?**
It replaces a category by a target statistic, but uses only the rows that come **earlier in a random order**. So a row's own target never leaks into its own feature. In my test, a column of 3000 random groups hurt XGBoost's native categories a lot, and CatBoost almost not at all.

**9. What is target leakage in target encoding?**
If the mean of the target of a category includes the row's own target, the feature contains the answer. A rare category almost equals the label. The model then looks very good on the training rows and is poor on new rows.

**10. How do you use early stopping, and on which rows?**
I set a large number of trees and a patience, for example 50. The model watches the loss on rows that it does not fit, taken from the training rows, and keeps the best tree count. I do not use the validation rows for this, and never the test rows.

**11. Name the five parameters you tune first.**
`learning_rate`, the number of trees (with early stopping), the tree size (`max_depth` or `num_leaves`), `subsample` and `colsample_bytree`, and `reg_lambda` (with `min_child_weight`).

**12. What are weight, gain and cover importance?**
Weight is how often a column is used in a question, gain is the average loss saved by those questions, and cover is how many rows pass through them. Weight is misleading for columns with many distinct values. All of them are only a hint: I confirm with permutation importance.

**13. XGBoost, LightGBM or CatBoost?**
On a big numeric table, LightGBM or XGBoost for speed. With many text categories and not too many rows, CatBoost. The scores are often within noise, so I compare them on my data with the same folds, and also look at training time, prediction time and model size.

**14. Your boosting model overfits. What do you change?**
A lower learning rate with early stopping, a smaller `max_depth` or `num_leaves`, a larger `reg_lambda` or `min_child_weight`, and lower `subsample` and `colsample_bytree`. I also check for leakage and noisy labels, and compare with a simple model.

**15. When is boosting not the right tool?**
For images, sound and long text, where neural networks work better. For very small data, where a simple model may do as well. When I must explain each decision in simple words, or when I need to predict outside the range of the training data.

## Last-minute card
```text
leaf    w* = -G / (H + lambda)        G = sum of g, H = sum of h
gain    1/2 [ G_L^2/(H_L+l) + G_R^2/(H_R+l) - G^2/(H+l) ] - gamma   (XGBoost prints it without 1/2)
g, h    squared error: F - y, 1      log loss: p - y, p(1-p)
growth  XGBoost level-wise | LightGBM leaf-wise | CatBoost symmetric
fast    histograms: about 255 bins, not thousands of cuts
cats    CatBoost: ordered target statistics (only earlier rows)
five    learning_rate, trees + early stopping, max_depth/num_leaves, subsample/colsample, reg_lambda
```
