# Day 13 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is underfitting?**
The model is too simple to capture the real pattern. Its error is high even on the training data.

**2. What is overfitting?**
The model learns the noise in the training data as well as the pattern. Training error is low and error on new data is much higher.

**3. Define bias.**
For a given input, bias is the difference between the average prediction (over many possible training sets) and the true value. High bias usually shows as underfitting.

**4. Define variance.**
Variance is how much the prediction changes when the model is trained on different training sets. High variance usually shows as overfitting.

**5. Write the bias–variance decomposition.**
Expected squared error = bias² + variance + irreducible noise.

**6. What is irreducible error?**
The part of the target that the current inputs cannot explain. A better model of the same inputs cannot remove it. A new useful input may.

**7. What is the bias–variance trade-off?**
As a model gets more flexible, bias usually falls and variance usually rises. We look for the level where the total error is lowest. This is the usual pattern, not a law for every model.

**8. How do learning curves show which problem you have?**
High bias: training and validation errors meet at a high level. High variance: a large gap, with low training error, that often shrinks as rows are added.

**9. What is a validation curve?**
Training and validation error plotted against one hyper-parameter, such as polynomial degree. It helps choose that setting.

**10. Learning curve or validation curve?**
A learning curve changes the number of training rows. A validation curve changes a model setting.

**11. Name four ways to reduce overfitting.**
More training data, a simpler model or fewer features, regularization, and averaging many models. Early stopping is another one for iterative training.

**12. How do you fix underfitting?**
Add useful features, use a more flexible model, or reduce regularization. More rows alone usually help little.

**13. Does cross-validation reduce overfitting?**
Not by itself. It gives a more reliable estimate, so I can detect overfitting and choose settings better.

**14. Can validation error be lower than training error?**
Yes. A small or easier validation set can do this by chance. So can training-time tools such as dropout in neural networks. If the difference is big, I check the split and look for leakage or duplicates.

**15. A model has a large gap. Is it surely overfitting?**
Not surely. The validation data may be different from the training data, for example from a later period. I check that too.

**16. Does more data always help?**
No. It mainly reduces variance. It does not fix a model that is too simple. The data must also be of the right kind.

**17. Is a polynomial regression a linear model?**
It is linear in the weights, so we can use least squares. It is not linear in the input.

**18. Why can a high-degree polynomial give strange predictions?**
Where there is little training data, for example at the edges or in unusual feature combinations, the curve can swing far away.

**19. Two settings give almost the same validation score. Which do you take?**
The simpler one, after checking that the difference is within the normal variation between splits.

## Last-minute card
```text
underfit  → train high, gap small   → more features / flexibility
overfit   → train low,  gap large   → more data / simpler / regularize / average
learning curve   → error vs ROWS     (will data help?)
validation curve → error vs SETTING  (which setting?)
E[(y - ŷ)²] = bias² + variance + noise
choose on validation, test only once
```
