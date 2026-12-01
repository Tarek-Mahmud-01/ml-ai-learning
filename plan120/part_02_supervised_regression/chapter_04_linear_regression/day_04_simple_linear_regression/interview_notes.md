# Day 4 — Interview notes

[← Chapter page](../README.md)

Cover the answer, say yours aloud, then compare.

**1. What is simple linear regression?**
A supervised model that predicts a number from one feature with a straight line, ŷ = wx + b.

**2. What is a residual?**
The actual value minus the predicted value, for one row. A positive residual means the model predicted too low.

**3. What is the difference between an error and a residual?**
In statistics, the error is the unknown noise around the true relationship. The residual is the observed difference from the fitted line. In daily ML talk, people often use "error" for both.

**4. What does the slope mean?**
The change in the predicted value for a one-unit increase in the feature, in the target's unit per feature unit.

**5. What does the intercept mean?**
The prediction when the feature is zero. It has a real meaning only if zero is realistic and inside or near the data.

**6. Why do we use squared errors?**
Signs do not cancel, large misses count more, and the loss is smooth and has a direct solution. If the noise is normal, independent and equally spread, it also gives the maximum likelihood fit (the line that makes the data most likely). The price is that it is sensitive to outliers.

**7. Why not just add the residuals?**
Positive and negative residuals cancel. Every line through the point of means has a residual sum of zero.

**8. How do you calculate the slope and intercept?**
The slope is Σ(x − x̄)(y − ȳ) divided by Σ(x − x̄)². The intercept is ȳ − w·x̄.

**9. How is the slope related to correlation?**
w = r × (std of y ÷ std of x). It has the same sign as r, but it has units and can be any size.

**10. Why do residuals sum to zero?**
In least squares with an intercept, the best intercept makes the mean residual zero on the training rows. It is a check of the fit, not of the model's quality.

**11. Is the regression of y on x the same as of x on y?**
No. Each one makes the misses small in a different direction. The product of the two slopes is r².

**12. What is a residual plot, and what should it look like?**
Residuals against predictions or a feature. A good one is a random cloud around zero with a similar spread. A curve, a funnel or a trend shows a problem.

**13. Can one point change the line?**
Yes. A point far from the mean of x has high leverage, so it can turn the line. It can even have a small residual, because the line is pulled to it.

**14. What is extrapolation, and why is it risky?**
Predicting outside the range of the training features. The model has no evidence there, and it gives no warning.

**15. Does a large coefficient mean an important feature?**
Not by itself. The size depends on the unit of the feature. To compare, look at the units, scale the features, or measure the effect on validation error.

**16. How would you choose one feature for a simple model?**
By the largest absolute correlation on training data (it gives the smallest training RMSE), then I check it on validation data and look at the plots, because r misses curves and outliers.

## Last-minute card
```text
model      ŷ = w·x + b
residual   actual − predicted   (+ means too low)
slope      Σ(x−x̄)(y−ȳ) / Σ(x−x̄)²  =  r · sy / sx
intercept  ȳ − w·x̄        (line passes through the means)
train      Σe = 0 and Σx·e = 0   (with an intercept)
squares    no cancelling, big misses count, smooth, one answer
careful    outliers, curves, groups, extrapolation, causation
```
