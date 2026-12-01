# Day 12 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is the difference between MSE, MAE and RMSE?**
MAE is the average absolute error. MSE is the average squared error. RMSE is the square root of MSE, in the unit of the target. MSE and RMSE give large errors more weight.

**2. Why can RMSE never be smaller than MAE?**
Squaring gives larger errors more weight before the root. They are equal only when all absolute errors are the same.

**3. Which single value minimises MSE? Which minimises MAE?**
The mean minimises MSE. A median minimises MAE.

**4. What is R²?**
`1 − RSS/SST`: the share of squared error removed compared with predicting the mean of the evaluated rows.

**5. Is R² an accuracy?**
No. It is a relative measure of explained variation. It does not say how many predictions are correct or how big an error is.

**6. Can R² be negative?**
Yes, when the model's squared error is larger than that of the mean. It can happen on new data or with a poor model. For OLS with an intercept on its own training data, it cannot.

**7. Why can R² differ between two datasets with the same RMSE?**
R² divides by the spread of the target. A narrow spread gives a small SST, so the same errors give a lower R².

**8. Why do we need adjusted R²?**
Training R² never falls when I add a feature to OLS. Adjusted R² puts a price on each feature. It is still not a replacement for validation.

**9. Can adjusted R² rise when you add a useless feature?**
Yes, by chance. In our test with random noise columns it rose on 32 of 100 single steps.

**10. What is RSE?**
`√(RSS/(n − p − 1))`, an estimate of the noise standard deviation in a linear model, using degrees of freedom.

**11. What are the problems of MAPE?**
It is undefined at zero, explodes for small true values, and is not symmetric: with positive values it favours forecasts that are too low.

**12. What would you use instead of MAPE with zeros?**
MAE or WAPE, or a metric tied to the business cost. WAPE gives large rows more weight.

**13. How would you handle a case where under-prediction is more costly?**
I use the real cost or a pinball (quantile) loss. With costs u (too low) and o (too high), the target quantile is u / (u + o).

**14. Your RMSE is much bigger than MAE. What does it tell you?**
Some errors are much larger than the others. I look at those rows: data errors, a missing feature or a special group.

**15. Does adding outliers move MAE?**
Yes, but usually less than RMSE. The median absolute error moves much less.

**16. Model A has lower RMSE and model B has lower MAE. Which one do you choose?**
The metric that matches the cost, chosen before the comparison. I also check whether the difference is bigger than the noise, for example with a bootstrap or cross-validation.

**17. Why should you not judge a model on training error?**
A flexible model can fit noise, so training error can look much better than the error on new data.

**18. How do you report a regression result to a manager?**
The main metric in real units, the baseline next to it, where the model fails, and how many rows the number rests on.

## Last-minute card
```text
MAE   mean|e|        median, unit of y
RMSE  sqrt(mean e^2) mean, big errors count more, >= MAE
R2    1 - RSS/SST    share of variance explained, NOT accuracy, can be < 0
adj   1-(1-R2)(n-1)/(n-p-1)
RSE   sqrt(RSS/(n-p-1))
MAPE  100*mean|e/y|  zero and small y break it; favours low forecasts
cost unequal -> quantile u/(u+o)
always: baseline + chosen metric + errors by group
```
