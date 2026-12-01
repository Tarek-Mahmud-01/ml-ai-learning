# Day 8 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What are the assumptions of linear regression?**
Linearity, independent errors, normally distributed errors and equal error variance (LINE), plus no exact collinearity. Linearity matters for everything. Independence, normality and equal variance matter mostly for correct standard errors, tests and intervals.

**2. Do the features need to be normally distributed?**
No. The normality assumption is about the errors.

**3. What happens if the residuals are not normal?**
With many rows, tests and intervals for coefficients are often still reasonable. With few rows, and for prediction intervals, it matters more.

**4. What is heteroscedasticity, and what do you do?**
The error variance is not constant. The weights are not biased by this alone, but the usual standard errors can be wrong. I use robust standard errors, a transform, or weighted least squares.

**5. What is a p-value?**
The probability of a result at least as extreme as the observed one, assuming the null hypothesis is true.

**6. What is a p-value not?**
It is not the probability that the null hypothesis is true, and it does not measure how large or important an effect is.

**7. How do you read a coefficient and its p-value?**
The coefficient is the change in the target for one more unit of the feature, others fixed. The p-value tests whether that coefficient is zero. A small one gives evidence that it is not zero, if the assumptions hold.

**8. What is a standard error?**
An estimate of how much a statistic, such as a coefficient, would vary across repeated samples.

**9. What does a 95% confidence interval mean?**
It comes from a method that covers the true value in about 95% of repeated samples. It is not a 95% probability for this one interval. (This is the "frequentist" view: the usual statistics of this lesson.)

**10. Confidence interval or prediction interval?**
A confidence interval is for the mean response. A prediction interval is for one new observation, so it is wider.

**11. What does the F-test tell you?**
Whether the model's features, together, explain more than the mean alone. The null hypothesis is that all slopes are zero.

**12. Can the F-test be significant when no t-test is?**
Yes. This can happen with strongly collinear features: together they help, but each one's own effect is very uncertain.

**13. What is VIF?**
1 / (1 − R²) from regressing one feature on the others. It shows how much collinearity inflates the variance of that coefficient. Values above about 5 or 10 are often checked.

**14. Does multicollinearity hurt prediction?**
Often not much, if new data has the same correlations. It mainly makes coefficients unstable and hard to explain.

**15. What does Durbin–Watson check?**
First-order autocorrelation of residuals, when rows are in a meaningful order. Near 2 is good, near 0 means positive autocorrelation.

**16. t-test, chi-square or ANOVA?**
t-test for means of one or two groups, ANOVA for means of three or more groups, chi-square for association between categorical variables.

**17. You test 100 useless features at 0.05. What do you expect?**
About 5 false alarms on average. I can correct for multiple testing (for example Bonferroni: use 0.05 / 100) or check on new data.

**18. Why can you not choose features by p-value and then trust the final p-values?**
The same data selected the features and tested them, so the p-values are too optimistic. This is the problem of selective inference.

**19. Can you compare R² of a model for y and a model for log y?**
No. The targets differ. I compare errors in the original units.

## Last-minute card
```text
p-value = P(data this extreme | H0 true)       NOT P(H0)
t = coef / SE          CI = coef ± t* × SE     (t* ≈ 2 for large n)
F: all slopes zero?
LINE: Linearity, Independence, Normal errors, Equal variance
VIF = 1 / (1 − R²j)     DW ≈ 2 good (ordered rows only)
CI of mean < prediction interval (width)
z / t: means or coefficients   chi²: categories   ANOVA: 3+ means
```
