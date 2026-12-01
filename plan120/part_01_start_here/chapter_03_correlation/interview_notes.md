# Chapter 3 — Interview notes

[← Chapter page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is correlation?**
It measures the strength and direction of the relationship between two variables.

**2. What is the difference between covariance and correlation?**
Covariance shows direction, and its size depends on the units. Correlation divides it by both standard deviations, so it has no unit and is between −1 and +1.

**3. What does Pearson r measure?**
The strength and direction of a linear relationship.

**4. What does r = 0 mean?**
No linear relationship. A non-linear one can still exist.

**5. Is r = −0.8 weaker than r = 0.5?**
No. It is stronger. The sign shows direction, and the distance from 0 shows strength.

**6. Is r the slope of the line?**
No. For two lines with different slopes, r can be the same.

**7. Pearson or Spearman?**
Pearson for a linear relationship. Spearman for a monotonic relationship or ranked data. Spearman is usually less affected by outliers.

**8. Can one point change the correlation?**
Yes, strongly, especially with little data. I plot the data and report results with and without the point.

**9. What is Anscombe's quartet?**
Four datasets with almost the same statistics, including r, but very different plots.

**10. Why is correlation not causation?**
The pattern can come from a confounder, reverse causation, selection or chance.

**11. How would you test for a cause?**
With a randomised experiment, such as an A/B test, when it is possible. Otherwise with causal methods and clearly stated assumptions.

**12. What is Simpson's paradox?**
A pattern in the combined data can weaken, disappear or reverse inside the groups. In Palmer Penguins, bill length and depth are negatively correlated overall but positively correlated within each species.

**13. What is multicollinearity?**
Input features are strongly related to each other. In a linear model, the weights can become unstable and hard to interpret.

**14. Would you remove a feature that has r ≈ 0 with the target?**
Not only for that reason. It may have a non-linear effect or be useful together with another feature. I would test on validation data.

**15. A feature has r = 0.99 with the target. What do you do?**
I check for leakage: is the value known at prediction time, and how was it created?

## Last-minute card
```text
cov  → direction (has units)
r    → -1..+1, linear
r=0  → no LINEAR relationship
Spearman → Pearson on ranks (monotonic)
correlation ≠ causation
always plot
```
