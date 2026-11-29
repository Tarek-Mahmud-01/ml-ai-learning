# Day 2 interview notes: questions and simple answers

Read a question, answer **aloud**, then compare. The meaning matters, not the exact words.

**1. What is EDA?**
> Exploring data with statistics and charts to understand it, find problems and get ideas before modelling.

**2. What are your EDA steps?**
> I confirm the question, look at the shape and sample rows, check types and quality, describe centre, spread and shape, draw charts, study unusual values, and write findings and decisions.

**3. What is the difference between nominal and ordinal data?**
> Nominal categories have no order, such as colour. Ordinal categories have an order, such as small, medium and large.

**4. How do you handle missing values?**
> I measure how much is missing and where, ask why, then choose to remove or impute. I learn fill values from training data only and check the effect on validation data.

**5. Are duplicate rows always errors?**
> No. Without an ID, two real cases can look the same. I investigate before deleting.

**6. Mean or median?**
> The median is more robust, so it often describes the typical value of skewed data better. The mean uses every value and matters when I care about totals.

**7. What are variance and standard deviation?**
> Variance is the average squared distance from the mean (with n − 1 for the sample version). Standard deviation is its square root and has the same unit as the data.

**8. Why divide by n − 1?**
> The sample mean comes from the same data, so squared distances are too small on average. Dividing by n − 1 corrects the bias of the variance for independent random samples.

**9. What is a library difference you should know?**
> NumPy's variance and std use ddof=0 by default. pandas uses ddof=1.

**10. What is the IQR?**
> Q3 minus Q1: the width of the middle half of the data. It is less affected by extreme values than the std.

**11. What is skewness?**
> It describes asymmetry. A long right tail is positive skew, and a long left tail is negative skew.

**12. How do you detect and treat outliers?**
> I use charts and rules such as IQR or z-score, then investigate. I correct confirmed errors and keep real values unless there is a clear reason. I compare results with and without a change.

**13. What is the difference between standard deviation and standard error?**
> Standard deviation describes the spread of individual values. Standard error describes how much an estimate, such as the sample mean, varies between samples.

**14. What does the Central Limit Theorem say?**
> For independent samples from a population with finite variance, the distribution of the sample mean approaches a normal distribution as the sample size grows. The raw data does not become normal.

**15. Is n = 30 always enough for the CLT?**
> No. It is a rough habit. Strongly skewed or heavy-tailed data may need many more.

**16. What is sampling bias? Does more data fix it?**
> The way of collecting favours some cases. More data collected the same way does not remove the bias.

**17. What does a skewed feature do to a model?**
> It depends on the model. In linear models, rare large values can have a strong effect, and a transform such as log may help. Trees mainly use the order of values. I test the change on validation data.

---

## Last-minute card
```text
mean = sum / n            median = middle value
s² = Σ(x − x̄)² / (n − 1)  s = √s²
IQR = Q3 − Q1             limits: Q1 − 1.5·IQR , Q3 + 1.5·IQR
z = (x − x̄) / s           SE = s / √n
```
