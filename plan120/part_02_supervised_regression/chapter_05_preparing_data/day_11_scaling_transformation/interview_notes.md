# Day 11 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. Why do we scale features?**
So that a feature does not dominate only because of its units. It matters for distances, penalties, gradient descent and variance-based methods.

**2. Which models need scaling?**
KNN, SVM, k-means, PCA, penalised linear and logistic models, and neural networks or anything trained with gradient descent. Trees and tree ensembles usually do not.

**3. Does scaling change the predictions of plain linear regression?**
No, for linear scaling and an exact solver. The weights change, but the predictions stay the same.

**4. Normalization versus standardization?**
Standardization gives mean 0 and standard deviation 1. Normalization often means min-max to 0 to 1. sklearn's Normalizer is different: it scales each row to unit length.

**5. Write the formulas of min-max, standard and robust scaling.**
`(x − min)/(max − min)`, `(x − mean)/std`, `(x − median)/IQR`.

**6. When would you use robust scaling?**
When there are extreme values that are real. The median and IQR move much less than the mean and std. It does not remove the outliers.

**7. What is max-abs scaling good for?**
Sparse data, because it keeps zeros as zeros. It divides by the largest absolute value.

**8. Can a new value fall outside 0 to 1 after min-max scaling?**
Yes, if it is smaller than the training minimum or larger than the training maximum.

**9. Why use a log transform for skew?**
It compresses large values, so a long right tail gets shorter. Equal ratios become equal steps.

**10. What does log1p do and why?**
It computes ln(1 + x), so zero is allowed. It needs x above −1.

**11. Box-Cox versus Yeo-Johnson?**
Both learn a power that makes data more bell-shaped. Box-Cox needs positive values. Yeo-Johnson also accepts zero and negative values.

**12. What does a quantile transform do, and its risk?**
It maps each value to its rank position, then to a uniform or normal shape. It handles outliers strongly but changes distances between values.

**13. Equal-width versus equal-frequency binning?**
Equal width gives equal intervals, with possibly very unequal counts. Equal frequency gives similar counts, with unequal widths.

**14. What is the cost of binning?**
You lose detail inside each bin. It can help a linear model learn steps or make results easy to explain.

**15. Why fit the scaler on training data only?**
Otherwise information from validation or test rows leaks into training, and the score may be too optimistic.

**16. Do trees ever change after scaling?**
In theory, an order-preserving change gives the same splits. In practice, number precision and where the threshold falls can change a few predictions. In sklearn, very close values are treated as equal.

**17. Scaled KNN is still worse than you expect. What next?**
Check skew and extreme values, try a log or a power transform on the right columns, choose k on validation, and look at the errors by group.

**18. Is it always right to log-transform every skewed column?**
No. It can create a new tail, it fails below −1, and it makes results harder to explain. I test it on validation data.

**19. Can a transform destroy a feature without any error?**
Yes. On the California data, sklearn's PowerTransformer turned `Longitude` into a constant column. So after a transform I check the std, the smallest and the largest value of each column.

## Last-minute card
```text
min-max  (x-min)/(max-min)      range, outlier-sensitive
standard (x-mean)/std           common default
robust   (x-median)/IQR         outliers stay, but do not set the scale
max-abs  x/max|x|               keeps zeros
log1p    ln(1+x)                right skew, x > -1
need it: distance, penalty, gradient descent, PCA
no need: trees
FIT ON TRAIN ONLY
```
