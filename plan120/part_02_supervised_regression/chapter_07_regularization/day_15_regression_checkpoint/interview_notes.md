# Day 15 — Interview notes: 20 questions from Days 1–15

[← Day page](README.md)

**Checkpoint task:** first answer all 20 **in your own words**, without looking. Save your answers in a new file, `plan120/interview_regression.md`. Then compare with the answers below.

**1. (Day 1) What is a baseline, and why start with it?**
A very simple prediction, such as the training mean. It shows the score a real model must beat.

**2. (Day 1) What are the training, validation and test sets for?**
Training rows fit the model. Validation rows help to make choices. Test rows give one final, honest check.

**3. (Day 1) What is data leakage? Give an example.**
Information that will not be available at prediction time reaches training or preparation. Example: fitting a scaler on all rows, or using the money paid to predict a trip's duration before the trip.

**4. (Day 2) When is the median better than the mean?**
When the data is skewed or has extreme values. The median is much less affected by them.

**5. (Day 3) What does r = 0 mean? Does a high r prove a cause?**
r = 0 means no linear relationship; a curve may still exist. A high r does not prove a cause: a hidden third factor, reverse causation, selection or chance can explain it.

**6. (Day 4) What is a residual, and why do we square errors in least squares?**
Actual minus predicted. Squaring stops positive and negative errors from cancelling, punishes big errors more, and gives a smooth cost that is easy to minimize.

**7. (Days 4 and 7) How do you read a coefficient in multiple linear regression?**
The change in the prediction when that feature rises by one unit and the other features stay fixed. It is an association, not proof of a cause, and it can be unstable when features are strongly related.

**8. (Day 5) What is a cost function? What is a partial derivative?**
The cost measures how bad the model's predictions are. A partial derivative is the slope of the cost for one weight while the others stay fixed.

**9. (Day 6) What happens if the learning rate is too big or too small? Batch, stochastic and mini-batch?**
Too big: steps jump over the minimum and can diverge. Too small: very slow progress. Batch uses all rows for each step, stochastic uses one row, and mini-batch uses a small group.

**10. (Day 7) When does the normal equation fail or become slow?**
It fails when XᵀX cannot be inverted, for example with exactly collinear columns; then I use a least-squares solver or a pseudo-inverse. With many features it is slow, about p³ for the solve, so iterative methods help.

**11. (Day 8) What are the assumptions of linear regression? What is a p-value?**
Linearity, independence of errors, normal residuals and equal variance; normality matters mainly for tests and intervals. A p-value is the probability of a result at least this extreme if the null hypothesis is true (for example, "the coefficient is 0") and the test's assumptions hold. It is not the probability that the coefficient is 0.

**12. (Day 9) What are MCAR, MAR and MNAR? Why fit the imputer on training data only?**
Missing completely at random; missingness that depends on other observed values; and missingness that depends on the unseen value itself. Fitting on all data lets validation and test information leak into training.

**13. (Day 10) One-hot or label encoding? What about 10,000 categories?**
For a linear model with unordered categories I use one-hot, because label numbers invent an order. With very many categories I can group rare ones, or use frequency, target or embedding encodings.

**14. (Day 10) Why can target encoding leak?**
A row's own target can enter its encoded value. I compute encodings out of fold, with smoothing, from training data only.

**15. (Day 11) Which models need scaling? Why use a log transform?**
Distance-based models, SVMs, penalized linear models and gradient-based training usually need it; tree models usually do not. A log can make right-skewed positive values more even and turn multiplying effects into adding ones.

**16. (Day 12) MAE, RMSE and R²: how do they differ? Can R² be negative?**
MAE is the typical absolute error. RMSE punishes large errors more. R² compares the squared error with always predicting the mean of the evaluated data, and it is negative when the model does worse than that.

**17. (Day 13) Define bias and variance. How do learning curves show them?**
Bias is how far the average model is from the truth; variance is how much it changes between training sets. High bias: both errors meet at a high level. High variance: a large gap that often shrinks with more data.

**18. (Day 14) L1 or L2? Why does L1 give zeros? How do you choose λ?**
L2 shrinks weights; L1 can set them exactly to zero, because its pull toward zero does not fade near zero. I choose λ with cross-validation on training data, over a log-scale grid, with scaling inside the pipeline.

**19. (Day 15) Why use a Pipeline and a ColumnTransformer?**
They run the same fitted steps on training, validation, test and new data, with different steps for different columns. Inside cross-validation every step is refitted per fold, which prevents leakage from those steps.

**20. (Day 15) You deploy a saved regression pipeline. What can go wrong?**
New data can differ from the training data. Gaps and unknown categories can be filled or ignored silently. The saved file needs the same library versions and importable custom code. Loading an untrusted file is a security risk. So I validate inputs, test the API, log, monitor and retrain when needed.

## Last-minute card
```text
split → pipeline → baseline → ladder → CV → slices → test ONCE → save → serve
fit on train, transform everything
every learned step inside CV
penalty needs scaling
saved model: same versions, importable code, trusted file
new input: check it; the pipeline may guess silently
```
