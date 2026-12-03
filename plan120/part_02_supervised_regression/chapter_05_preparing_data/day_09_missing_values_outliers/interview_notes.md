# Day 9 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What are MCAR, MAR and MNAR?**
MCAR: the chance of missing is unrelated to any data. MAR: it depends only on observed variables. MNAR: it still depends on the missing value or other unseen things, after using the observed ones.

**2. Can you test which one you have?**
I can find evidence against MCAR by comparing rows with and without the value. Data alone cannot separate MAR from MNAR. I need knowledge of how the data was collected.

**3. Drop or impute?**
It depends on how much is missing, why, and where. Dropping can be fine for a few rows that are missing completely at random. Otherwise it loses data and may bias it. At prediction time I cannot drop a row, so I need a rule anyway.

**4. Mean, median or mode?**
Mean for roughly symmetric numbers, median for skewed numbers or outliers, mode or an "Unknown" category for categorical data.

**5. What are the problems with mean imputation?**
It reduces the variance, can weaken correlations, ignores other columns and can be biased if the data is not MCAR.

**6. How does KNN imputation work?**
It finds the k most similar rows using the observed columns and averages their values. The columns should be scaled.

**7. What is iterative imputation?**
Each column with missing values is predicted from the other columns, in rounds. MICE is a related method that creates several filled datasets to show the uncertainty.

**8. What is a missing indicator?**
A 0/1 column that records that a value was missing. It helps when missingness itself carries information.

**9. Why fit the imputer on training data only?**
The fill values are learned parameters. If they use validation or test rows, information leaks and the score may be too optimistic.

**10. Should the target be used to impute features?**
Not in a prediction pipeline: at prediction time the target is unknown. Using it can make the validation score look much better than real performance.

**11. What do you do when the target is missing?**
For supervised training I normally cannot use those rows. I also ask why the target is missing, because dropping them can bias the data.

**12. How do you detect outliers?**
Plots, the IQR fence, z-scores, the modified z-score with the median and MAD, and checks of several columns together. Methods such as Isolation Forest look at many columns at once.

**13. Why can a z-score miss an outlier?**
The outlier changes the mean and standard deviation used to compute the score. This is masking. In very small samples a z-score cannot even reach 3.

**14. What is winsorizing?**
Replacing extreme values with a chosen limit, often a percentile, instead of removing the rows. The limits are learned on training data.

**15. Do you always remove outliers?**
No. I investigate. I correct confirmed errors and keep real cases, perhaps with capping, a transform or a robust model.

**16. Your RMSE improved a lot after removing outliers from all data. Any concern?**
Yes. If validation or test rows were removed, the model is scored on an easier set. The score is not comparable and not realistic.

**17. Is `None` or `NA` in a file always a missing value? Can missing values hide?**
No, and yes. `None` can be a real category, such as "no garage". And a file can hide missing values behind a marker such as `?` or `-999`: pandas then finds none, and the number columns become text. I read the data description and tell the parser what marks a missing value (`na_values`).

**18. How do you choose an imputation method?**
I keep the model fixed, fit each imputer on training data, compare validation scores, check the size of the noise, and prefer a simple method when the results are about equal.

## Last-minute card
```text
MCAR: nothing   MAR: observed things   MNAR: the missing value itself
drop rows: not possible at prediction time
mean (symmetric) / median (skew) / mode (category)
KNN, iterative: use other columns, SCALE first
indicator: keeps "was missing"
fit on TRAIN only; never put the target in the imputer
IQR 1.5 | z 3 (masking) | modified z 3.5 (median, MAD)
outlier: investigate → correct / keep / cap / remove from train
never delete validation rows to improve a score
```
