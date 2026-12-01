# Day 10 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. Why do we encode categorical data?**
Most models calculate with numbers, so words must become numbers.

**2. What is cardinality?**
The number of different values in a column.

**3. What is the difference between label and ordinal encoding?**
Both give integers. Label encoding uses an arbitrary order. Ordinal encoding follows the real order that I give.

**4. Why is label encoding bad for a nominal feature in a linear model?**
It creates a false order and false distances, and the model has only one weight for the whole column.

**5. One-hot or label encoding: when?**
One-hot for nominal features with few categories, especially for linear and distance-based models. Integer codes can work for trees and are normal for class labels.

**6. What is the dummy variable trap?**
With an intercept, the k one-hot columns always add to 1, so they are linearly dependent. In an unregularised linear model I drop one column.

**7. What happens to an unseen category in sklearn's OneHotEncoder?**
By default it raises an error. With `handle_unknown="ignore"` it becomes all zeros.

**8. What is frequency encoding, and its weak point?**
Each category becomes its share of the training rows. Categories with equal counts become identical, and frequency may not relate to the target.

**9. What is binary encoding?**
Each category gets an integer code, written in base 2. About log2 of k columns replace k one-hot columns, but the digits have no meaning.

**10. What is target encoding?**
Each category is replaced by a mean of the target for that category, usually smoothed toward the global mean.

**11. Write the smoothing formula and explain m.**
`(sum of target in the category + m × global mean) / (count + m)`. A larger m pulls rare categories more strongly toward the global mean.

**12. Why does target encoding leak, and how do you prevent it?**
A row's own target is inside its category mean. I encode training rows out-of-fold, and new data with a table from all training rows.

**13. Is `fit(X, y).transform(X)` the same as `fit_transform(X, y)` in sklearn's TargetEncoder?**
No. Only `fit_transform` uses cross fitting. The other way leaks on the training rows.

**14. How would you test an encoding pipeline for leakage?**
I add a random ID column. A leak-free encoding should show no real link with the target. I also compare training and validation scores.

**15. How do you handle a column with 10,000 categories?**
I compare grouping rare categories, sparse one-hot with regularisation, out-of-fold target encoding, hashing, and embeddings when I have much data and a neural network. I also ask if real facts could replace the ID.

**16. Can one-hot beat target encoding on high cardinality?**
Yes. On our hospital data it did, because the raw category mean was mixed up with the treatment mix. Regularised sparse one-hot fits both effects together.

**17. What is an embedding?**
A learned lookup table: each category gets a short vector, trained together with a neural network.

**18. Why must the encoder be fitted on training data only?**
Otherwise information from validation or test rows enters the model, and the score becomes too optimistic.

**19. A teammate used one-hot on a user ID with 1 million values. What do you say?**
It creates a huge, very sparse input, and most users have little history. I would ask what the ID should tell the model, then compare other encodings or user facts, and plan for new users.

## Last-minute card
```text
ordinal  → real order, YOU give it (default = alphabetical)
one-hot  → nominal, few categories; drop one for plain linear + intercept
binary   → about log2(k) columns, no meaning
frequency→ count/n, ties possible
target   → (sum + m*mean)/(count + m)  + OUT-OF-FOLD
embedding→ learned lookup table (needs data)
always   → fit on train, plan for unknowns, compare on validation
```
