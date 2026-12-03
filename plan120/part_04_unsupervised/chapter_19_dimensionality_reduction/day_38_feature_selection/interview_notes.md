# Day 38 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is the difference between feature selection and feature extraction?**
Selection keeps a subset of the original columns. Extraction builds new columns from the old ones, such as PCA components. Selection is easier to explain, and extraction can compress more.

**2. What is the difference between selection, transformation, creation and extraction?**
Selection chooses columns. Transformation changes how a column is written (log of income). Creation builds a meaningful new column (BMI). Extraction builds mixed columns (PCA).

**3. Why do too many columns hurt?**
They cost memory and time, they let the model fit noise (overfitting), they make the rows sparse so that "near" means little (curse of dimensionality), and they make the model hard to explain.

**4. What are filter, wrapper and embedded methods?**
A filter scores each column without a model (variance, correlation, mutual information, chi-square). A wrapper tries sets of columns with the real model (forward, backward, RFE). An embedded method selects while the model trains (L1, tree importance).

**5. What are the weak points of each family?**
Filters miss columns that help only together and ignore the model. Wrappers are slow and can overfit the choice. Embedded methods depend on the model.

**6. What does a variance threshold do, and when does it fail?**
It removes constant or nearly constant columns. Variance depends on the unit, so it is not a good way to rank columns, and after standardising every variance is 1.

**7. What is mutual information?**
How much a column reduces the doubt about the target. It is 0 for independent variables, and it catches any kind of link, not only a line. It is positive in a sample even for noise, so I compare it with a shuffled column.

**8. How is chi-square used for features?**
For non-negative columns such as counts, it compares the total of the column in each class with what we expect if the column ignored the class. It depends on the unit, so I scale first.

**9. What is multicollinearity and how do you find it?**
Input columns that are strongly related to each other. In a linear model the weights become unstable. I look at the correlation matrix and the VIF: one over one minus R squared, where R squared comes from predicting a column from the others.

**10. How do you use VIF to remove columns?**
I drop the column with the biggest VIF, calculate all VIFs again, and repeat until all are below 5 or 10. VIF does not look at the target, so it cannot tell signal from noise.

**11. How does RFE work?**
It fits the model, removes the columns with the smallest weights or importances, and fits again, until k columns are left. It is cheap, but greedy and not always stable when columns are copies of each other.

**12. How does Lasso select features?**
The L1 penalty pushes the weights of useless columns to exactly 0, so the columns with a weight of 0 are dropped. A stronger penalty keeps fewer columns.

**13. Why select features inside cross-validation?**
Selection uses the labels. If I choose the columns on all the rows and then cross-validate, the held-out rows have helped to choose them, and the score is too good. With many columns and few rows it can be pure chance. A pipeline fits the selector on the training part of each fold.

**14. How do you know how many features to keep?**
I plot the CV score against the number of columns, look for the plateau, and keep the smallest set within a tolerance of the best score. The tolerance depends on the cost of a mistake. Then I check once on rows that did not take part.

**15. How do you check that a selection is stable?**
I run the selection in each fold, and compare the sets with the Jaccard index. Columns that are chosen in every fold are the safest. When columns are copies of each other, the choice between them can change.

**16. Is a wrapper score reliable?**
It is optimistic. The search compares many sets with the same folds, so the best set's score is partly luck. I check it on rows that did not take part in the search, or with an outer cross-validation.

**17. How is permutation importance different from tree importance?**
Permutation importance shuffles one column of validation rows and measures the drop in the score, so a useless column gets about 0. Tree importance counts impurity reductions on the training rows, so every column used at least once gets some credit, and big-range or many-category columns are favoured.

**18. When would you choose PCA and when would you choose selection?**
PCA when I need the strongest compression and the columns do not have to be explained. Selection when the model must be explained, when measuring each column has a cost, or when I need to know which columns matter.

## Last-minute card
```text
selection = keep columns (explain)       extraction = build mixed columns (compress)
filter (cheap)  wrapper (fits many sets)  embedded (while training)
variance≈constant only · MI any link · chi² non-negative + scale · VIF = 1/(1-R²) ignores y
forward/backward/RFE are greedy → check stability (Jaccard) · search score is optimistic
ALWAYS select inside the pipeline / CV (labels!)
```
