# Day 29 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is an ensemble?**
A group of models whose answers are combined: a vote for classes, an average for numbers. The idea is that different models make different mistakes, and the mistakes cancel.

**2. What is bagging?**
Bootstrap aggregating. I train each model on a bootstrap sample (n rows drawn with replacement), and I average or vote the results. It mostly reduces the variance of high-variance models, such as deep trees.

**3. What is a bootstrap sample? How many rows are different?**
n rows drawn with replacement from n rows. A row is missed by all n draws with probability (1 − 1/n)ⁿ, which goes to e⁻¹ = 0.368. So about 63.2% of the rows are different, and 36.8% are out-of-bag.

**4. Why does averaging reduce variance?**
If B models each have variance σ² and correlation ρ, the average has variance ρσ² + (1 − ρ)σ²/B. With independent models it is σ²/B. More models remove the second term, but the first term, ρσ², stays.

**5. What limits the gain from more trees?**
The correlation ρ between the trees. The variance cannot go below ρσ². So we want trees that are good and different from each other.

**6. What is the difference between bagging and a random forest?**
A random forest adds random columns: at each question, a tree may look at only about √p columns, chosen at random. This makes the trees less alike (lower ρ), at the price of a little weaker single trees.

**7. Why does choosing a part of the columns help?**
If one column is very strong, every bagged tree uses it first, and the trees look alike. With a random part of the columns, some trees cannot use the strong column at some questions, so they find other questions. Lower ρ gives a lower floor of the variance.

**8. How do you choose max_features?**
The usual start is the square root of p for classification. I try a few values with cross-validation. A small m gives different but weaker trees, a big m gives stronger but alike trees. On our spam data, m from 1 to 7 were ties and all 57 was worse.

**9. What is the OOB score?**
For each training row, I use only the trees that did not have the row in their bootstrap sample (about 37% of the trees) and measure the accuracy of their vote. It is an honest estimate with no extra fitting, and it is close to cross-validation (0.9447 against 0.9426 in our test).

**10. How many trees do I need? Can a forest overfit by having too many trees?**
The score rises until a plateau, often after 100 to 500 trees, and then it stays flat. More trees do not cause overfitting; they only cost time and memory. I look at the OOB curve.

**11. Why is impurity importance biased? What is better?**
It is computed on the training rows, and it favours columns with many different values, because they offer many cuts that fit the training rows by chance. In our spam test a random number got rank 16 of 59. Permutation importance shuffles a column on held-out rows and measures the score drop. It gave the random column about zero (−0.003).

**12. What is a weakness of permutation importance?**
Correlated columns share the credit: if I shuffle one, the other still carries the information, so both look less important than they are. It also needs one prediction pass for every column and repeat.

**13. What are Extra Trees? How are they different from a random forest?**
They pick one random cut for each column instead of searching for the best cut, and they use all rows by default. Each tree is weaker, but the trees are more different. They usually fit faster (about the same speed with √p columns in our test, and 2 to 2.6 times faster with all 57 columns) and are often as good.

**14. When is a random forest not the best choice?**
When I need a model that a person can read, when I need to predict outside the range of the training data (trees cannot extrapolate), when prediction must be very fast or the model very small, and for very high-dimensional sparse data such as text, where a linear model often wins. For the best accuracy on tables, boosting (Days 31 and 32) is often better.

**15. Does a random forest need scaling? Does it handle missing values?**
It does not need scaling, because a tree only compares each column with a cut. Missing values need handling for most versions: fill them or use an implementation that supports them (the one in scikit-learn supports them in recent versions, and HistGradientBoosting does too). I check the version I use.

**16. How does a forest handle imbalanced classes?**
With `class_weight="balanced"` (or `"balanced_subsample"`, which weights each bootstrap sample), by choosing a cut other than 0.5 on the vote share, and by using PR-AUC to judge it (Day 21).

**17. Bagging or boosting?**
Bagging trains the trees in parallel on bootstrap samples and reduces **variance**. Boosting (Day 30 onward) trains the trees one after another, each correcting the last, and reduces **bias**. AdaBoost, in particular, can be more sensitive to noisy labels (Day 30 measures it).

## Last-minute card
```text
bagging: bootstrap sample (63.2% different rows) -> full tree -> vote
Var(avg) = rho*sigma^2 + (1-rho)*sigma^2/B     more trees cannot beat rho*sigma^2
random forest = bagging + m ~ sqrt(p) random columns at each split (lower rho)
OOB score = vote of the trees that did not see the row (~ CV)
more trees: plateau, no overfitting.   impurity importance biased -> permutation
Extra Trees: random cut, all rows: faster, more different trees
```
