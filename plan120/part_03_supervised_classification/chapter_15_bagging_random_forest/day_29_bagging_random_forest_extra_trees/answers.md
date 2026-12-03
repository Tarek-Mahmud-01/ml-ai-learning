# Day 29 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | The errors of different people go in different directions, so they **cancel** in the average. This works when the guesses are **diverse** (not all wrong in the same way) and not all biased in the same direction. 100 copies of the same guess would not help. |
| 2 | Variance = ρσ² + (1 − ρ)σ² ÷ B = 0.5 × 4 + 0.5 × 4 ÷ 4 = 2 + 0.5 = **2.5**. (The floor, ρσ² = 2, is already most of it.) |
| 3 | About **632** different rows, and about **368** rows out-of-bag. |
| 4 | A full tree has **low bias** and **high variance**. Averaging removes the variance, so we keep the low bias of the deep tree. A pruned tree would add bias and make the trees more alike (a higher ρ). |
| 5 | **Bagging** (bagged trees). With all the columns at every question, only the bootstrap makes the trees different. |
| 6 | About 37 trees (36.8% of 100). |
| 7 | **No, not needed.** The gain of 0.2 points is a few rows, inside the noise (one standard error is about 0.5 points). The extra 800 trees cost time and memory. A plateau means more trees do nothing, but they do no harm either. |
| 8 | Each copy shows only a **small drop** when it is shuffled alone, because the model can still use the other copy. Each looks unimportant, but together they matter. Impurity importance also splits the credit between the copies. |
| 9 | One Extra Tree has random cuts, so it is less accurate (more bias). But the trees are very **different** (low ρ), so averaging many of them cancels most of the noise, and the forest is good. |
| 10 | **No.** It is the best on this data and this CV: `max_features` from 1 to 7 are close (ties), and the best of 16 settings is a little optimistic. Another data set can prefer another value. |
| 11 | The vote share is 0.4, so the forest says **not spam**. But 0.4 is in the middle band, where our forest was wrong in 35% of the rows. I would not trust it: send it to a person, or use a different cut (Day 22). |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. The forest gains about **5 points** on the spam data: 94.3% in CV against 89.4% for one full tree. One tree has a high variance, and 200 trees on different bootstrap samples, with random columns, vote and cancel most of the noise.
2. It is **slower** to train and to predict, it takes more memory, and nobody can read 200 trees. A single tree can be drawn and explained. (We can still explain the forest with permutation importance.)
3. Two ways: the **OOB score** (every row is voted by the trees that did not see it: 0.9447 here) and **cross-validation on the training rows** (0.9426). They agree. The validation rows give one more look (0.9477). The test rows stay locked.
4. `max_features`, the number of columns tried at each question (and `min_samples_leaf`). I expect a small gain, often inside the noise (0.4 points on our data), so I try a few values with CV and do not over-tune. More trees do not overfit, so I use a few hundred.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
