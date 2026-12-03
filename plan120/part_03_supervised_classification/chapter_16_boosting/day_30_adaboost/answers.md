# Day 30 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | A deep tree can **fit the training rows exactly** (low bias, high variance). Boosting puts more and more weight on the hard rows, so deep trees would start to fit the **noise** and the wrong labels. A stump is too simple to do that, so it is a safer weak learner. Boosting stumps lowers the **bias**; boosting deep trees is more likely to overfit. |
| 2 | α = ½ ln(0.8 ÷ 0.2) = ½ ln 4 = **0.693**. The wrong rows go **up**: they are multiplied by e^(0.693) = 2, and the right rows by e^(−0.693) = 0.5. |
| 3 | α = ½ ln(0.75 ÷ 0.25) = ½ ln 3 = **0.549**. Z = 2 √(0.25 × 0.75) = 2 √0.1875 = **0.866**. |
| 4 | Its vote is **0** (α = ½ ln 1 = 0). It adds nothing to the vote. AdaBoost stops (or the next stump is no better): when the best stump is no better than a coin on the weighted rows, there is nothing more to learn from this weak learner. |
| 5 | **Yes, but very little.** Its vote is α = ½ ln(0.524 ÷ 0.476), about 0.05 (the table of section 5 shows 0.047), and it is positive. It still counts a little in the sum. A stump with ε exactly 0.5 would add nothing. |
| 6 | A depth-3 tree can fit **many** rows, also the wrong ones, so it can follow the noise. One stump has only one question, so it cannot fit a row of the wrong class that sits among the others (many stumps added together can, with enough rounds). A flexible learner follows the noise easily. |
| 7 | **More rounds.** A learning rate of 0.1 shrinks every vote to a tenth, so each step is small, and about ten times more rounds are needed to travel the same way. In our grid, ν = 0.1 was still behind after 500 rounds. |
| 8 | I would add noise to the labels (or check the labels for errors) and see how fast the score falls, and I would compare the CV score with the validation score. A deeper base learner is more sensitive to wrong labels (section 6), so I want the labels to be clean, and I want a validation set that is not used for the choice. |
| 9 | **No.** It is **expected**. The heaviest rows are the rows that the model gets wrong round after round, so they are almost all wrong by construction. Look at them: they are the hard or mislabeled rows. |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. A random forest trains many deep trees **in parallel** on random bootstrap samples, and they vote with equal weight. AdaBoost trains **weak** learners (stumps) **one after another** on all the rows, with weights that grow on the rows that were wrong, and the learners vote with weights `α`.
2. A forest mostly reduces **variance**. AdaBoost mostly reduces **bias**: it builds a strong model from weak ones.
3. I would check the **labels**: AdaBoost raises the weight of every row it gets wrong, so wrong labels and outliers get a huge weight and hurt it. In our test on the breast-cancer table with 30% wrong labels, the forest lost 3.5 points and AdaBoost lost 14 or more. I would also look at how the labels were made.
4. Same split, same CV folds, same metric (and the cost of each mistake), similar tuning effort for both, and a look at the standard error. On our spam data the two were a tie (0.9426 and 0.9328 to 0.9457 in CV), so I would not switch only because AdaBoost is newer.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
