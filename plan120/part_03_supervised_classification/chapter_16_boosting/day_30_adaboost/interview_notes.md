# Day 30 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is boosting?**
It trains weak learners one after another. Each new learner is trained on the same rows with weights, and the rows that the earlier learners got wrong have bigger weights. The final answer is a weighted vote.

**2. What is a weak learner?**
A model that is only a little better than guessing. In AdaBoost it is often a decision stump: a tree with one question.

**3. Write the AdaBoost algorithm in a few lines.**
Start with weights 1/n. In each round: fit a stump on the weighted rows; compute its weighted error ε = Σ w · 1[wrong]; compute its vote α = ½ ln((1 − ε)/ε); update w ← w · exp(−α y h(x)) and divide by the sum. The answer is sign(Σ α h(x)).

**4. How does AdaBoost pick the row weights?**
After each round it multiplies the weight of a wrong row by e^α (a number above 1) and the weight of a right row by e^(−α) (below 1), then rescales so that the weights add up to 1. The rows that stay wrong get heavier round after round.

**5. Where does α = ½ ln((1 − ε)/ε) come from?**
It minimises the exponential loss of the weighted stump: (1 − ε) e^(−α) + ε e^(α). Setting the slope to zero gives e^(2α) = (1 − ε)/ε.

**6. What is α when ε = 0.5? When ε > 0.5?**
When ε = 0.5 the stump is no better than a coin, and α = 0: it gets no vote. When ε > 0.5, α is negative, so the vote of the stump is turned around.

**7. What happens to the weights after the update?**
The wrong rows hold exactly half of the total weight, so the stump we just used has a weighted error of 0.5 on the new weights. The next stump must ask a different question.

**8. Why is AdaBoost sensitive to noisy labels and outliers?**
A wrong label is wrong again and again, so its weight grows round after round. The learners then bend to fit it. In our tests this hurt most with deeper base trees: AdaBoost with depth-3 trees lost 5 points at 10% noisy labels on spam, and a random forest lost less. With stumps the loss was small on the spam data, but large on a small data set with 30% noise.

**9. Bagging against boosting?**
Bagging trains models in parallel on bootstrap samples and averages them, and it reduces variance. Boosting trains models in order, each correcting the last, and it reduces bias. Boosting can be more sensitive to noise, and it is harder to parallelise.

**10. Does AdaBoost overfit if you add many rounds?**
Often slowly. With stumps on clean data, the validation score stayed flat for hundreds of rounds in our tests. With noisy labels or deep base trees it overfits sooner. I pick the number of rounds with CV or `staged_score` on held-out rows.

**11. What does the learning rate do?**
It shrinks every vote by a factor ν between 0 and 1. A small ν takes smaller steps, so it needs more rounds. It can be more robust, but it did not help on our clean spam data (0.9372 against 0.9355 at ν = 0.5, a tie).

**12. How do you choose the number of rounds and the base learner?**
I use cross-validation on the training rows for the number of rounds and the learning rate together, and I try a base tree of depth 1, 2 and 3. On our spam data, depth 2 or 3 was a little better than stumps. I look at the standard error to see if a gain is real.

**13. Why can a stump with ε = 0.4 still help?**
Its vote α = ½ ln(0.6/0.4) = 0.20 is positive and small. A weak learner only needs to be better than a coin on the weighted rows. Many small, different votes add up to a strong answer.

**14. What is the bound on the training error?**
The training error of the final model is at most the product of Z = 2√(ε(1 − ε)) over the rounds. Every Z is below 1 when ε < 0.5, so the bound falls fast. It is only an upper bound, and often loose.

**15. How does scikit-learn's `AdaBoostClassifier` differ from the textbook version?**
Its α is `ln((1 − ε)/ε)`, twice the textbook α for two classes, because it uses the SAMME rule for many classes. The sign of the vote is the same. It picks each stump by the Gini score, not by the weighted error.

**16. When would you choose AdaBoost today?**
Rarely as the first choice. It is a good, simple model for small, clean data, and it is a good way to learn boosting. For tables, gradient boosting (Days 31 and 32) is usually better and more flexible.

## Last-minute card
```text
weights 1/n → stump on the weights → ε = weighted error → α = ½ ln((1−ε)/ε)
→ w ← w · exp(−α y h), rescale  (wrong rows up, right rows down; wrong rows hold half the weight)
final = sign(Σ α h)        ε = 0.5 → α = 0
boosting: sequential, reduces bias.  bagging: parallel, reduces variance.
weak point: noisy labels and outliers (weights grow on them), most with deep base trees
learning rate: smaller steps, more rounds
```
