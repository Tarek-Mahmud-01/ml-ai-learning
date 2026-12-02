# Day 28 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. Why do decision trees overfit?**
If a tree may grow without limit, it keeps asking questions until every leaf is pure. Then it has memorised the training rows, noise included. Its training score is very high and its score on new rows is lower.

**2. How do you see that a tree overfits?**
I compare the training score with a cross-validated or validation score. A large gap is the sign. A curve of both scores against the tree depth shows it: the training score keeps rising, and the CV score peaks and then falls.

**3. How do you build a tree by recursion?**
Count the classes in the node. If it is pure or a stop rule applies, make a leaf. Otherwise find the question with the best gain, split the rows, and build a tree in each child with the same rule. A leaf predicts its biggest class.

**4. What is pre-pruning? Name some stop rules.**
Pre-pruning limits the tree while it grows. The rules are `max_depth`, `min_samples_leaf`, `min_samples_split`, `min_impurity_decrease` and `max_leaf_nodes`. It is simple and fast, but it can stop too early.

**5. What is post-pruning?**
It grows the full tree first, then cuts back the branches that are not worth their size. The common method is cost-complexity pruning.

**6. Write the cost-complexity formula and explain alpha.**
R_α(T) = R(T) + α · |T|. R(T) is the error (in scikit-learn: the weighted impurity of the leaves), |T| is the number of leaves, and α is the price of one leaf. Alpha 0 keeps the full tree. A larger alpha gives a smaller tree.

**7. How does weakest-link pruning work?**
For each inner node, compute α(t) = (R(t) − R(T_t)) ÷ (|T_t| − 1): the error you add, for each leaf you save, by replacing its subtree with a leaf. Cut the node with the smallest α(t), and repeat. This gives a path of smaller trees.

**8. How do you choose alpha (or the depth)?**
With cross-validation on the training rows. I may take the simplest tree whose CV score is within one standard error of the best. I use the validation rows once, to check the choice, and the test rows only at the end.

**9. Pre-pruning or post-pruning?**
Pre-pruning is faster and simpler. Post-pruning sees the whole tree before it cuts, so it can keep a weak question that leads to a strong one, but it costs more time. In my spam test, both gave similar scores, so I cannot say that one is always better.

**10. Does `min_samples_leaf` or `max_depth` help more?**
It depends on the data. With noisy labels, a leaf-size rule helps a lot, because a leaf with few rows learns a mistake. On my clean spam data, the depth alone was enough.

**11. Why is a single decision tree unstable?**
The questions are chosen greedily from the training rows. When the rows change a little, another question can win at the root, and the whole tree changes. This is high variance.

**12. How do you reduce that variance?**
Prune the tree, and use ensembles: Random Forest (Day 29) averages many trees grown on different samples of rows and columns.

**13. What are the pros and cons of trees?**
Pros: easy to read, no scaling, handle non-linear patterns and interactions, fast prediction. Cons: overfit, unstable, rectangular boundaries, steps and no extrapolation in regression, greedy choices.

**14. Which kinds of cross-validation do you know?**
K-fold, stratified K-fold (keeps the class shares), leave-one-out (K equals the number of rows, slow), repeated K-fold, and time-series CV (always train on the past).

**15. Your tree and scikit-learn's tree give slightly different answers on the same data. Why?**
When two questions have the same gain, each program breaks the tie in its own way, and scikit-learn stores the cuts as 32-bit numbers. With limits such as `max_depth`, the two trees were identical in my test. A small difference is not a bug.

## Last-minute card
```text
full tree  -> pure leaves -> memorises -> train high, new rows lower
pre-pruning : max_depth, min_samples_leaf, ...   (stop early, simple)
post-pruning: R_a(T) = R(T) + a * leaves         (grow, then cut; bigger a = smaller tree)
a(t) = (R(t) - R(T_t)) / (leaves of T_t - 1)     cut the smallest first
choose depth or alpha by CV, check once on validation, test rows last
one tree = high variance -> forests (Day 29)
```
