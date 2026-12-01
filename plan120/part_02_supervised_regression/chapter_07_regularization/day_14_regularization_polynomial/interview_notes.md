# Day 14 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is regularization?**
Adding a penalty on large weights to the training cost. It usually lowers variance and adds some bias.

**2. Write the Ridge, Lasso and ElasticNet costs.**
Ridge: J + λΣw². Lasso: J + λΣ|w|. ElasticNet: J + λ(ρΣ|w| + (1 − ρ)Σw²/2). Libraries scale these differently.

**3. What is the difference between L1 and L2?**
L1 adds absolute values; it can make weights exactly zero. L2 adds squares; it shrinks weights smoothly and usually keeps them all.

**4. Why does L1 give zeros?**
Its pull toward zero stays the same size even when a weight is tiny. If the data pulls less strongly than that, the weight becomes exactly zero. The L2 pull fades to nothing near zero. Geometrically, the L1 region has corners on the axes.

**5. Write the Ridge closed form.**
w = (XᵀX + λI)⁻¹Xᵀy, on centred data so the intercept is not penalized. In code I solve the linear system and do not form the inverse.

**6. Why does Ridge help with multicollinearity?**
Adding λ to the diagonal of XᵀX makes the system stable. Related features share the weight, and the weights stop swinging wildly.

**7. How does Lasso treat strongly related features?**
It may keep one and drop the others, and which one can change with small changes in the data. ElasticNet shares weight more evenly.

**8. Why scale before regularizing?**
The penalty depends on weight size, which depends on the feature's unit. Without scaling, changing a unit changes the model.

**9. How do you choose λ?**
With cross-validation on the training data, over a grid on a log scale, with the whole pipeline inside the CV. I check that the best value is not at the edge of the grid.

**10. What does the validation curve against λ look like?**
Often a U shape: too little penalty overfits and too much underfits.

**11. What happens as λ goes to infinity?**
The weights go to zero and the model predicts the intercept only, about the mean of the training target.

**12. Should the intercept be penalized?**
Normally no. It only sets the average level.

**13. What are polynomial and interaction features?**
Powers of one feature, and products of different features. They let a linear model fit curves and effects that depend on another feature.

**14. How many degree-2 features come from p inputs?**
p originals, p squares and p(p − 1)/2 pairs, without the constant column.

**15. What date-time features would you create?**
Hour, weekday, month, weekend or holiday flags, or time since an event. For repeating values I can use one-hot or sine and cosine. I keep only parts that vary in the data and are known at prediction time.

**16. Can Lasso be used for feature selection?**
Yes, but a zero does not prove a feature is unrelated to the target. Another correlated feature may carry its information. I check how stable the selection is.

**17. Does regularization always improve the score?**
No. It helps most when there is overfitting: many features compared with rows, or strong correlation. With few useful features and enough data the best penalty can be near zero.

**18. Your complex model beats the simple one by a tiny amount. What do you do?**
I compare both models on the same folds or splits, one by one. If the gain is tiny, or the winner changes from fold to fold, I keep the simpler model.

**19. What is the leak in StandardScaler followed by LassoCV?**
The scaler sees all training rows before LassoCV makes its folds. Putting the whole pipeline inside GridSearchCV refits the scaler in every fold.

## Last-minute card
```text
Ridge  J + λΣw²     shrink            closed form (XᵀX + λI)⁻¹Xᵀy
Lasso  J + λΣ|w|    exact zeros       soft-threshold, coordinate descent
ENet   mix ρ        zeros + sharing
scale first (penalty depends on units)
λ → CV on training, log grid, check edges
U shape: small λ overfit, big λ underfit
```
