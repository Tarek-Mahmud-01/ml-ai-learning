# Day 6 — Interview notes

[← Chapter page](../README.md)

Cover the answer, say yours aloud, then compare.

**1. What is gradient descent?**
An iterative optimiser. It moves the parameters a small step against the gradient of the loss, again and again, until a stopping rule is met.

**2. What is the gradient?**
The vector of all partial derivatives. It points in the direction of the steepest increase.

**3. Write the update rule.**
θ ← θ − α·∇J(θ). Here θ ("theta") means all the parameters together. They are all updated at the same time, from the old values.

**4. What happens if the learning rate is too small or too large?**
Too small: very slow progress. Too large: the loss oscillates or diverges.

**5. Can you predict when gradient descent diverges?**
For a quadratic cost, such as linear regression, plain GD converges if the rate is below 2 divided by the largest eigenvalue of the Hessian. In general I watch the loss curve.

**6. Does gradient descent point straight at the minimum?**
Not usually. It follows the steepest local slope. In a stretched valley it zigzags.

**7. Why scale features before gradient descent?**
Scaling makes the cost surface better conditioned, so it converges much faster and the learning rate is easier to choose.

**8. Batch, stochastic and mini-batch: what is the difference?**
The number of rows per update: all, one, or a small group. Smaller batches are cheaper per update but noisier. Mini-batch is the usual choice.

**9. What is an epoch? What is an iteration?**
An epoch is one pass over all training data. An iteration is one parameter update.

**10. How do you know that gradient descent has converged?**
I check that the gradient is close to zero, and I look at the training and validation loss curves. I also set a maximum number of steps. A tiny change in loss alone can be misleading, for example with a very small rate.

**11. What is early stopping?**
Stop training when the validation score stops improving for some time, and keep the best parameters. It also helps against overfitting.

**12. What is momentum?**
A running velocity of past gradients: v ← βv + g, then w ← w − αv. It damps zigzags and speeds up steady directions, but it can overshoot.

**13. Why decay the learning rate?**
To reduce noise from mini-batches late in training, so the parameters can settle. For full-batch GD on a simple convex problem it may only slow things down.

**14. Local minimum or saddle point?**
At a local minimum all directions go up. At a saddle point some go up and some go down. Both have a zero gradient.

**15. Does linear regression have local minima?**
No. With squared error the cost is convex. If the features are not redundant, there is one global minimum.

**16. Closed form or gradient descent for linear regression?**
With few features, a direct solver is simple and exact. Gradient methods help with very many features or very large data, and they are needed when there is no closed form.

**17. Your loss became NaN ("not a number") or infinity. What do you check?**
The learning rate (too large), feature scaling, missing or extreme values in the data, and mistakes in the gradient (a gradient check).

## Last-minute card
```text
w ← w − α·∂J/∂w   (all at once, old values)
too small → slow;  too large → oscillate / diverge
quadratic: 0 < α < 2 / λ_max
scale features → rounder bowl → faster
batch / SGD (1) / mini-batch (e.g. 32)
momentum: v ← βv + g ; w ← w − αv
stop: small gradient + validation + max steps
zero gradient: min, saddle or max
```
