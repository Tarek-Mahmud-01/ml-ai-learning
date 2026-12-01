# Day 6 — Answers

**Open this only after you try.**

## Quick checks

| Check | Answer |
|---|---|
| 1 | The gradient points to where the cost **rises** fastest. So the opposite direction **lowers** it (for a small enough step). |
| 2 | The slope for w is positive (4), so **w goes down**. The slope for b is negative (−1), so **b goes up**. |
| 3 | f″ = 10, so c = **10**. It converges when **0 < α < 0.2**. |
| 4 | PyTorch **adds** each new gradient to the old ones. So each step uses the **sum of all gradients so far**. This acts like momentum with β = 1, which has no brake: the weights swing past the minimum again and again and do not settle. |
| 5 | The limit is 2 ÷ 40 = 0.05. **α = 0.04 converges. α = 0.06 does not** (it diverges). |
| 6 | If validation or test rows help to calculate μ and σ, information leaks into training, so their scores are no longer honest. |
| 7 | The bowl has a very flat valley. Along it, w and b can change together a lot while the cost on this data changes only a little. |
| 8 | 1,000 ÷ 100 = 10 updates per epoch, so **50** updates in 5 epochs. |
| 9 | When the gradients are **noisy** (SGD or mini-batch), so that the parameters can settle near the minimum. |
| 10 | **No.** It may be a local minimum, a saddle point or even a maximum. For linear regression with squared error, which is convex, a zero gradient does mean the lowest cost. |

## Final task (example answer)
1. Gradient descent is **diverging**: every step overshoots more, because α is above the limit.
2. For linear regression, calculate H = [[mean(x²), mean(x)], [mean(x), 1]] and keep α below 2 ÷ (its largest eigenvalue). For raw `bmi` this is about 0.0028, so 0.01 is too large.
3. **Standardise** `bmi` with the training mean and standard deviation. The bowl becomes round, and a rate such as 0.1 works.
4. Watch the cost curve, stop when the gradient is very small (and keep a step limit), and compare the validation RMSE with the closed form and the baseline.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
