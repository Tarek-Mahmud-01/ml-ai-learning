# Day 18 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | The **learning rate α** and the **stop rule** (the number of steps, or how small the slope must be). The computer cannot choose them for you. |
| 2 | The MLE is 3 / 3 = **1**. It is not sensible: after only 3 flips, "this coin never shows tails" is too strong. A prior or a penalty keeps the estimate away from the edge. |
| 3 | The probability given to the true label (benign) is 1 − 0.8 = 0.2. The loss is −ln 0.2 = **1.609**. |
| 4 | **0**. For p = (1, 0): −(1 × ln 1 + 0 × ln 0) = 0, because ln 1 = 0 and we use 0 × ln 0 = 0. There is no surprise. |
| 5 | Squared error is the MLE for **numbers with Gaussian noise**. Log loss is the MLE for **yes/no labels**. |
| 6 | dL/dz = p − y = 0.9 − 1 = **−0.1**. The slope is negative, so gradient descent raises z a little (a small push, because the model is already nearly right). |
| 7 (a) | The penalty is for the **weights**. The intercept only sets the base level of the score. Penalising it would pull the probabilities toward 0.5, whatever the data says. |
| 7 (b) | For every row the probability of the true label is 0.5, and −ln 0.5 = ln 2 = **0.6931**. |
| 8 | **C = 0.01**. Since C = 1 / (λn), a small C means a large λ, which means a strong penalty. |
| 9 | Accuracy only checks the side of 0.5. One model may give 0.51 on its right rows and another 0.99. Log loss sees how sure each one was (dataset practice, lesson 3). |

## Final task (by hand)
1. The probabilities given to the true labels are **0.8, 0.7, 0.6** (row 2 has y = 0, so 1 − 0.3 = 0.7). The
   likelihood is 0.8 × 0.7 × 0.6 = **0.336**.
2. The log-likelihood is ln 0.336 = **−1.0906**. The log loss is 1.0906 ÷ 3 = **0.3635**. The row losses are 0.2231,
   0.3567 and 0.5108, so **row 3** (p = 0.6) costs the most.
3. With p = 0.99 on row 2 the probability of the true label is 0.01, and the loss of that row is 4.6052. The new
   log loss is (0.2231 + 4.6052 + 0.5108) ÷ 3 = **1.7797**. One sure mistake multiplies the loss by about 5.
4. The likelihood is the product of the probabilities that the model gives to the true labels. Taking ln turns the
   product into a sum, and the best weights stay the same because ln always rises. A minus sign and a division by n
   turn "largest sum" into "smallest average": the log loss. So the weights with the maximum likelihood are the weights
   with the minimum log loss.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
