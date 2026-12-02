# Day 18 — Interview notes

[← Chapter page](../README.md)

Cover the answer, say yours aloud, then compare.

**1. What does "training" a logistic regression mean?**
Finding the weights and the intercept that minimise log loss, which is the same as maximising the likelihood of the labels. There is no closed formula, so I use gradient descent or a similar optimiser.

**2. What is maximum likelihood estimation?**
Choosing the parameters that make the observed data most probable. For independent data I maximise the sum of log-probabilities. For a coin, the MLE of the bias is the share of heads.

**3. Why do we maximise the log-likelihood and not the likelihood?**
The likelihood is a product of many small numbers, which a computer rounds to 0. The log turns the product into a sum, and since the log always rises, the best parameters stay the same.

**4. Derive log loss from maximum likelihood.**
For one row the probability of the true label is p to the power y times (1 − p) to the power (1 − y). For independent rows I multiply, then take the log, which gives the sum of y ln p plus (1 − y) ln(1 − p). I flip the sign and divide by n. Maximising the likelihood is minimising this.

**5. Why cross-entropy and not mean squared error for classification?**
Cross-entropy is the maximum-likelihood loss for yes or no labels, and MSE is the maximum-likelihood loss for Gaussian noise. Also, with a sigmoid, the MSE slope has the factor p(1 − p), so it almost vanishes when the model is confidently wrong. Log loss gives a strong push, and it is convex (one bowl, no false valleys).

**6. What is entropy?**
The average surprise of a distribution: minus the sum of p ln p. A fair coin has the highest entropy, ln 2 (one bit). A coin that always lands heads has entropy 0.

**7. What is cross-entropy?**
The average surprise when the truth is p but I believe q: minus the sum of p ln q. Log loss is the average cross-entropy between the true labels and the predicted probabilities.

**8. What is KL divergence?**
Cross-entropy minus entropy: the extra surprise from believing q when p is true. It is never negative, it is 0 only when q equals p, and it is not symmetric.

**9. What is the gradient of log loss for logistic regression?**
The average of (p minus y) times x, in matrix form X transpose times (p minus y), divided by n. For the intercept it is the mean of p minus y. It has the same form as linear regression, with the sigmoid inside the prediction.

**10. Derive that gradient.**
For one row, dL/dp = −y/p + (1 − y)/(1 − p), and dp/dz = p(1 − p). Multiplying gives dL/dz = p − y. Then dz/dw = x, so dL/dw = (p − y) x.

**11. What baseline do you compare the log loss with?**
A model that predicts the training share for every row. Its log loss is the entropy of the label, 0.665 on our training rows. A model that always says 0.5 has ln 2, 0.693.

**12. Why scale the features before gradient descent?**
Raw features have very different sizes, so one learning rate cannot suit all weights: a rate that is safe for the big features is far too small for the small ones. With scaled features, an ordinary rate works and training is fast. The scaling numbers come from the training rows only.

**13. What happens when the classes can be separated perfectly?**
The likelihood keeps rising when the weights grow, so there is no best finite answer. The loss goes to 0 and the weights grow without limit. An L2 penalty makes the minimum unique.

**14. What does `C` mean in scikit-learn?**
The inverse of the penalty strength: C = 1 / (λ n) when the loss is the mean log loss plus (λ / 2) times the sum of squared weights. A small C is a strong penalty. I choose C on validation data.

**15. What does the learning rate change when the loss has a penalty?**
Only the speed. The penalised loss has one minimum, so every working learning rate ends at the same weights. A rate that is too big makes the loss jump around.

**16. Log loss or accuracy?**
Log loss when I need good probabilities, because it sees how sure the model was. Accuracy only sees the side of the threshold. Two models can have the same accuracy and very different log loss.

**17. A few rows carry most of your validation log loss. What do you do?**
I look at them. They are usually confident mistakes: a wrong label, an unusual case, or missing features. I check the data before I change the model.

## Last-minute card
```text
likelihood L = prod p_i^y (1-p_i)^(1-y)         log-likelihood = sum [y ln p + (1-y) ln(1-p)]
log loss = -(1/n) sum [y ln p + (1-y) ln(1-p)]   maximum likelihood = minimum log loss
H(p) = -sum p ln p      H(p,q) = -sum p ln q      KL(p||q) = H(p,q) - H(p) >= 0
gradient: grad_w = X'(p - y)/n (+ lam w)    grad_b = mean(p - y)
MSE = MLE for Gaussian noise;   log loss = MLE for yes/no
scale first; C = 1/(lam n): small C = strong penalty; choose C on validation rows
```
