# Day 19 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is softmax?**
A function that turns K scores into K positive numbers that add to 1: exponentiate each score and divide by the sum.

**2. Softmax or sigmoid?**
Softmax when exactly one of K classes is true. One sigmoid per label when several labels can be true at once. With two classes, softmax is the sigmoid of the score difference.

**3. Why do we subtract the maximum before the exponential?**
To avoid overflow. The result is mathematically the same, because the common factor cancels, and every exponent becomes zero or negative.

**4. What is log-softmax and why use it?**
The logarithm of softmax, calculated directly from the scores. It avoids taking the log of a probability that was rounded to 0.

**5. What happens if you add the same number to all scores?**
Nothing: the probabilities stay the same. So the K sets of weights are not unique without a penalty. With an L2 penalty, scikit-learn finds one solution, and for 3 or more classes the weights of each feature add to about 0 over the classes.

**6. What is the loss for multi-class classification?**
Cross-entropy: minus the log of the probability that the model gave to the true class, averaged over the rows.

**7. What is the gradient of softmax cross-entropy?**
With respect to the scores it is p − y. With respect to the weights it is Xᵀ(P − Y) ÷ n, plus the penalty term.

**8. Why is that gradient intuitive?**
It is the error. A class that got too much probability has a positive value, so its score goes down. The true class has a negative value, so its score goes up.

**9. What loss do you expect before training, with 10 balanced classes?**
About ln 10 = 2.30, if the model starts with equal probabilities. A much higher value often points to a bug or a bad start.

**10. Multinomial vs One-vs-Rest?**
Multinomial trains all classes together with one softmax loss, so the probabilities add to 1 by design. OvR trains K separate yes/no models and then normalizes their outputs.

**11. One-vs-Rest vs One-vs-One?**
OvR trains K models on all rows. OvO trains K(K−1)/2 models, each on the rows of two classes, and they vote. OvO grows fast with K. It can suit models that are slow on many rows.

**12. Which is more accurate, OvO or multinomial?**
It depends on the data. On the digits, OvO with logistic regression had the higher cross-validation accuracy in our run (0.982 against 0.963 with C=1). I compare them with CV.

**13. How do you read a confusion matrix?**
In scikit-learn, rows are the true classes and columns are the predictions. The diagonal is correct. A row shows where the true class goes. A column shows what a predicted class really contains.

**14. How do you investigate two confused classes?**
I count both directions, then look at the wrong examples and their probabilities. I use validation rows or out-of-fold predictions, not the test set.

**15. Does standardizing always help logistic regression?**
No. It helps when features have different units or ranges. On the digit pixels, which share one scale, it gave no gain once C was tuned. It also makes rarely used pixels very large.

**16. What does C do?**
It is the inverse of the penalty strength. Small C means a strong L2 penalty and smaller weights. I tune it with cross-validation on the training data.

**17. What happens without a penalty on perfectly separable data?**
No finite best solution exists: the weights keep growing. The result depends on when the solver stops, and the model can become far too sure.

**18. `CrossEntropyLoss` in PyTorch: do you apply softmax first?**
No. It takes the raw scores and applies log-softmax itself. Applying softmax first gives a wrong loss without any error.

## Last-minute card
```text
softmax_k = e^(z_k) / Σ e^(z_j)     only gaps matter; subtract max for safety
2 classes = sigmoid(z1 − z0)        multi-label = one sigmoid per label
L = −ln p(true)                     dL/dz = p − y      dL/dW = Xᵀ(P − Y)/n
OvR: K models     OvO: K(K−1)/2
confusion matrix: rows = truth
```
