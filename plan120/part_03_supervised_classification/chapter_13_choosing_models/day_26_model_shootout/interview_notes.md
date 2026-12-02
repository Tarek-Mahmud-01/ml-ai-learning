# Day 26 — Interview notes: 20 questions on Days 16 to 26

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

## Probability and logistic regression (Days 16 to 19)

**1. What is the difference between regression and classification? Why predict a probability?**
Regression predicts a number. Classification predicts a category. A probability says **how sure** the model is, so you can choose the cost-based threshold and rank cases.

**2. Explain Bayes' theorem with an example.**
It updates a belief with evidence: P(A|B) = P(B|A) · P(A) ÷ P(B). Example: a test for a rare illness. Even with a good test, a positive result may still mean a low chance of illness, because the illness is rare (the prior is small).

**3. Why not use linear regression on 0/1 labels?**
It can predict below 0 or above 1, so the output is not a probability. Its squared-error loss also fits a yes/no label badly. Logistic regression squeezes the score into 0 to 1.

**4. What does the sigmoid do? How do you read a logistic coefficient?**
The sigmoid turns any score into a number between 0 and 1: 1 ÷ (1 + e^(−z)). A coefficient w is a change in **log-odds**. When the feature goes up by 1, the odds are multiplied by e^w, with the other features held fixed.

**5. What is log loss, and why not MSE for classification?**
Log loss is −[y·ln p + (1−y)·ln(1−p)], averaged over rows. It punishes a confident wrong answer very hard. It comes from maximum likelihood. With a sigmoid, MSE gives a non-convex loss with flat parts, so training is worse.

**6. How is logistic regression trained?**
By gradient descent on the log loss: compute the predicted probabilities, then the gradient (X transposed times p − y, divided by n), and move the weights a small step against it. Repeat until the loss stops falling.

**7. What does softmax do?**
It turns K scores into K probabilities that are positive and add up to 1. It is used for more than two classes.

## Metrics and thresholds (Days 20 to 22)

**8. Why is accuracy a trap on imbalanced data? Define precision, recall and F1.**
A model that always says "not fraud" gets high accuracy if fraud is rare. Precision: of the predicted positives, how many are right. Recall: of the real positives, how many were found. F1 is a mix of both and is low if either is low.

**9. ROC-AUC or PR-AUC?**
ROC-AUC is the chance that a random positive gets a higher score than a random negative. With a very rare positive class, PR-AUC shows the problem more clearly, because it looks only at the positive predictions.

**10. How do you choose a threshold? What is calibration?**
0.5 is not magic. I sweep the threshold on validation data and take the one with the lowest expected cost (cost of a false positive and of a false negative). A calibrated model's 70% is right about 70% of the time. This matters when the probability itself is used, for example in a price or a risk.

## The four classifiers (Days 23 to 25)

**11. When do you use KNN?**
When distance between rows has a real meaning, the data is small or medium, and a slow prediction is acceptable. It has no training, but every prediction compares with all stored rows. It needs scaling.

**12. Why does KNN suffer with many features?**
In high dimensions all points are almost equally far away, and many useless features add noise to the distance. The neighbours stop being meaningful. This is the curse of dimensionality.

**13. When do you use Naive Bayes? Why "naive"?**
When data is small, features are counts or words, or you need a model in seconds. It is "naive" because it assumes the features are independent inside each class. This is often wrong, yet the model can still rank well. Its probabilities are often poorly calibrated.

**14. Generative or discriminative? LDA, QDA or logistic regression?**
A generative model (Naive Bayes, LDA, QDA) learns how each class makes its data, then uses Bayes. A discriminative model (logistic) learns the boundary directly. LDA shares one covariance (a straight boundary), QDA has one per class (a curved boundary, more parameters). Logistic regression makes fewer assumptions about the data.

**15. What are support vectors? What do C and gamma do?**
Support vectors are the training points on or inside the margin: they alone define the boundary. A large C punishes mistakes more (a narrow margin, a risk of overfit). In the RBF kernel, a large gamma makes each point's influence short, so the boundary becomes wiggly.

**16. When do you use an SVM?**
For small or medium data with a curved boundary, when you can scale the features and tune C and gamma. It is slow to train on very many rows, and its prediction cost grows with the number of support vectors.

## The shoot-out (Day 26)

**17. What does "no free lunch" mean in practice?**
No model is best on every problem, so I test candidates on my own data. A ranking from another dataset is only a hint.

**18. How do you compare models fairly?**
Same rows, same stratified folds, a metric chosen before, preparation inside each fold (never before the split), a similar tuning effort for every model, and the test rows locked until the end.

**19. Two models have almost the same CV score. What do you do?**
I compare them fold by fold. If the simpler or cheaper one is within about one standard error of the best, I usually take it, because the evidence is too weak to pay for more complexity. A tuned model's best CV score is also a little optimistic, so I confirm it on separate data.

**20. How do you serve a model safely?**
I save the **whole pipeline**, so preparation is the same in training and in use. The API checks every row and refuses missing, non-numeric or impossible values with a 422. A test compares the API's answer with the model. I load only model files I made myself, because a joblib file can run code.

## Last-minute card
```text
CV score = mean of K fold scores (± std)        stratified = same class shares in each fold
same rows, folds, metric, effort      preparation INSIDE each fold      test rows locked
scaling: helps KNN and SVM on mixed units, can hurt when columns share one unit
near tie -> within about 1 SE -> take the simpler model
KNN: slow predict, needs scaling      SVM: curved boundary, slow on huge data
NB: tiny and fast, naive assumption   logistic: fast, small, readable, probabilities
API: check EVERY row, 422 for bad input, test it
```
