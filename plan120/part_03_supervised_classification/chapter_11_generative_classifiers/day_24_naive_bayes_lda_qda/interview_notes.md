# Day 24 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is the difference between a generative and a discriminative model?**
A discriminative model learns the boundary, `P(class | features)`, directly. A generative model learns how each class produces its features, `P(features | class)`, and the class shares `P(class)`, and then uses Bayes' rule. Logistic regression is discriminative. Naive Bayes, LDA and QDA are generative.

**2. How does Naive Bayes classify a row?**
For each class it multiplies the prior by the probability of each feature given that class. It takes the class with the largest result. In practice it adds logs instead of multiplying.

**3. Why is it called "naive"? Is that a problem?**
It assumes the features are independent given the class. This is rarely true (the words "free" and "prize" appear together). It is often not a big problem for classification, because we only need the right class to win. But the probabilities can be too extreme.

**4. What is Laplace smoothing and why do you need it?**
Without it, a word never seen in a class has probability 0, and one such word makes the whole product 0. Laplace smoothing adds a small count alpha to every word: `(count + alpha) ÷ (N + alpha × V)`. I tune alpha on validation data. Too large hides the evidence.

**5. Why do we use log-probabilities?**
A product of many small probabilities underflows to 0 on a computer. Adding logs is safe, and the class with the larger sum is the same class.

**6. Multinomial, Bernoulli and Gaussian Naive Bayes: when do you use which?**
Multinomial for word counts (or TF-IDF). Bernoulli for yes/no features, such as "word present", and it also learns from absent words. Gaussian for numeric columns, with one normal curve per column per class.

**7. Why does Naive Bayes work well on text?**
There are very many columns (words) and often few rows. Naive Bayes estimates each word separately, so it needs only counting, it trains in one pass, and the independence assumption is not fatal for ranking. It is a strong, fast baseline for text.

**8. Are Naive Bayes probabilities reliable?**
Not always. Features that are really linked are counted as separate evidence, so probabilities are often too extreme. In our SMS data, 3 of 440 messages with a spam probability below 0.0001 were spam. I check calibration if I need the probabilities.

**9. What does LDA assume?**
Each class is a normal cloud, and all classes share the same covariance matrix. Then the boundary is a straight line or plane.

**10. LDA or QDA?**
LDA has fewer numbers to estimate, so it is better with few rows or when the classes have similar shapes. QDA allows each class its own covariance, so it fits curved boundaries, but it needs many more rows. In a simulation with different class shapes, QDA won from 20 rows per class.

**11. How is LDA related to logistic regression?**
For two classes, the log-odds of LDA are linear in the features, the same form as logistic regression. LDA gets the weights from means and a covariance matrix by formulas. Logistic regression finds them by maximising the likelihood of the labels, and it assumes less about the features.

**12. What is a covariance matrix? What is the Mahalanobis distance?**
A covariance matrix is a table with the variances of the columns on the diagonal and the covariances of each pair elsewhere. The Mahalanobis distance measures the distance from a class mean in units of the class's own spread and tilt. With the identity matrix it is the Euclidean distance.

**13. Why did QDA fail on 30 columns of breast cancer, and what do you do?**
Some columns are almost copies of each other (radius, perimeter, area), so one class covariance matrix is nearly singular and cannot be inverted safely. I shrink it toward the identity with `reg_param`, or I use LDA, or I remove the near-copy columns.

**14. Do these models need feature scaling?**
Not for the maths: plain LDA and QDA give the same answers when you rescale a column, and Naive Bayes treats columns separately. Scaling helps the numerics (for example QDA's tolerance). It does matter when I shrink (`reg_param`, `shrinkage`), and GaussianNB's default `var_smoothing` depends on the scale of the largest variance, so I check it.

**15. Counts or TF-IDF for Naive Bayes?**
TF-IDF gives more weight to rare words and scales each message to length 1. In our data it gave a better log loss, but only after I tuned alpha again, because TF-IDF numbers are about five times smaller than counts.

**16. Where can leakage enter a text model?**
The vocabulary and the TF-IDF weights must be learned on the training messages only. Exact duplicate messages must not be on both sides of the split. In the SMS data, 8 % of the validation messages had an exact copy in training before I removed the copies.

**17. Naive Bayes got 98 % accuracy on spam. Is it good?**
I compare it with the baseline "always ham" (88 % here), and I look at recall and false alarms. A good message in the spam folder usually costs more than a missed spam, so I choose the prior or threshold from the costs.

**18. How do you handle an imbalanced class with Naive Bayes?**
The class prior is a dial: changing it moves the decision like a threshold. In our test, raising the spam prior from 12 % to 50 % found only 4 more spam and added 14 false alarms. I choose it from the costs on validation data.

**19. Name one weakness each of Naive Bayes, LDA and QDA.**
Naive Bayes: extreme probabilities and independence. LDA: one shared shape, and a poor covariance estimate with few rows. QDA: many parameters, unstable with few rows or near-copy columns.

## Last-minute card
```text
P(c|x) ∝ P(c) × P(x|c)        naive: P(x|c) = product of P(x_i|c)        add LOGS
Laplace: (count + a) / (N_c + a·V)         a = 0 -> one unseen word kills the class
Gaussian NB: a normal curve per column per class (mean, variance)
covariance matrix: variances on the diagonal; LDA = one shared Σ, straight boundary
δ_c(x) = x'Σ⁻¹μ_c − ½ μ_c'Σ⁻¹μ_c + ln P(c)
QDA = one Σ per class, curved boundary, needs more rows, reg_param
few rows or alike shapes: LDA   |   many rows, different shapes: QDA
```
