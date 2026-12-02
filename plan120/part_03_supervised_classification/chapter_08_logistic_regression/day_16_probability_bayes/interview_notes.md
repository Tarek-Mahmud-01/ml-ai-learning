# Day 16 — Interview notes

[← Chapter page](../README.md)

Cover the answer, say yours aloud, then compare.

**1. What is the difference between regression and classification?**
Regression predicts a number. Classification predicts a category. A good classifier also gives a probability for each category.

**2. Why predict probabilities, and not just labels?**
A probability shows how sure the model is. With it I can choose the decision threshold, rank cases, and compare the expected cost of each action. A label hides all of this.

**3. What is conditional probability?**
P(A | B) is the probability of A among the cases where B is true: P(A and B) divided by P(B).

**4. Is P(A | B) the same as P(B | A)?**
Usually not. In Spambase training emails, P("free" | spam) is about 0.56, but P(spam | "free") is about 0.80.

**5. Explain Bayes' theorem with an example.**
Posterior equals likelihood times prior, divided by the probability of the evidence. Example: 1% have a disease, the test finds 90% of sick people and wrongly flags 5% of healthy people. After a positive test the chance of disease is only about 15%.

**6. Why is that number so low?**
Healthy people are far more common, so their 5% of false positives outnumber the true positives. Ignoring this is called base-rate neglect.

**7. Prior or posterior: what is the difference?**
The prior is the belief before seeing the evidence. The posterior is the belief after it. The posterior can be the prior for the next piece of evidence.

**8. What do you assume when you multiply evidence step by step?**
That the pieces of evidence are conditionally independent given the class. If they are not, the same information is counted more than once and the probabilities become too extreme.

**9. Independent or uncorrelated: what is the difference?**
Uncorrelated means no linear relationship. Independent means knowing one tells nothing about the other. Independence implies zero correlation (when it exists), but not the other way. For example, X symmetric around 0 and Y = X squared.

**10. What is expected value?**
The probability-weighted average of all possible values. It is the long-run average, and it may not be a value that can happen.

**11. What is variance?**
The expected squared distance from the expected value. Its square root is the standard deviation.

**12. When do you use Bernoulli, Binomial and Poisson?**
Bernoulli: one yes or no trial. Binomial: the number of successes in n independent trials with the same probability. Poisson: the number of events in a fixed window, when they happen independently at a steady rate.

**13. What is the difference between a pmf and a pdf?**
A pmf gives probabilities of separate values. A pdf gives a density for a continuous variable. Probability is the area under the pdf, so the density can be larger than 1.

**14. Permutations or combinations?**
Permutations count ordered selections. Combinations ignore the order, so they are permutations divided by k factorial.

**15. State the Law of Large Numbers.**
The average of many independent samples from a distribution with a finite mean gets close to that mean. The typical error shrinks about as one over the square root of n. It does not mean that a coin "owes" you tails.

**16. What is Monte Carlo estimation?**
Using random samples to estimate a quantity, for example estimating pi from the share of random points inside a quarter circle. Its error shrinks slowly, about one over the square root of n.

**17. What is a Markov chain?**
A sequence of states where the next state depends only on the current state. The transition probabilities form a table whose rows add to 1.

**18. Your spam filter learned that a person's name means "not spam". What do you do?**
I treat it as a result of how the data was collected. It will not carry over to other users, so I remove that kind of feature or collect more varied data, and I test on data from other sources.

## Last-minute card
```text
P(A|B) = P(A and B) / P(B)
P(H|E) = P(E|H) P(H) / [ P(E|H) P(H) + P(E|not H) P(not H) ]
prior → evidence → posterior → next prior (conditional independence!)
E[X] = Σ x p(x)      Var = Σ (x − E[X])² p(x)
independent ⇒ uncorrelated, not the reverse
Bernoulli (1 trial)  Binomial (n trials)  Poisson (count)  Exponential (wait)
Uniform (flat)  Normal (bell);  density ≠ probability
LLN: error ~ 1/√n
Markov: next depends only on now
```
