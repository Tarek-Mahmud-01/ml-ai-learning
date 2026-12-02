# Day 24 — Answers

[← Day page](README.md)

**Open this only after you try.**

## Quick checks

| Check | Answer |
|---|---|
| 1 | Logistic regression is **discriminative** (it learns the boundary, `P(c\|x)`). Naive Bayes is **generative** (it learns `P(x\|c)` and `P(c)`, then uses Bayes' rule). |
| 2 | `P(x)` is the same number for every class. It makes both scores bigger or smaller by the same factor, so it cannot change which class is larger. We only need it to turn the scores into probabilities that add to 1, and then it is the **sum** of the scores. |
| 3 | **3**. The column holds the count of the word in the message. (With `binary=True` it would be 1.) |
| 4 | **3 times**. The score is `Σ x_w × log θ`, and `x_w = 3` for this word, so `log θ_spam,claim` is added three times. |
| 5 | A big `α` adds a big pretend count to every word. The spam class has fewer words than the ham class, so it is smoothed more, and all words start to look alike. The words lose their power, and the prior (ham 7 times out of 8) wins more often. "Spam found" falls from 90 (`α = 1`) to 75 (`α = 5`). |
| 6 | One **mean** and one **variance** for each column in each class, plus the class priors. With 30 columns and 2 classes: 2 × 30 means + 2 × 30 variances = 120 numbers, and the 2 priors. |
| 7 | The **variance** of each column (inside that class): each column with itself. |
| 8 | QDA estimates one covariance matrix **per class**. With 30 columns that is 465 numbers per class (990 in all, against 525 for LDA), and each class has fewer rows than the whole data. Too many numbers from too few rows give an unstable estimate. |
| 9 | They are about **equal**: LDA 0.254 and QDA 0.250. QDA is clearly better only from 20 rows per class (0.173 against 0.213). With so few rows, QDA's extra freedom costs as much as it gains. |
| 10 | TF-IDF values are about **5.3 times smaller** than counts (the sums for spam are 1,968 and 10,440). So `α = 1` is a much stronger pretend count on TF-IDF. A smaller `α` (0.03 to 0.1) gives the same amount of smoothing and fixes it. |
| 11 | The message has only 3 words, and two of them (`july`, `26th`) point to spam. With so few words, nothing balances them except the prior. A long message has dozens of words, and one word cannot decide. |

## Done when (paper exercise)
**Spam probability by hand** with the toy corpus of lesson section 2, for the new message **"free prize"**, `α = 1`:
- spam = 2/5 × (2+1)/(6+10) × (1+1)/(6+10) = 0.4 × 0.1875 × 0.125 = **0.009375**
- ham = 3/5 × (0+1)/(9+10) × (0+1)/(9+10) = 0.6 × 1/361 = **0.001662**
- P(spam) = 0.009375 ÷ (0.009375 + 0.001662) = **0.849**, so the answer is spam. With `α = 0`, "prize" gives ham probability 0, so P(spam) = 1.

**When does LDA beat QDA?** When rows are few, or when the classes have about the same shape (same covariance): LDA has fewer numbers to estimate, so it has lower variance. QDA wins when there are many rows and the classes clearly have different covariances: then LDA's straight boundary has a bias that does not go away (in our simulation, 0.138 against 0.188 with 1,000 rows per class).

## Final task (example answer)
1. The 98.8 % is much better than the baseline "always ham" (87.6 %), but accuracy hides the mistakes that matter: the model found **89 of 96** spam messages (recall 92.7 %) and made **2** false alarms among 679 good messages. One message is 0.13 points, and we tuned `α` on these same rows, so the number is a little optimistic.
2. A **good message in a hidden folder** is worse than a missed spam: the person may never see an important message, while a missed spam is only annoying. I would raise the bar for "spam" (for example a lower prior for spam, or a higher threshold, chosen from the costs on validation data, Day 22), and put doubtful messages in a visible "maybe" folder.
3. Our messages come from one collection (a UK forum, a Singapore university and a thesis) and the same time. Real phones get other languages, other words and new spam tricks, and the share of spam may be different. The model only knows the words it saw.
4. I would test on messages from another time or place, check the probabilities (they are often too extreme), compare with logistic regression on TF-IDF, use the test rows once at the end, and keep watching the numbers after the launch, because spammers change their text.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
