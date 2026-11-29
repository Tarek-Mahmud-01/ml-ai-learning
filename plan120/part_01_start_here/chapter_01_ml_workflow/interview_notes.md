# Day 1 interview notes: questions and simple answers

**How to use:** read a question, close your eyes, answer **aloud**, then check. Say it in your own words.

**Answer pattern:** short answer → one reason → one example.

---

## A. Machine learning basics

**1. What is machine learning?**
> Machine learning is a branch of AI in which a computer learns patterns from data and uses them to make predictions or decisions on new data, without a person writing every rule.

**2. How is it different from traditional programming?**
> In traditional programming, a person writes the rules. In machine learning, the computer learns patterns from data, and the result is a model.

**3. When should you not use machine learning?**
> When a clear rule already solves the problem, when there is no suitable data, or when the value or safety does not justify it. Example: calculating a fixed tax.

**4. What is the difference between regression and classification?**
> Regression predicts a number, such as a price. Classification predicts a category, such as spam or not spam.

---

## B. How a model learns

**5. What happens inside when a model trains?**
> In many models, training starts with initial parameters. The model predicts, a loss function measures the error, and an optimization method changes the parameters to reduce the loss. This repeats until a stopping rule is met. Some algorithms, such as decision trees, learn in a different way.

**6. What does "choose the model shape" mean?**
> It means choosing the form of the model, such as `ŷ = w×x + b`. Training then finds the parameters `w` and `b`.

**7. How does gradient descent improve the parameters?**
> It calculates the gradient of the loss and moves each parameter a small step in the opposite direction.
> `new w = old w − learning rate × gradient`

**8. What happens if the learning rate is too big or too small?**
> If it is too big, the loss can jump around or grow. If it is too small, training is very slow.

**9. What is the difference between a parameter and a hyperparameter?**
> A parameter is learned from training data, such as a weight. A hyperparameter controls the model or training and is set from outside, such as the learning rate.

---

## C. Data splitting

**10. What are train, validation and test data?**
> Train data is for learning. Validation data is for comparing and choosing models. Test data is for the final check of the chosen model.

**11. Why should we not choose a model with test data?**
> Because the test data would then influence our choice. It would no longer be a fresh final check, and the score could look better than real performance.

**12. Why do we use a seed?**
> To repeat the same random split with the same data, code and library setup. Then we can compare models on the same rows.

**13. When is a random split wrong?**
> For example, with time data we usually train on the past and test on the future. With repeated patients, we usually keep all rows of one patient in the same part.

---

## D. Data leakage

**14. What is data leakage?**
> It is when information that should not be available is used while building the model. The evaluation then looks better than real performance.

**15. Give an example.**
> To predict, on the joining day, whether a customer will leave, I cannot use the account closing date. It is not known at prediction time.

**16. How do you reduce leakage?**
> I split correctly, learn preprocessing from training data only, and use only features known at prediction time. I also check for repeated people and for columns that contain the answer.

**17. Is text data leakage?**
> Not because it is text. Text or numbers can both be safe or leaking. I check how the information was obtained and whether it is available at prediction time.

---

## E. Baseline

**18. What is a baseline, and why do you need it?**
> It is a simple starting point. It shows whether a new model is really better.

**19. What was your baseline?**
> I predicted the training mean, 153.1, for every patient in the scikit-learn diabetes data. With a 70/15/15 split and seed 42, the validation MAE was 65.07 and the RMSE was 75.30.

**20. A new model has validation RMSE 80. Is it better than your baseline?**
> No. 80 is higher than 75.30 on the same validation data. For RMSE, lower is better.

**21. A new model has validation RMSE 60. Can you use it immediately?**
> No. It is better than the baseline on this metric. I would select it, check it once on test data, and check large errors, leakage, safety and whether it is good enough for the purpose.

---

## F. Metrics

**22. What is MAE?**
> The average size of the errors. `MAE = average of |y − ŷ|`. It has the same unit as the target.

**23. What are MSE and RMSE?**
> MSE is the average squared error. RMSE is the square root of MSE, so it has the same unit as the target.

**24. When do you choose MAE, and when RMSE?**
> MAE when the cost grows evenly with the error size. RMSE when large errors need extra weight. I choose the metric before comparing models.

**25. Can RMSE be smaller than MAE?**
> No, when both use the same errors. They are equal when all errors have the same size.

**26. Which constant prediction is best for MSE, and which for MAE?**
> The mean minimizes MSE. A median minimizes MAE. This is guaranteed on the data used to calculate them.

**27. (Trap) On validation data, the training median had a lower RMSE than the training mean. Is the proof wrong?**
> No. The training mean is best for squared error on the training data. Validation data is different. Here, its mean was 144.29, closer to the training median 143.0 than to the training mean 153.1.

| Guess learned from training | Training RMSE | Validation RMSE |
|---|---|---|
| Mean 153.1 | 76.52 | 75.30 |
| Median 143.0 | 77.19 | 74.79 |

---

## G. Model problems and error analysis

**28. What is overfitting?**
> The model follows details of the training data that do not repeat. A common sign is low training error and much higher validation error.

**29. What is underfitting?**
> The model has not captured the useful pattern. A common sign is high error on both training and validation data.

**30. Why do you look at the biggest errors?**
> To find where the model is weakest. In my baseline, the 10 biggest validation errors were patients with scores far from 153.1: seven high and three low.

---

## H. Code questions

**31. What is the difference between `*` and `**` in Python?**
> With numbers, `*` multiplies and `**` raises to a power. `5 * 2` is 10, and `5 ** 2` is 25.

**32. How do you split data without scikit-learn?**
> I shuffle the row positions with a seeded random generator, calculate the sizes, and slice the order into train, validation and test parts. This is for independent rows.

**33. What does `np.argsort` do?**
> It returns the positions that would sort the values from small to large. I reverse them to get the largest errors first.

---

## Last-minute card

```text
ML        →  learn patterns from data, use them on new data
Train     →  learn
Validation→  choose
Test      →  final check
Leakage   →  information that should not be available
Baseline  →  simple score to compare with
MAE       →  average error size        (best constant: median)
RMSE      →  big errors weigh more     (best constant: mean)
Overfit   →  train good, validation much worse
```

## My practice

Mark each group when you can answer it **aloud without looking**.

| Group | Day it was practised | Can answer without looking? |
|---|---|---|
| A. ML basics | | |
| B. How a model learns | | |
| C. Data splitting | | |
| D. Data leakage | | |
| E. Baseline | | |
| F. Metrics | | |
| G. Model problems | | |
| H. Code | | |
