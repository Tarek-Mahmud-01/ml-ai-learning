# Day 23 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. How does KNN make a prediction?**
It finds the k training rows closest to the new row. For a class, the neighbours vote. For a number, it takes their mean.

**2. What does "lazy learner" and "non-parametric" mean for KNN?**
KNN learns no weights. Training only stores the data, and the work is done at prediction time. Non-parametric means the model has no fixed set of parameters: it keeps the data itself.

**3. Euclidean, Manhattan or cosine: when do you use which?**
Euclidean for numeric columns on one scale. Manhattan when a single large gap should not decide, or with many columns. Cosine when the direction (the mix) matters and the length does not, for example word counts or text embeddings.

**4. What is the Minkowski distance?**
It is (Σ |aᵢ − bᵢ|ᵖ)^(1/p). With p = 1 it is Manhattan, with p = 2 it is Euclidean. A bigger p gives more weight to the largest gap.

**5. Why do you scale the features for KNN?**
KNN uses distances, so a column with big numbers dominates. In breast cancer, two area columns make 99 % of the raw squared distance. I fit the scaler on the training rows only, and I check on validation data that scaling helps.

**6. Does scaling always help?**
No. On the digits data, all pixels are already on one scale, and standardizing made the validation errors **worse**. A likely reason is that it gave the nearly empty border pixels the same say as the busy pixels in the centre. I always test it.

**7. How do you choose k?**
I try many values and keep the best validation score, or use cross-validation. With two classes I use an odd k to avoid ties. If scores are equal, I take the larger, smoother k. "k = √n" is only a starting guess.

**8. What happens for k = 1 and for k = n?**
k = 1 has high variance and can overfit: the training error is 0 because each row is its own neighbour. k = n always answers with the majority class, so it has high bias and underfits.

**9. Why is the training error of 1-NN useless?**
Each training row finds itself at distance 0, so the error is 0 whatever the data is. Only validation or cross-validation shows how it works on new rows.

**10. What is distance-weighted KNN?**
Each neighbour counts with a weight, usually 1/d, so closer rows have more say. If a neighbour has distance 0, it takes all the weight. It does not always help: on our data it gave no gain.

**11. Why is KNN prediction slow?**
The brute-force method calculates a distance to all n stored rows (about n × d work) for each new row. Training is free, but every prediction is expensive and the whole table stays in memory.

**12. Do KD-trees solve this?**
They help with few columns, because they skip boxes that are too far away. With many columns (about 30 in our test) they cannot skip anything and can be slower than brute force. For big, high-dimensional data, people use approximate nearest-neighbour search.

**13. What is the curse of dimensionality?**
With many columns, points become sparse and far apart. The nearest and the farthest points have almost the same distance, so "near" has little meaning. Useless columns make it worse. I select features or reduce dimensions first.

**14. What is cosine similarity? How does it relate to Euclidean distance?**
It is a·b ÷ (‖a‖ × ‖b‖), the cosine of the angle between two rows. Cosine distance is 1 minus it. On rows with length 1, Euclidean² = 2 − 2 × cosine, so both rank neighbours the same way.

**15. How does KNN do regression? What is its limit?**
It returns the mean of the neighbours' targets, possibly weighted. So it cannot predict a value outside the range of the training targets.

**16. Are KNN probabilities good?**
They are rough. The probability is votes ÷ k, so there are only k + 1 possible values, and a model can be 100 % sure and wrong. If probabilities matter, I choose k with log loss and check calibration (Day 22).

**17. How do you check that your own KNN is correct?**
I compare its predictions with scikit-learn's `KNeighborsClassifier` for several values of k, several p, and plain and weighted votes. In our test, 2,550 predictions had 0 differences.

**18. When would you choose KNN instead of logistic regression?**
When the boundary has an odd shape, there are few columns that all matter, and the data is not huge. I would not choose it for millions of rows or hundreds of columns. I always compare it with a simple baseline first.

**19. A KNN model looks great in the notebook. What do you check before using it?**
The baseline score, the number of validation rows (one row is 1.2 points here), whether I fitted the scaler and chose k on training and validation rows only, the wrong rows, the prediction time on the real data size, and the final test score, used once.

## Last-minute card
```text
KNN = store the rows; vote (or average) among the k closest
Euclidean √Σ(a-b)²   Manhattan Σ|a-b|   Minkowski (Σ|a-b|^p)^(1/p)   cosine a·b/(‖a‖‖b‖)
scipy cosine = DISTANCE (1 - similarity)
small k: high variance | big k: high bias (k = n: majority class)
scale the columns (fit on train only) - but test it
odd k for 2 classes; weights 1/d; ties go to the first class
curse of dimensionality: many columns -> near ≈ far
cheap to train, slow to predict; KD-tree helps only with few columns
```
