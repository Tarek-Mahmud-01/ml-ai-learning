# Day 7 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is multiple linear regression?**
A model that predicts a number as a weighted sum of several features plus an intercept.

**2. What is a dot product? Where is it in linear regression?**
Multiply matching items and add them. One prediction is the weights dotted with the features, plus the intercept.

**3. When can you multiply two matrices?**
When the number of columns of the first equals the number of rows of the second. (n × m) times (m × p) gives (n × p).

**4. Is AB the same as BA?**
In general, no. Sometimes one of them is not even possible.

**5. Why is NumPy much faster than Python loops?**
It runs compiled, optimised code over blocks of numbers. The loops run one Python step at a time.

**6. Write the cost and its gradient in matrix form.**
J = (1/2n)‖Xw − y‖². The gradient is (1/n)Xᵀ(Xw − y).

**7. What is the normal equation? Where does it come from?**
XᵀXw = Xᵀy. It comes from setting the gradient of the squared-error cost to zero.

**8. When does the normal equation fail?**
When XᵀX is singular: exact collinearity, or fewer rows than weights. When columns are nearly collinear, the result can be numerically unstable.

**9. What is the cost of the normal equation?**
About n·p² to build XᵀX and about p³ to solve the system. It becomes heavy when p is very large.

**10. Why use gradient descent for huge data?**
It does not build or solve a p × p system. With mini-batches it reads a few rows at a time. It needs a learning rate and usually scaled features.

**11. inv, solve or lstsq?**
Do not invert just to solve a system. solve is for a well-behaved square system. lstsq works on X directly and handles collinear columns, so it is a safe choice for regression.

**12. Why do we use partial pivoting?**
To avoid dividing by zero or by a very tiny number, which can destroy accuracy.

**13. What does multicollinearity do to the coefficients?**
With exact collinearity they are not unique. With near collinearity they become unstable: they can change a lot, even change sign, when the data changes a little. Predictions can still be fine.

**14. How do you read a coefficient?**
The change in the prediction for one more unit of the feature, with the other features fixed. It depends on units and on the other features. It is not proof of a cause.

**15. A feature has a positive correlation with the target but a negative weight. Is that a bug?**
Not necessarily. The weight answers a different question: the effect with the other features fixed. Correlated features can change the sign. I would also check how stable the weight is.

**16. Can validation error be lower than training error?**
Yes, especially with a small validation set. The score depends on which rows land in it.

**17. Why add a column of ones?**
So the intercept is one more weight, and the model is the single product Xw.

**18. What does Xᵀe = 0 mean?**
At the least-squares solution, the residuals have zero dot product with every column of X. With a column of ones, the residuals add to zero.

## Last-minute card
```text
a·b = Σ aᵢbᵢ          ‖a‖ = √Σaᵢ²
(n×m)(m×p) = (n×p)    AB ≠ BA in general
ŷ = Xw  (column of 1s)
∇J = (1/n) Xᵀ(Xw − y)
XᵀXw = Xᵀy            solve, do not invert
solving: about p³
collinear → XᵀX singular → lstsq / drop / regularise
coefficient = +1 in xⱼ, others fixed (not a cause)
```
