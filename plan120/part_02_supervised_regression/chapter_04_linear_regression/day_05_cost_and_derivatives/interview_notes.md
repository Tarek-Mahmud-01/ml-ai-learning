# Day 5 — Interview notes

[← Chapter page](../README.md)

Cover the answer, say yours aloud, then compare.

**1. What is a cost function?**
One number that measures all of a model's mistakes. Training looks for the parameters with the lowest cost.

**2. What is the difference between loss and cost?**
Often, loss means one example's mistake and cost means the average over the data. Many people use the words in the same way, so I say which one I mean.

**3. Write the cost of linear regression.**
J(w, b) = (1/2n) Σ(wx + b − y)². It is half the mean squared error.

**4. Why divide by 2? Why by n?**
The 2 cancels when we differentiate. Dividing by n gives an average, so the size does not grow with the number of rows. Neither changes the best weights.

**5. Why squared errors?**
Signs do not cancel, big errors count more, the derivative is smooth everywhere and shrinks near the minimum, and for linear models there is one minimum with a closed form (if the x values vary).

**6. What is a derivative?**
The instantaneous rate of change of a function, the slope of its tangent line.

**7. What is a partial derivative?**
The derivative with respect to one variable while all the others are held fixed.

**8. State the chain rule.**
d/dx f(g(x)) = f′(g(x)) · g′(x). Backpropagation applies it layer by layer.

**9. What are the gradients of J?**
∂J/∂w = mean((ŷ − y)·x) and ∂J/∂b = mean(ŷ − y).

**10. What happens at the minimum?**
Both partial derivatives are zero. For linear regression, solving these two equations gives the closed form line.

**11. Is the cost of linear regression convex?**
Yes. With squared error it is a convex quadratic, so a local minimum is global. It has a single minimum if the features are not redundant (no feature can be built exactly from the others). Costs of neural networks with hidden layers are usually not convex.

**12. Why is MSE more common than MAE as a training loss for regression?**
MSE is smooth, and its gradient shrinks as errors shrink. MAE has a corner at zero and a constant-size gradient, but it is more robust to outliers. Huber loss mixes the two.

**13. What is gradient checking?**
Comparing an analytic gradient with a numeric one, usually a central difference in double precision, to find bugs.

**14. Forward or central difference?**
Central is usually much more accurate (its error shrinks like h², not h), but it needs two evaluations per parameter.

**15. Why not use a very tiny h?**
Floating-point round-off. f(x + h) and f(x) become almost equal, their difference loses digits, and dividing by h magnifies the noise.

**16. How does autograd differ from a numeric derivative?**
Autograd applies the chain rule to the recorded operations, so it is exact up to rounding. Reverse mode gets all the partials of one output for about the cost of a few forward passes. A numeric gradient needs about two passes per parameter.

**17. A gradient check fails. What do you check?**
Double precision, the step size, the sign and the factors such as 1/n or 2, whether I am near a zero gradient or a corner, and whether the function is the same in both calculations.

## Last-minute card
```text
J = (1/2n) Σ(ŷ − y)²            = MSE / 2
∂J/∂w = mean((ŷ − y)·x)         ∂J/∂b = mean(ŷ − y)
minimum: both = 0
derivative = slope; + means f goes up
chain rule: outer'(inner) × inner'
central: (f(x+h) − f(x−h)) / 2h   check in float64
tiny h → round-off noise
|d| has a corner at 0
```
