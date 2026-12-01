# Day 5 — Answers

**Open this only after you try.**

## Quick checks

| Check | Answer |
|---|---|
| 1 | J = SSE ÷ (2n) = 200 ÷ 40 = **5**. |
| 2 | They have the **same cost** J. |
| 3 | f goes **down** (negative slope). To make f smaller, move x **up**. |
| 4 | Outer: 2u with u = 3, so 6. Inner: 5. Result: **30**. |
| 5 | ∂f/∂w = **4** (b² is a constant for w). ∂f/∂b = 2b = **6**. |
| 6 | ∂J/∂w is positive, so **lower w**. ∂J/∂b is negative, so **raise b**. |
| 7 | ((2.5)² − (1.5)²) ÷ 1 = 6.25 − 2.25 = **4** (the true value 2x = 4). |
| 8 | Change the tensors to **`float64`**, then check again at a point away from the minimum. |
| 9 | `f(x+h)` and `f(x)` become equal, or almost equal, in the computer. Their difference is mostly rounding noise, and dividing by a tiny h makes the noise huge. |
| 10 | Where the error is exactly **0** (`d = 0`): the corner. |
| 11 | 2 × 1,000,000 = **2,000,000** cost calculations. |
| 12 | **0**: pull = d × x ÷ n, so a row that is predicted exactly does not push w. |

## Final task (example answer)
1. At the best line, both true slopes are **zero**.
2. The formula and the numeric check then give two different tiny rounding noises. The relative error divides their difference by their size, noise by noise, so it can be about 1.
3. I would look at the **absolute** difference, which is tiny (far below 1e-6).
4. I would check at points **away** from the minimum, such as the starting point and a few random points.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
