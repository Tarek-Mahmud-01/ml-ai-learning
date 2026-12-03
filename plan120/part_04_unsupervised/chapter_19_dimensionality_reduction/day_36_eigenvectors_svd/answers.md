# Day 36 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | `λ² − 5λ + 6 = 0`, so `(λ − 2)(λ − 3) = 0`: the eigenvalues are **2 and 3**. |
| 2 | The diagonal holds the variances, which are **1** (the columns are standardised). The number outside the diagonal is the covariance of the two standardised columns, which is their **Pearson r**. So `C = [[1, r], [r, 1]]`. |
| 3 | 1.869 ÷ 2 = **0.934**, so about 93% of the variance is along that direction. |
| 4 | **Zero** (up to rounding): that is what subtracting the mean does. |
| 5 | `‖A‖² = 6.708² + 2.236² = 45 + 5 = 50`, so `‖A‖ = √50 = 7.07`. Check with the entries: 9 + 0 + 16 + 25 = 50. |
| 6 | `λ = σ² ÷ (n − 1)`: for 10, `100 ÷ 100 = 1`. For 2, `4 ÷ 100 = 0.04`. The variances along the two directions are **1 and 0.04**. |
| 7 | Rank 5 stores `5 × (100 + 200 + 1) = 1,505` numbers. The picture has `100 × 200 = 20,000` numbers. |
| 8 | **k = 30**: its relative error is 0.0982, below 0.10. At k = 20 the error is 0.1255, which is too large. |
| 9 | **One layer.** A flat picture has the same number in every pixel, so it is a rank-1 matrix (a column of ones times a row of ones, times the colour). |

## Practice by topic (dataset_practice.md)
The numbers are in the "Check after you try" boxes.

## Final task (example answer)
1. The 95% rule gives **k = 5** layers, and the relative error of that picture is **0.22**.
2. The error is the square root of the energy that is left out: `√(1 − 0.9512) = 0.22`. So 95% of the energy means a 22% error, and the picture is blurred. For a 5% error we would need 99.75% of the energy.
3. I would choose **k = 30** (99% of the energy, a relative error of 0.098, about 8 grey levels of mistake per pixel). It stores **11.7%** of the numbers. If the designer needs less space, k = 20 (0.1255 error, 7.8% of the numbers) is the next step.
4. I would look at where the errors sit (the petal edges, which hold most of the error), clip the numbers to 0 to 255, and check the picture with my own eyes at the size where it will be shown. Real image formats such as JPEG use other methods that are cheaper to compute.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
