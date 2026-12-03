# Day 36 — Interview notes

[← Day page](README.md)

Cover the answer, say yours aloud, then compare.

**1. What is an eigenvector, in plain words?**
A direction that a matrix only stretches or flips, and does not turn. The matrix sends the vector v to λ v. The number λ is the eigenvalue: the stretch factor.

**2. How do you find the eigenvalues of a 2 × 2 matrix?**
Solve det(A − λI) = 0, which for a 2 × 2 matrix is λ² − trace·λ + determinant = 0. The eigenvalues add up to the trace and multiply to the determinant.

**3. What is special about a symmetric matrix such as a covariance matrix?**
Its eigenvalues are real, and its eigenvectors can be chosen at right angles. For a covariance matrix the eigenvalues are also not negative. I use `np.linalg.eigh` for it.

**4. What does the covariance matrix hold, and how do you compute it?**
The variance of each column on the diagonal and the covariance of each pair outside it. I centre each column, then compute Xcᵀ Xc ÷ (n − 1).

**5. What do the eigenvectors and eigenvalues of the covariance matrix mean?**
The eigenvectors are the directions of the spread, at right angles to each other. Each eigenvalue is the variance of the data along its eigenvector. The biggest one marks the direction of the largest spread, and the eigenvalues add up to the total variance.

**6. Why do you centre the data before PCA or SVD?**
The covariance describes the spread around the mean. If I do not centre, the first direction just points from the origin to the mean, so it shows where the data are and not what shape they have.

**7. Why do you also scale the columns?**
Columns with big numbers have a big variance and take over the first direction. On the penguins, the raw first direction held 99.99% of the variance and was just the body mass in grams. After standardising it was 69%.

**8. What is the SVD?**
Any matrix A can be written A = U S Vᵀ: a rotation, a stretch along the axes by the singular values, and another rotation. The singular values are sorted from large to small and say how important each direction is.

**9. How is the SVD related to PCA?**
For centred data X, the right singular vectors of X are the eigenvectors of the covariance matrix, and the eigenvalues are the squared singular values divided by n − 1. So PCA can be done with an SVD of the centred data, which is more exact because we never form XᵀX. scikit-learn's PCA does this.

**10. How does the SVD relate to eigenvalues?**
The squared singular values of A are the eigenvalues of AᵀA, and the right singular vectors are its eigenvectors. Eigenvalues need a square matrix; the SVD works for any shape.

**11. What is a low-rank approximation, and why is it the best?**
Keep the first k terms of the SVD: A_k = σ₁u₁v₁ᵀ + ... + σₖuₖvₖᵀ. By the Eckart–Young theorem it is the closest matrix of rank k to A, and its error is the square root of the sum of the squares of the singular values left out.

**12. How do you compress an image with SVD, and how many numbers do you store?**
Take the SVD of the grey picture and keep k columns of U, k rows of Vᵀ and k singular values: k × (m + n + 1) numbers instead of m × n. It only saves space if k is small enough.

**13. How do you choose k?**
By the error I can accept, and not only by a percentage of energy. The relative error is the square root of one minus the energy kept, so 95% of the energy is a 22% error on my flower picture, and 99% is about 10%. For PCA on centred and scaled data, I look at the share of variance explained (Day 37).

**14. What does a singular value of zero tell you?**
The matrix has fewer independent directions than columns: the rank is lower. A column that repeats the others gives a zero singular value and a covariance matrix that cannot be inverted, which is the collinearity problem of linear regression.

**15. Why can the signs of eigenvectors differ between two programs?**
If v is an eigenvector, so is −v. The sign is free, so I compare eigenvectors up to the sign (the absolute cosine is 1).

## Last-minute card
```text
A v = lambda v           lambda^2 - trace*lambda + det = 0   (2x2)       sum of eigenvalues = trace
C = Xc^T Xc / (n-1)      Xc = centred X            eigenvector of C = direction of spread, eigenvalue = variance along it
SVD: A = U S V^T         sigma^2 = eigenvalues of A^T A        for centred X:  lambda = sigma^2 / (n-1), eigenvectors = V
A_k = first k layers = best rank-k approximation        error^2 = sum of the left-out sigma^2 = 1 - energy kept (relative)
storage of rank k: k (m + n + 1) numbers      centre first, scale if the units differ      signs of eigenvectors are free
```
