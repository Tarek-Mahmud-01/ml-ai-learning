# Day 17 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | The share of **benign** lumps, because in scikit-learn the target 1 means benign. (After our flip, `y.mean()` is the share of malignant lumps.) |
| 2 | At x = 5 the line gives 0.257 × 5 − 0.4 = **0.886**. Yes: a straight line keeps rising, so at x = 10 it gives 0.257 × 10 − 0.4 = 2.17, which is above 1. |
| 3 | Odds = 0.8 / 0.2 = **4**. "4 to 1 against" means odds of 1/4 = 0.25, so p = 0.25 / (1 + 0.25) = **0.2**. |
| 4 | The odds of 0.5 are 1, and ln 1 = **0**. For p = 0.2 the odds are 0.25, which is below 1, so the log-odds are **negative** (−1.386). |
| 5 | σ(−3) = 1 − σ(3) = 1 − 0.953 = **0.047**. |
| 6 | z = 1.0 × 10 + 0.2 × 15 − 19 = **−6**. p = σ(−6) = 0.0025, which is **below** 0.5: benign. |
| 7 | z = 20 + 4 − 19 = 5, which is above 0, so it is on the **malignant** side (p = σ(5) = 0.993). |
| 8 | e^(−0.7) = **0.497**. The odds are multiplied by about one half: they fall by about half. |
| 9 | `decision_function` gives the score **z**. `predict_proba` gives the probabilities **p**. |
| 10 | 56 of the 85 validation lumps are benign, so "always benign" is right 56 / 85 = **0.6588** of the time. The classes are not 50 / 50, so a model must beat this number. |
| 11 | **Below** 0.5. The dataset practice (lesson 8) shows it: at limit 0.2 the model misses 4 cancers instead of 7, but it has 14 false alarms instead of 1. |

## Final task (the manager)
1. With the other feature fixed, one more unit of texture multiplies the odds of malignant by **e^0.181 = 1.198**,
   and five more units multiply them by **1.198^5 = 2.47**.
2. For a step of one standard deviation, the odds are multiplied by **2.22** for texture (std 4.40) and by
   **47.56** for radius (std 3.49). Radius has the larger effect on the odds, but texture is **not** zero.
3. The size of a weight depends on the **unit** of its feature. A unit of radius and a unit of texture are not
   steps of the same size, so the weights are not on the same scale. Compare features with a common step (one
   standard deviation), and be careful when features are closely related.
4. The model shows a **link** in this data: lumps with a higher texture value are more often malignant. It does
   not show a cause. Other things that we did not measure may drive both.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
