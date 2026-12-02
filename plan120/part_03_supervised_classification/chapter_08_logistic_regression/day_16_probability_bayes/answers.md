# Day 16 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | Temperature is a number: **regression**. "Will it rain?" is yes or no: **classification**, best with a probability. |
| 2 | 0.3 + 0.4 − 0.2 = **0.5**. |
| 3 | Look only at the 12 with glasses: 5 / 12 = **0.417**. |
| 4 | P(E) = 0.90 × 0.10 + 0.05 × 0.90 = 0.135. Posterior = 0.09 / 0.135 = **0.667**. |
| 5 | The posterior **equals the prior**. The clue tells you nothing. |
| 6 | E[X] = 100 × 0.02 + 0 × 0.98 = **2**. |
| 7 | **Yes.** r = 0 only means no straight-line link. A curve, such as Y = X², can still help a lot. |
| 8 | C(5, 3) = 5! / (3! × 2!) = **10**. |
| 9 | Heads in 20 flips: **Binomial(20, p)**. Waiting time for a bus that comes at random at a steady rate: **Exponential**. |
| 10 | About **100 times** more, because the error shrinks like 1/√n. |
| 11 | **0.5** (the "from rainy" row of the table). |
| 12 | P(word \| spam) and P(word \| not spam). (The prior is needed once, not for each word.) |
| 13 | It is a clue only about the **owner of this mailbox**. For another person it carries no such meaning, and it can mislead the filter. |

## Final task (the factory)

**1. Broken part:**
```text
P(broken) = 0.60 × 0.02 + 0.40 × 0.05 = 0.012 + 0.020 = 0.032
P(B | broken) = 0.020 / 0.032 = 0.625
```

**2. Good part:** here the likelihoods are 0.98 for A and 0.95 for B.
```text
P(good) = 0.60 × 0.98 + 0.40 × 0.95 = 0.588 + 0.380 = 0.968
P(B | good) = 0.380 / 0.968 = 0.393
```

**3. Table of 10,000 parts:**

| | broken | good | total |
|---|---|---|---|
| machine A | 120 | 5,880 | 6,000 |
| machine B | 200 | 3,800 | 4,000 |
| total | 320 | 9,680 | 10,000 |

200 / 320 = 0.625 and 3,800 / 9,680 = 0.393. A broken part moves the belief in B **up** from 0.40. A good part
moves it only a **little** down, because both machines make mostly good parts.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
