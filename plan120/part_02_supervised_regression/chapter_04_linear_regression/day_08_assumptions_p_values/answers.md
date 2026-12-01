# Day 8 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | The **309 training patients**. The population is the wider group of similar patients that we want to say something about. |
| 2 | **No.** It only says the evidence against H₀ is weak. |
| 3 | The SE becomes about **half**, because it shrinks like 1/√n and √4 = 2. |
| 4 | **No.** The interval contains 0, so the two-sided p-value is **above** 0.05. |
| 5 | **No.** It says at least one feature (or a combination) helps. Some t-tests can still have large p-values. |
| 6 | t = 0.31 / 0.36 ≈ **0.86**. That is far below about 2, so **not** significant. |
| 7 | **E**, equal variance. |
| 8 | DW compares **neighbouring rows**. These rows have no meaningful order (the split shuffled them). So a value near 2 is expected and tells little. |
| 9 | **Independence.** Neighbouring days have similar errors. |
| 10 | By √4 = **2**. |
| 11 | **ANOVA** (three means). |
| 12 | The **prediction interval**: it is about one patient. Say clearly how wide it is. |
| 13 | **You cannot tell.** The two R² values are about different targets (y and log y). Compare errors in the original units on validation data. |

## Final task (example answer)
1. If smoking had no link with the tip (in this model) and the assumptions held, data at least this extreme would be quite common: about 68% of the time.
2. A large p-value shows weak evidence **against** "no effect". It is not evidence **for** it. A small real difference could be hidden in this sample.
3. I would look at the coefficient and its confidence interval: which sizes of effect are still possible? I would also check the assumptions.
4. This is observed data, not an experiment. Smokers and non-smokers can differ in many other ways, so even a small p-value would show an association, not a cause.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
