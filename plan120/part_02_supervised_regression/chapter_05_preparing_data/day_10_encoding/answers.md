# Day 10 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | **3**: red, blue, green. |
| 2 | **Hill (0) and Park (2).** The model sees a distance of 2, although this means nothing. |
| 3 | Alphabetical: **Large, Medium, Small** get 0, 1, 2. The big size gets the smallest code. |
| 4 | **11** (12 − 1). |
| 5 | 6 = 4 + 2, so **1 1 0**. Both areas get **20 / 100 = 0.2**. |
| 6 | (10 + 30 + 2 × 50) / (2 + 2) = 140 / 4 = **35**. |
| 7 | **No.** Its code comes only from the other folds. That category is missing there, so it gets their average. |
| 8 | 10,000 × 16 = **160,000** numbers. |
| 9 | The Medicare payment is measured on the **same stays** as the target. We would not know it before we know the total payment. |
| 10 | A hospital's raw average also shows **which treatments** its rows have. That mix repeats what `drg_code` already says. |
| 11 | A new hospital has no training rows, so its code is 0. The model knows nothing special about it. |
| 12 | T-shirt size: **ordinal** with your order (also try one-hot). Colour: **one-hot**. |
| 13 | It does not remember the training columns. New data can give different or missing columns. |

## Final task A — the drill (a good first choice)

| # | Encoder | Reason |
|---|---|---|
| 1 | ordinal, order S < M < L < XL (compare with one-hot) | there is a real order |
| 2 | one-hot | nominal with few categories |
| 3 | label encoding of y | it is the target |
| 4 | compare: group rare ones + sparse one-hot, or out-of-fold target encoding; also try facts such as region | high cardinality |
| 5 | ordinal | real order, and a tree only needs the order |
| 6 | one-hot (then scale the other features, Day 11) | KNN would read integer codes as distance |
| 7 | embedding | huge cardinality, much data, a neural network |
| 8 | group rare countries, then one-hot; or out-of-fold target encoding | many rare categories |
| 9 | one 0/1 column | only two values |
| 10 | one-hot (or sine and cosine for the cycle) | December and January are neighbours, so 1 to 12 is misleading |

Other answers can be right too, if you can give a reason and you compare on validation data.

**About row 10:** *sine and cosine* encoding turns a month into two numbers on a circle, so that month 12 is next to month 1. You will use date parts on Day 14.

## Final task B (example answer)
1. On the hospital data, plain smoothed target encoding scored **0.180**, while one-hot scored **0.108** (0.095 after tuning).
2. A hospital's average payment also reflected **which treatments** it had in the sample, which the model already knew.
3. The main risk is **leakage**, because a row's own target can enter its code.
4. I would compare a few encoders with the same model on validation data, with out-of-fold encoding whenever I use the target.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
