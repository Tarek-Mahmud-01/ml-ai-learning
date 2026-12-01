# Day 15 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | The data is prepared in one way for training and in a **different** way in real use, so the model gets inputs it did not learn from. |
| 2 | (20 − 20) ÷ 7.071 = **0**. |
| 3 | If copies stay, one copy can go to training and the other to validation or test. The model has then already seen that row. |
| 4 | From the **training** rows used to fit the pipeline. It is stored inside the fitted pipeline. |
| 5 | **All steps that learn from data**: imputing, encoding, scaling, feature selection and the model. |
| 6 | No validation row happened to cause a wild prediction. CV scores every training row once, so it met the bad rows. |
| 7 | So that every fold fits its own cleaning, scaling and powers from its own training part. Then the scoring part cannot leak in. |
| 8 | Largest MAE in dollars: **above 10,000** (1,298.5). Largest percent error: **up to 1,000** (9.3%). |
| 9 | **No.** A small difference is normal. Changing the model now would turn the test set into a validation set. |
| 10 | **carat.** It is the most important input. A filled-in median carat can give a very wrong price without any error. |
| 11 | Loading takes time and reads a file. Doing it for every request is slow. Loading once also means every request uses the same model. |
| 12 | We chose V3 before looking. Scoring V4 on test too, and then picking the better one, would use the test set to choose. |

## Final task (example answer)
1. The model predicts the price of a diamond in US dollars from its size and quality. It was tested once on 1,200 diamonds from the same sample that it never used.
2. Its typical error is about 7% (RMSE about 689 dollars). Always guessing the mean price gives an RMSE of 3,994 dollars.
3. On the validation rows, it was weakest for the rare lowest clarity grade, I1 (median error 16.2%, only 15 rows).
4. New input can be silently guessed: an empty carat or an unknown cut still gives a price.
5. Before real use I would check that new diamonds look like the training data and that prices are still current. I would reject rows with missing key values, and add monitoring and access control.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
