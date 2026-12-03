# Day 21 — Imbalanced data and data leakage

[← Chapter 9](../README.md)

**Question of the day:** when 98% of the rows are "normal", accuracy lies. How do we find the rare rows, and how do we make sure that our score is not inflated by leakage?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check |
| 3 | [practice.py](practice.py) | write 7 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 20 (precision, recall, PR-AUC) and Day 18 (log loss). **After this day:** Day 22 turns the cost of each mistake into a threshold.

Pictures are in `plots/`. Make them again with `make_plots.py` (a few seconds).
The shared code (the tables, the Day 1 split, the improve ladder) is in `fraud_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_21_imbalance_leakage -k test_smote
```

The lesson takes about a minute to run: the ladder of section 6 fits many models.

## Other files
| File | What it is |
|---|---|
| `fraud_tools.py` | loads the three tables, makes the Day 1 split, the `on_a_segment` test of SMOTE, and the `ladder` of section 6 |
| `make_payments_data.py` | makes `datasets/payments_sim.csv` again (same file every time) |
| `make_plots.py` | makes the two pictures |

## Datasets
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. **The test rows are not used** today.

| Data | One row is... | Source and licence |
|---|---|---|
| `datasets/payments_sim.csv` | one card payment: `amount`, `hour`, `distance_km`, `payments_last_hour`, `foreign`, `online`, `card_age_days`, and `fraud` (1 = fraud). 30,000 rows, exactly 600 fraud (2%) | **Made up by us, not real payments.** `make_payments_data.py` draws every row with a random number generator (seed 7): first the label, then each column from a different distribution for fraud and for normal payments. The two groups overlap a lot on purpose. It has no licence problem: no real person or card is in it |
| `datasets/churn.csv` | one phone customer of an Iranian telecom company. 3,150 rows, 495 churned. `churn` 1 = the customer left | **Iranian Churn Dataset**, UCI Machine Learning Repository, [doi.org/10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). Licence on the [UCI dataset page](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset): **CC BY 4.0**. The same file as on Days 20 and 22 (only the column names were changed there; the values are not edited). 300 rows are exact copies of another row ("twins", section 8): Day 20 checked that they do not explain its scores, and we keep them |
| `datasets/spambase.csv` | one e-mail, as 57 word and character numbers (no e-mail text). `spam` 1 = spam | **Spambase**: M. Hopkins, E. Reeber, G. Forman and J. Suermondt (1999), UCI Machine Learning Repository, [doi.org/10.24432/C53G6X](https://doi.org/10.24432/C53G6X). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/94/spambase): **CC BY 4.0**. The same file as on Day 26. It is used only in `dataset_practice.md`, after the 391 exact duplicate rows are removed and most spam rows are thinned at random (fixed seed) to make the table rare. **This thinning is made for practice** |
| the 5 made-up fraud points, 1,000 payments, 8 scores, the notebook of section 8.4, the pure-noise table of section 8.2 | — | **made up** for hand calculation or to teach an idea (written inside the lesson) |

`datasets/payments_sim.csv` is 0.8 MB. The fraud rate (2%) is fixed by the generator. The lesson does not print any summary of the test rows.
