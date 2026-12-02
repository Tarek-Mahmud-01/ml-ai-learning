# Day 20 — Classification metrics

[← Chapter 9](../README.md)

**Question of the day:** the model gives a probability. How do you judge it when one kind of mistake costs much more than the other?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check |
| 3 | [practice.py](practice.py) | write 6 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 18 (log loss and training) and Day 19 (probabilities for many classes).

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_20_classification_metrics -k test_roc_points
```

## Datasets
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. **The test rows are not used** today.

| Data | One row is... | Source and licence |
|---|---|---|
| `datasets/spambase.csv` | one email, as 57 word and character counts (no email text); `class` 1 = spam. 4,601 rows, 1,813 spam | **Spambase**: M. Hopkins, E. Reeber, G. Forman and J. Suermondt (1999), UCI Machine Learning Repository, [doi.org/10.24432/C53G6X](https://doi.org/10.24432/C53G6X). Licence on the [UCI dataset page](https://archive.ics.uci.edu/dataset/94/spambase): **CC BY 4.0** |
| `datasets/churn.csv` | one phone customer of an Iranian telecom company. 3,150 rows, 495 churned. `churn` 1 = the customer left | **Iranian Churn Dataset**, UCI Machine Learning Repository, [doi.org/10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). Licence on the [UCI dataset page](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset): **CC BY 4.0** |
| a 2×2 table, 8 scores, a 3-class table, fraud costs | — | **made up** for hand calculation (written inside the lesson) |

**Spambase.** The same file as on Day 16 (made from OpenML dataset 44, licence field "Public"; only the file format changed). The column names such as `char_freq_%21` are the original ones.

**Churn.** The only change to the UCI file `Customer Churn.csv` is the column names: lower case, spaces replaced by `_`, `Call  Failure` to `call_failures` and `Complains` to `complaints`. The values are not edited. The UCI page says that all columns except `churn` are summed over the first 9 months, and `churn` is the state of the customer at the end of 12 months. Meaning of the columns (from the UCI page):

| Column | Meaning |
|---|---|
| `call_failures`, `seconds_of_use`, `frequency_of_use`, `frequency_of_sms`, `distinct_called_numbers` | failed calls, seconds of calls, number of calls, number of text messages, number of distinct numbers called |
| `complaints` | 1 = the customer complained |
| `subscription_length` | months of subscription |
| `charge_amount` | ordinal, 0 (lowest) to 9 (highest). The file also has the value 10 in 7 rows |
| `age_group`, `age` | age group 1 (younger) to 5 (older), and the age |
| `tariff_plan` | 1 = pay as you go, 2 = contract |
| `status` | 1 = active, 2 = non-active |
| `customer_value` | a calculated value of the customer (the UCI page gives no scale) |

300 of the 3,150 rows are exact copies of another row (all 14 columns). We keep them, because we cannot know if they are the same customer. [Dataset practice](dataset_practice.md), lesson 8, checks that they do not explain the scores.
