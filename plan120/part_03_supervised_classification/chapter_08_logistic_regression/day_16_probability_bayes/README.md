# Day 16 — Probability, Bayes and distributions

[← Chapter page](../README.md)

**Question of the day:** how do we change what we believe when we see new evidence?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time (take two or three sittings) |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check; solve the final task on paper |
| 3 | [practice.py](practice.py) | write 8 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_16_probability_bayes -k test_bayes
```

## Datasets
| Data | One row is... | Source and licence |
|---|---|---|
| `datasets/spambase.csv` | one email, as word and character counts (no email text); `class` 1 = spam | **Spambase**: M. Hopkins, E. Reeber, G. Forman and J. Suermondt (1999), UCI Machine Learning Repository, [doi.org/10.24432/C53G6X](https://doi.org/10.24432/C53G6X). Licence on the [UCI dataset page](https://archive.ics.uci.edu/dataset/94/spambase): **CC BY 4.0** |
| illness test, die, weather chain, mail costs, factory | one example | **made up** for hand calculation (written inside the lesson) |
| coins, dice, Normal samples, random points | one random draw | **simulated** in the code, with a fixed seed |

The CSV was made from the ARFF file of OpenML dataset 44 (`spambase`, version 1), whose licence field says
"Public". The only change is the file format: the values were not edited. The column names such as
`char_freq_%21` are the original ones (`%21` is the code for `!`).

4,601 rows, 57 features and the class. We use the **Day 1 split** (seed 42): 3,220 training, 690 validation and
691 test rows. **The test rows are not used** today.
