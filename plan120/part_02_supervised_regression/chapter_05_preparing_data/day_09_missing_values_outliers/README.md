# Day 9 — Missing values and outliers

[← Part 2](../README.md)

**Question of the day:** what do we do with **empty** values and **extreme** values, and how do we know it helped?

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

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_05_preparing_data/day_09_missing_values_outliers -k test_learn_fill_value
```

## Datasets
| File | Source |
|---|---|
| `datasets/ames_houses.csv` | OpenML dataset `house_prices` (id 42165, version 1): 1,460 house sales in Ames, Iowa. OpenML links the Kaggle competition "House Prices: Advanced Regression Techniques" as the original source. OpenML lists no licence (`NA`). This file keeps 19 of the 81 columns |
| `datasets/titanic.csv` | seaborn example data (a copy of the Day 2 file) |

**`ames_houses.csv` is not in the online repository.** Its source lists no licence, so the book does not publish it.
The file is only on the computer where this day was written. In a fresh copy of the repository, the code and tests
that read it will not run. It should be replaced by a dataset that may be shared.

**Split for the house data:** `np.random.default_rng(42).permutation(1460)`: the first 1,022 rows are training, the next 219 validation, the last 219 test. The test rows are not used today.

**Reading the house file:** use `pd.read_csv(..., keep_default_na=False, na_values=[""])`. With default settings, pandas treats the real answer `None` in `MasVnrType` as missing.
