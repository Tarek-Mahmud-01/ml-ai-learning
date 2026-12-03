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
| `datasets/automobile.csv` | UCI Machine Learning Repository, "Automobile" ([dataset 10](https://archive.ics.uci.edu/dataset/10/automobile)), also known as "1985 Auto Imports Database". Creator: Jeffrey C. Schlimmer (1987), from Ward's 1985 Automotive Yearbook and two insurance sources. **Licence: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))**, as stated on that page. 205 rows, 26 columns. The file is the original `imports-85.data` with a header row added and hyphens in the column names changed to underscores. Values are unchanged: a missing value is still written `?`, and the make "peugot" keeps the source's spelling |
| `datasets/titanic.csv` | seaborn example data (a copy of the Day 2 file) |

**Split for the car data:** drop the 4 cars with no price (201 rows are left), then `np.random.default_rng(42).permutation(201)`: the first 121 rows are training, the next 40 validation, the last 40 test. The test rows are not used today.

**Reading the car file:** use `pd.read_csv(..., na_values=["?"])`. The file writes every missing value as `?`, and pandas does not know that by default (lesson section 2).
