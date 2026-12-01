# Day 14 — Regularization and polynomial features

[← Chapter 7](../README.md)

**Question of the day:** can a penalty keep a flexible model calm, and when does it really help?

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

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_07_regularization/day_14_regularization_polynomial -k test_ridge
```

## Datasets
| Data | Source |
|---|---|
| diabetes | built into scikit-learn (`load_diabetes(scaled=False)`), the Day 1 split |
| `datasets/taxis.csv` | seaborn example data (`mwaskom/seaborn-data` on GitHub): 6,433 New York taxi trips, almost all from March 2019 |
| `datasets/mpg.csv` | Auto MPG, from the seaborn example data; originally the UCI Machine Learning Repository (StatLib) |
| tiny data `x = −1, −1, 1, 1` | **made for practice** (hand calculations) |
