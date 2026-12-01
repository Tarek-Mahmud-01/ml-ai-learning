# Day 13 — Overfitting, underfitting and bias–variance

[← Chapter 6](../README.md)

**Question of the day:** is my model too simple or too flexible, and what should I do next?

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
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_06_measuring_models/day_13_bias_variance -k test_bias_variance
```

## Datasets
| Data | Source |
|---|---|
| `datasets/mpg.csv` | Auto MPG, from the seaborn example data (`mwaskom/seaborn-data` on GitHub). The data is originally from the UCI Machine Learning Repository (StatLib). 398 rows. |
| diabetes | built into scikit-learn |
| wave `y = sin(2.5x + 1) + noise` | **made for practice** in the code, so that the true curve and the noise are known |
