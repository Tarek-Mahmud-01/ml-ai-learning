# Day 7 — Vectors, matrices and the normal equation

[← Part 2](../README.md)

**Question of the day:** how do we fit one model with **many features**?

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
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_04_linear_regression/day_07_matrices_normal_equation -k test_dot
```

## Datasets
| Data | Source |
|---|---|
| diabetes (442 patients) | built into scikit-learn; from Efron, Hastie, Johnstone and Tibshirani, "Least Angle Regression", 2004 |
| `datasets/penguins.csv` | Palmer Penguins (a copy of the Day 3 file) |

We use the Day 1 split of the diabetes data. The 67 test rows are not used today.
