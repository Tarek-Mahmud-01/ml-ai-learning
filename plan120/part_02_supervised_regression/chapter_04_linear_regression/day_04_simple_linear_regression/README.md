# Day 4 — Simple linear regression: the line and the residual

[← Chapter page](../README.md)

**Question of the day:** can one straight line predict a number from one column?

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
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_04_linear_regression/day_04_simple_linear_regression -k test_residuals
```

## Datasets
| Data | One row is... | Source |
|---|---|---|
| diabetes | one patient | built into scikit-learn (`load_diabetes`); Efron, Hastie, Johnstone and Tibshirani, "Least Angle Regression", 2004 |
| `datasets/tips.csv` | one restaurant bill | seaborn example data |
| `datasets/mpg.csv` | one car | seaborn example data |
| `datasets/penguins.csv` | one penguin | Palmer Penguins |
| `datasets/anscombe.csv` | one point of four small sets | F. J. Anscombe, "Graphs in Statistical Analysis", 1973 |
| 10 delivery orders | one order | **made up** for hand calculation (they are written inside the lesson) |

The diabetes data uses the **Day 1 split** (seed 42): 309 training, 66 validation, 67 test rows.
The 67 test rows are **not used** today.
