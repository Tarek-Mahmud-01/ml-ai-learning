# Day 5 — Cost function and derivatives

[← Chapter page](../README.md)

**Question of the day:** how do we score a line, and which way must we change it to make the score better?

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
The code uses **PyTorch** to check the gradients. It is already installed.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_04_linear_regression/day_05_cost_and_derivatives -k test_gradients
```

## Datasets
| Data | One row is... | Source |
|---|---|---|
| diabetes | one patient | built into scikit-learn (`load_diabetes`); Efron, Hastie, Johnstone and Tibshirani, "Least Angle Regression", 2004 |
| `datasets/tips.csv` | one restaurant bill | seaborn example data |
| `datasets/penguins.csv` | one penguin | Palmer Penguins |
| `datasets/mpg.csv` | one car | seaborn example data |
| 10 delivery orders and 3 tiny rows | one example | **made up** for hand calculation (written inside the lesson) |

The diabetes data uses the **Day 1 split** (seed 42). The 67 test rows are **not used** today.
