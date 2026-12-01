# Day 6 — Gradient descent for linear regression

[← Chapter page](../README.md)

**Question of the day:** how can a computer walk down the cost bowl, one step at a time, without falling off?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time (take two sittings if you need them) |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check |
| 3 | [practice.py](practice.py) | write 7 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py`.
Some code blocks run hundreds of thousands of small steps, so they can take a little while.
The code uses **PyTorch** to check the results. It is already installed.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_04_linear_regression/day_06_gradient_descent -k test_gradient_step
```

## Datasets
| Data | One row is... | Source |
|---|---|---|
| diabetes | one patient | built into scikit-learn (`load_diabetes`); Efron, Hastie, Johnstone and Tibshirani, "Least Angle Regression", 2004 |
| `datasets/tips.csv` | one restaurant bill | seaborn example data |
| `datasets/penguins.csv` | one penguin | Palmer Penguins |
| `datasets/mpg.csv` | one car | seaborn example data |
| 10 delivery orders, 3 tiny rows, and simple curves | one example | **made up** for hand calculation and simulation (written inside the lesson) |

The diabetes data uses the **Day 1 split** (seed 42). The 67 test rows are **not used** today.
