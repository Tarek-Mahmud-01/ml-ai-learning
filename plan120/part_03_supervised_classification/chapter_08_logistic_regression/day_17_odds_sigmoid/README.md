# Day 17 — Logistic regression I: odds, log-odds and the sigmoid

[← Chapter page](../README.md)

**Question of the day:** how can a line give a probability that stays between 0 and 1?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check; answer the final task |
| 3 | [practice.py](practice.py) | write 8 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_17_odds_sigmoid -k test_odds
```

## Datasets
| Data | One row is... | Source and licence |
|---|---|---|
| Breast Cancer Wisconsin (Diagnostic), built into scikit-learn (`load_breast_cancer`) | one lump: 30 numbers from an image of cells, and a diagnosis | W. N. Street, W. H. Wolberg and O. L. Mangasarian (1993), UCI Machine Learning Repository, [doi.org/10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). Licence on the [UCI dataset page](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic): **CC BY 4.0**. No file is copied into the book: the code loads it from scikit-learn. |
| six tiny points, the weights (1.0, 0.2, −19) and the odds table | one example | **made up** for hand calculation (written inside the lesson) |

569 rows, 30 features. In scikit-learn the target **0 means malignant** and **1 means benign**. The code flips it,
so that **1 = malignant**, the positive class. We use only two features: `mean radius` and `mean texture`.

We use the **Day 1 split** (seed 42): 398 training, 85 validation and 86 test rows. **The test rows are not used**
today. This is a learning exercise, not a medical tool.
