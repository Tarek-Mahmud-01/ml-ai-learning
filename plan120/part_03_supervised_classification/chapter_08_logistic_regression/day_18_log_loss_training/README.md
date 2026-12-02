# Day 18 — Logistic regression II: likelihood, log loss and training from scratch

[← Chapter page](../README.md)

**Question of the day:** how does a computer find the best weights of a logistic regression?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time (take two sittings) |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check; solve the final task by hand |
| 3 | [practice.py](practice.py) | write 8 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py`. The file `logistic_tools.py` holds the two functions
of lesson section 7 (the teacher's version), so that later lesson blocks can import them.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_18_log_loss_training -k test_log_loss
```

## Datasets
| Data | One row is... | Source and licence |
|---|---|---|
| Breast Cancer Wisconsin (Diagnostic), built into scikit-learn (`load_breast_cancer`) | one lump: 30 numbers from an image of cells, and a diagnosis | W. N. Street, W. H. Wolberg and O. L. Mangasarian (1993), UCI Machine Learning Repository, [doi.org/10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). Licence on the [UCI dataset page](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic): **CC BY 4.0**. No file is copied into the book: the code loads it from scikit-learn. |
| coin flips, 4 and 3 tiny rows, the belief tables | one example | **made up** for hand calculation (written inside the lesson) |

569 rows, 30 features. In scikit-learn the target **0 means malignant** and **1 means benign**. The code flips it,
so that **1 = malignant**, the positive class. Today we use **all 30 features** (Day 17 used two of them).

We use the **Day 1 split** (seed 42): 398 training, 85 validation and 86 test rows. **The test rows are not used**
today. This is a learning exercise, not a medical tool.
