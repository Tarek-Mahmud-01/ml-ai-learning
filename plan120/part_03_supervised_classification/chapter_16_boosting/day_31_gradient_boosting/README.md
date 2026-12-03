# Day 31 — Gradient boosting: each tree fixes the mistakes of the last

[← Chapter 16](../README.md)

**Question of the day:** if every new tree is trained on the mistakes of the model so far, why is that "gradient" descent, and how many trees are too many?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (made-up students, a simulated table, diabetes, spam, breast cancer) |
| 3 | [practice.py](practice.py) | write 6 pieces: the negative gradient, the start value, a stump, a boosting class, early stopping and a Newton leaf |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 5 (derivatives), Day 6 (gradient descent), Day 18 (log loss), Day 26 (cross-validation) and Days 27 to 30 (trees, forests, AdaBoost). Days 29 and 30 are named in one sentence each: you do not need them to follow today.

Pictures are in `plots/`. Make them again with `make_plots.py` (it takes about a minute).
The data split and the boosting code from scratch are in `boost_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_16_boosting/day_31_gradient_boosting -k test_negative_gradient
```

## Datasets
We use the **Day 1 split** (seed 42): the first 70% of a random order for training, the next 15% for validation, the rest for test. **The test rows are not used today.**

| Data | Source and licence |
|---|---|
| diabetes (442 patients, 10 columns) | built into scikit-learn (`load_diabetes`); Efron, Hastie, Johnstone and Tibshirani, "Least Angle Regression", *Annals of Statistics*, 2004. Not copied into the book. 309 training, 66 validation, 67 test rows |
| `datasets/spambase.csv` | **Spambase**: M. Hopkins, E. Reeber, G. Forman and J. Suermondt (1999), UCI Machine Learning Repository, [doi.org/10.24432/C53G6X](https://doi.org/10.24432/C53G6X). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/94/spambase): **CC BY 4.0** (checked on 2 December 2026). 4,601 e-mails, 57 numbers each (no e-mail text). It is the same file as on Days 26 and 28. It has 391 exact duplicate rows, removed by `spam_split` before the split: 2,947 training and 631 validation rows |
| breast cancer | **Breast Cancer Wisconsin (Diagnostic)**, built into scikit-learn (`load_breast_cancer`). UCI licence: **CC BY 4.0**. Not copied into the book. Used in `dataset_practice.md` |
| the six students (hours and score) | **made up for practice** |
| the noisy sine curve (60 points) | **made for practice**: a sine curve plus random noise, fixed seed |
| `make_friedman1` (700 training + 150 validation rows) | a **simulation** in scikit-learn (Friedman, 1991). The formula is known. Used in `dataset_practice.md` |
| 10 wrong targets in `dataset_practice.md` | **noise made by us**, with a fixed seed |

The spambase CSV was made from the ARFF file of OpenML dataset 44. Only the file format and the column names changed (for example `char_freq_%21` became `char_freq_exclamation`, and `class` became `spam`). The values were not edited.
