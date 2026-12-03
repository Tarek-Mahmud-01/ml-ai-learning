# Day 29 — Bagging, Random Forest and Extra Trees

[← Chapter 15](../README.md)

**Question of the day:** one tree is unstable. What happens when many trees, each a little different, vote?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (breast cancer and spam) |
| 3 | [practice.py](practice.py) | write 7 functions: the variance of an average, bootstrap, voting, the OOB score, permutation importance, and the random cut of an Extra Tree |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 27 and Day 28 (one tree, its splits, overfitting and pruning). **After this day:** Day 30 (AdaBoost) trains trees one after another instead of in parallel.

Pictures are in `plots/`. Make them again with `make_plots.py` (about 30 seconds).
The spam data split, the tree of Day 28 (with random columns) and the forest from scratch are in `forest_tools.py`. Read it once.
`time_models.py` measures the fit time of a random forest and of Extra Trees on your computer (the numbers change on every run, so they are not in the lesson).

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_15_bagging_random_forest/day_29_bagging_random_forest_extra_trees -k test_oob_accuracy
```

The lesson takes about three minutes to run: the forest from scratch, the grid search and the forests with 1,000 trees are slow.

## Datasets
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. **The test rows are not used** today.

| Data | Source and licence |
|---|---|
| `datasets/spambase.csv` | **Spambase**: M. Hopkins, E. Reeber, G. Forman and J. Suermondt (1999), UCI Machine Learning Repository, [doi.org/10.24432/C53G6X](https://doi.org/10.24432/C53G6X). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/94/spambase): **CC BY 4.0**. 4,601 e-mails, 57 numbers each (no e-mail text). It is the same file as on Days 26 and 28 (made from OpenML dataset 44: only the file format and the column names changed, the values are not edited). It has 391 exact duplicate rows, removed by `spam_split` before the split. After that: 2,947 training rows, 631 validation rows and 632 test rows |
| breast cancer | **Breast Cancer Wisconsin (Diagnostic)**, built into scikit-learn (`load_breast_cancer`). UCI licence: **CC BY 4.0**. Used in `dataset_practice.md`. Not copied into the book. In scikit-learn 0 means malignant, so `cancer_split` turns the labels around: **1 = malignant** |
| the five rows A to E (section 3), the column 1, 2, 3, 4, 10 (section 9), and the correlated random numbers of section 2 | **made up for practice** (written inside the lesson), with fixed random seeds |
| `random_number` and `random_yes_no` columns of section 8 | **noise made by us**, with fixed random seeds |
