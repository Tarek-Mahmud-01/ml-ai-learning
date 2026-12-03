# Day 30 — AdaBoost

[← Chapter 16](../README.md)

**Question of the day:** can many weak models become a strong one, if each new model pays more attention to the rows that the last ones got wrong?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (breast cancer and spam) |
| 3 | [practice.py](practice.py) | write 7 functions: the vote, the weighted error, the weight update, the best stump, AdaBoost, its prediction, and the training-error bound |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 27 and Day 28 (the decision tree and the stump) and Day 29 (bagging, the other way to combine trees). **After this day:** Day 31 (gradient boosting) fits each new tree to the **errors** of the model so far, and not to re-weighted rows.

Pictures are in `plots/`. Make them again with `make_plots.py` (about 10 seconds).
The AdaBoost code of the lesson and the data split are in `boost_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_16_boosting/day_30_adaboost -k test_best_stump
```

The lesson takes about two minutes to run (the grids of sections 6 to 8 fit many models).

## Datasets
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. **The test rows are not used** today.

| Data | Source and licence |
|---|---|
| `datasets/spambase.csv` | **Spambase**: M. Hopkins, E. Reeber, G. Forman and J. Suermondt (1999), UCI Machine Learning Repository, [doi.org/10.24432/C53G6X](https://doi.org/10.24432/C53G6X). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/94/spambase): **CC BY 4.0**. 4,601 e-mails, 57 numbers each (no e-mail text). It is the same file as on Days 26, 28 and 29 (made from OpenML dataset 44: only the file format and the column names changed, the values are not edited). It has 391 exact duplicate rows, removed by `spam_split` before the split. After that: 2,947 training rows, 631 validation rows and 632 test rows |
| breast cancer | **Breast Cancer Wisconsin (Diagnostic)**, built into scikit-learn (`load_breast_cancer`). UCI licence: **CC BY 4.0**. Used in section 5 and in `dataset_practice.md`. Not copied into the book. In scikit-learn 0 means malignant, so `cancer_split` turns the labels around: **1 = malignant** |
| the ten points of sections 2 to 4 and the eight points of lesson 1 | **made up for practice** (written inside the files) |
| flipped labels in section 6 and in lesson 4 | **noise made by us**, with a fixed random seed |
