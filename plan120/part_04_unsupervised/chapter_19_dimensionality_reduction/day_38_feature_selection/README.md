# Day 38 — Feature selection or feature extraction? Choosing the columns

[← Chapter page](../README.md)

**Question of the day:** a table has too many columns. Which ones does the model need, and should we keep some of them (selection) or build new ones (extraction)?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (digits, wine, diabetes) |
| 3 | [practice.py](practice.py) | write 7 functions: variance filter, mutual information, chi-square, VIF, forward selection, stability, the 1% rule |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 8 (VIF), Day 14 (L1 / Lasso), Day 20 (AUC), Day 21 (leakage) and Day 37 (PCA and LDA, the extraction side). **After this day:** Day 39 uses these ideas in the anomaly detector.

Pictures are in `plots/`. Make them again with `make_plots.py` (about 20 seconds).
The data tables, the Day 1 split, the four selectors of section 9 and the VIF recipe are in `select_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_04_unsupervised/chapter_19_dimensionality_reduction/day_38_feature_selection -k test_variance_filter
```

## Datasets
No data file is copied into this book: every dataset is loaded from scikit-learn when the code runs, so there is no `datasets/` folder.
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. For the breast cancer data that is 398 training, 85 validation and 86 test rows. **The test rows are not used today**: every choice uses the training rows (with cross-validation) and the validation rows, and the one final check is on the validation rows.

| Data | One row is... | Source and licence |
|---|---|---|
| breast cancer (`load_breast_cancer`) | one tumour sample, 30 numbers measured from an image of the cell nuclei. 569 rows, 212 malignant. In scikit-learn, target 0 = malignant and 1 = benign (checked by code in the lesson); we use malignant = 1 | **Breast Cancer Wisconsin (Diagnostic)**: W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository, [doi.org/10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic): **CC BY 4.0**. Loaded through scikit-learn, not copied |
| 42 extra columns (`select_tools.py`) | 40 columns of random noise, one column that is always 1 and one column that is 1 in 3 rows, added to the 30 real columns | **made up by us** with NumPy (fixed seeds), so that we know which columns are useless. No licence problem |
| digits (`load_digits`), `dataset_practice.md` | one 8 × 8 image of a handwritten digit, 64 numbers from 0 to 16. 1,797 rows | **Optical Recognition of Handwritten Digits**: E. Alpaydin and C. Kaynak, UCI, [doi.org/10.24432/C50P49](https://doi.org/10.24432/C50P49). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits): **CC BY 4.0**. Loaded through scikit-learn, not copied |
| wine (`load_wine`), `dataset_practice.md` | one wine, 13 chemical measurements. 178 rows, 3 grape varieties | **Wine**: S. Aeberhard and M. Forina, UCI, [doi.org/10.24432/C5PC7J](https://doi.org/10.24432/C5PC7J). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/109/wine): **CC BY 4.0**. Loaded through scikit-learn, not copied |
| diabetes (`load_diabetes`), `dataset_practice.md` | one patient, 10 columns, the target is a disease-progress number. 442 rows (the same data as Days 1 to 15) | B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least Angle Regression" (2004), through scikit-learn. We found no licence statement for it, so it is only loaded at run time, never copied |
| the 6 rows of section 5, the tables of sections 4 and 6, the 60 × 500 noise table of section 10 | — | **made up** for hand calculation and to teach an idea (a simulation) |

The licence sentence on each UCI page reads: "This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license." (read on 2 December 2026).
