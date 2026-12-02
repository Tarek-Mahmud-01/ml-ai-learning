# Day 23 — K-Nearest Neighbours and distance metrics

[← Chapter 10](../README.md)

**Question of the day:** if a model learns no formula, how can it still answer? (It finds the most similar old rows. So what does "similar" mean?)

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check |
| 3 | [practice.py](practice.py) | write 8 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 11 (scaling), Day 13 (bias and variance), Day 20 (classification metrics) and Day 22 (thresholds).

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_10_knn/day_23_knn_distances -k test_minkowski
```

## Datasets
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. **The test rows are not used** today. No data file is copied into this book: every dataset is loaded from scikit-learn when the code runs, so there is no `datasets/` folder.

| Data | One row is... | Source and licence |
|---|---|---|
| breast cancer (`load_breast_cancer`) | one tumour sample, 30 numbers measured from an image of the cell nuclei. 569 rows, 212 malignant. In scikit-learn, target 0 = malignant and 1 = benign | **Breast Cancer Wisconsin (Diagnostic)**: W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI Machine Learning Repository ([dataset page](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)). Licence on that page: **CC BY 4.0**. Loaded through scikit-learn, not copied |
| digits (`load_digits`) | one 8 × 8 image of a handwritten digit. 1,797 rows, 10 classes | **Optical Recognition of Handwritten Digits**: E. Alpaydin and C. Kaynak, UCI Machine Learning Repository ([dataset page](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)). Licence on that page: **CC BY 4.0**. scikit-learn ships a copy of its test part. Loaded through scikit-learn, not copied |
| diabetes (`load_diabetes`) | one patient, 10 columns, the target is a disease-progress number. 442 rows (the same data as Days 1 to 15) | B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least Angle Regression" (2004), through scikit-learn. We found no licence statement for it, so it is only loaded at run time, not copied |
| random points, two overlapping clouds, tiny tables | — | **made up** with NumPy for practice (a simulation, or a hand calculation inside the lesson) |

Class counts for the split (from the lesson): 398 training rows (152 malignant), 85 validation rows (29 malignant), 86 test rows (not used).
