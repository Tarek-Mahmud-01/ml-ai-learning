# Day 25 — Support vector machines (SVC) and support vector regression (SVR)

[← Chapter 12](../README.md)

**Question of the day:** which line leaves the **widest empty street** between two classes, and how can a kernel bend it?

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

**Before this day:** Day 6 (gradient descent), Day 11 (scaling), Day 13 (bias and variance), Day 18 (log loss) and Day 23 (distances and scaling for KNN).

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_12_svm/day_25_svm_svr -k test_margin
```

## Datasets
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. **The test rows are not used** today. No data file is copied into this book, so there is no `datasets/` folder: every table is made by NumPy or scikit-learn when the code runs.

| Data | One row is... | Source and licence |
|---|---|---|
| breast cancer (`load_breast_cancer`) | one tumour sample, 30 numbers. In scikit-learn, target 0 = malignant (the positive class here) and 1 = benign. 569 rows | **Breast Cancer Wisconsin (Diagnostic)**: W. Wolberg, O. Mangasarian, N. Street, W. Street, UCI Machine Learning Repository ([dataset page](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)). Licence on that page: **CC BY 4.0**. Loaded through scikit-learn, not copied |
| digits (`load_digits`) | one 8 × 8 image of a handwritten digit, 10 classes. 1,797 rows | **Optical Recognition of Handwritten Digits**: E. Alpaydin and C. Kaynak, UCI ([dataset page](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)). Licence on that page: **CC BY 4.0**. Loaded through scikit-learn, not copied |
| diabetes (`load_diabetes`) | one patient, 10 columns, the target is a disease-progress number. 442 rows (the same data as Days 1 to 15 and Day 23) | B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least Angle Regression" (2004), through scikit-learn. We found no licence statement for it, so it is only loaded at run time, not copied |
| two moons, a noisy sine curve, a noisy line, tiny tables | — | **made up** for practice with `make_moons` and NumPy (a simulation), or written inside the lesson for hand calculation |
