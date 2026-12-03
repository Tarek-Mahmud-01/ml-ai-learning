# Day 37 — PCA from scratch, LDA, and pictures with t-SNE and UMAP

[← Chapter page](../README.md)

**Question of the day:** a table has 64 columns. Can we replace them with 10 or 20 new columns, lose very little, and still draw the table in 2-D?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (iris, wine, breast cancer, digits) |
| 3 | [practice.py](practice.py) | write 7 functions: PCA, the scatter matrices of LDA, and the KL cost of t-SNE |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 36 (eigenvectors, covariance matrix, SVD), Day 11 (scaling) and Day 23 (KNN). **After this day:** Day 38 chooses columns instead of building new ones.

Pictures are in `plots/`. Make them again with `make_plots.py` (about half a minute). The t-SNE and UMAP pictures can look a little different on another computer or library version.
The data split and the from-scratch PCA and LDA of the lesson are in `reduce_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_04_unsupervised/chapter_19_dimensionality_reduction/day_37_pca_lda_tsne_umap -k test_pca_fit
```

## Datasets
No data file is copied into this book: every dataset is loaded from scikit-learn when the code runs, so there is no `datasets/` folder.
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. For the digits that is 1,257 training, 269 validation and 271 test rows. **The test rows are not used today**: nothing is predicted for the last time, and every choice (k, the pictures) uses training and validation rows only.

| Data | One row is... | Source and licence |
|---|---|---|
| digits (`load_digits`) | one 8 × 8 image of a handwritten digit, 64 numbers from 0 to 16. 1,797 rows, 10 classes | **Optical Recognition of Handwritten Digits**: E. Alpaydin and C. Kaynak, UCI Machine Learning Repository, [doi.org/10.24432/C50P49](https://doi.org/10.24432/C50P49). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits): **CC BY 4.0**. scikit-learn ships a copy of the test part. Loaded through scikit-learn, not copied |
| breast cancer (`load_breast_cancer`) | one tumour sample, 30 numbers. 569 rows. In scikit-learn, target 0 = malignant and 1 = benign (checked by code in the lesson) | **Breast Cancer Wisconsin (Diagnostic)**: W. Wolberg, O. Mangasarian, N. Street and W. Street, UCI, [doi.org/10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic): **CC BY 4.0**. Loaded through scikit-learn, not copied |
| iris (`load_iris`), `dataset_practice.md` | one flower, 4 measurements in cm. 150 rows | **Iris**: R. A. Fisher (1936), UCI, [doi.org/10.24432/C56C76](https://doi.org/10.24432/C56C76). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/53/iris): **CC BY 4.0**. Loaded through scikit-learn, not copied |
| wine (`load_wine`), `dataset_practice.md` | one wine, 13 chemical measurements. 178 rows, 3 grape varieties | **Wine**: S. Aeberhard and M. Forina, UCI, [doi.org/10.24432/C5PC7J](https://doi.org/10.24432/C5PC7J). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/109/wine): **CC BY 4.0**. Loaded through scikit-learn, not copied |
| the 5 points of section 2, the 8 points of section 7, the 3-number probabilities of section 8, the random tables of the tests | — | **made up** for hand calculation and for the tests |

The licence sentence on each UCI page reads: "This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license." (read on 2 December 2026).
