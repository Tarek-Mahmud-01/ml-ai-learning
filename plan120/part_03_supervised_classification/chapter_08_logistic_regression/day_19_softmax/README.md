# Day 19 — Many classes: softmax

[← Chapter 8](../README.md)

**Question of the day:** how can one model choose between ten answers, and which answers does it mix up?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check |
| 3 | [practice.py](practice.py) | write 7 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 18 (log loss and training logistic regression) and Day 6 (gradient descent and momentum).

Pictures are in `plots/`. Make them again with `make_plots.py`.
Some code blocks train many small models, so they can take a little while.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_08_logistic_regression/day_19_softmax -k test_ovr
```

## Datasets
All three are **built into scikit-learn**, so no data file is copied into this folder. The UCI Machine Learning
Repository pages of the digits, wine and breast cancer datasets show the licence **CC BY 4.0** (checked on those pages).

| Data | One row is... | Source |
|---|---|---|
| `load_digits` | one hand-written digit, 8×8 pixels (1,797 rows) | UCI "Optical Recognition of Handwritten Digits", E. Alpaydin and C. Kaynak. The scikit-learn description calls it a copy of the UCI test set |
| `load_wine` | one wine, 13 chemical measurements (178 rows) | UCI "Wine", S. Aeberhard and M. Forina |
| `load_breast_cancer` | one breast mass, 30 measurements (used in one practice lesson) | UCI "Breast Cancer Wisconsin (Diagnostic)" |
| small score lists and a 3-class table of counts | — | **made up** for hand calculation (written inside the lesson) |
