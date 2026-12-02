# Day 24 — Naive Bayes, LDA and QDA

[← Chapter 11](../README.md)

**Question of the day:** instead of drawing a boundary, can a model learn **what each class looks like**, and then ask "which class does this row look most like?"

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

**Before this day:** Day 3 (covariance), Day 16 (Bayes' rule), Day 17 and 18 (logistic regression and log loss), Day 20 (metrics) and Day 23 (distances).

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_11_generative_classifiers/day_24_naive_bayes_lda_qda -k test_toy_spam
```

## Datasets
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. **The test rows are not used** today.

| Data | One row is... | Source and licence |
|---|---|---|
| `datasets/sms_spam.csv` | one text message in English, `label` = `ham` (normal) or `spam`, and its `text`. 5,574 rows (747 spam), of which 403 are exact copies of an earlier row. Positive class = spam | **SMS Spam Collection**: Tiago A. Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository, [doi.org/10.24432/C5CC84](https://doi.org/10.24432/C5CC84). Licence on the [UCI dataset page](https://archive.ics.uci.edu/dataset/228/sms+spam+collection): **CC BY 4.0** |
| breast cancer (`load_breast_cancer`) | one tumour sample, 30 numbers. In scikit-learn, target 0 = malignant (the positive class here) and 1 = benign | **Breast Cancer Wisconsin (Diagnostic)**: W. Wolberg, O. Mangasarian, N. Street, W. Street, UCI ([dataset page](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)). Licence on that page: **CC BY 4.0**. Loaded through scikit-learn, not copied |
| wine (`load_wine`) | one wine, 13 chemical numbers, 3 grape types. 178 rows | **Wine**: S. Aeberhard and M. Forina, UCI ([dataset page](https://archive.ics.uci.edu/dataset/109/wine)). Licence on that page: **CC BY 4.0**. Loaded through scikit-learn, not copied |
| tiny word lists, tiny 2-column tables, a simulation of two normal clouds | — | **made up** for practice (written inside the lesson or made with NumPy) |

**`sms_spam.csv` is not in the online repository.** About 370 of its messages contain real phone numbers (mostly
of spammers), so the book does not publish the file. It is only on the computer where this day was written. To get it,
download the zip from the UCI page above and save it as `datasets/sms_spam.csv` with the two columns `label` and `text`
(the next paragraph says how the file was made). Until then, the code and tests that read it will not run.

**SMS data.** The file `datasets/sms_spam.csv` is the original `SMSSpamCollection` text file (tab-separated, in the zip from the UCI page) written as a CSV with two columns, `label` and `text`. No message was changed, added or removed. The zip was downloaded from the UCI address `archive.ics.uci.edu/static/public/228/sms+spam+collection.zip` (203,415 bytes). The messages come from public sources: spam reported on a UK web forum, ham from the NUS SMS Corpus (volunteers who knew that their messages would be made public), a PhD thesis and an earlier public corpus. Some messages contain phone numbers, which are mostly numbers of spammers. The lesson hides long digit strings when it prints a message. In the lesson we remove the 403 exact copies before splitting, so 5,171 messages are used: 3,619 for training, 775 for validation (96 spam) and 777 for test (not used).
