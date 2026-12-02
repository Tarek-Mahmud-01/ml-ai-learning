# Day 26 — Model shoot-out (Checkpoint B2)

[← Chapter page](../README.md)

**Question of the day:** four classifiers, three datasets, one fair contest. How do you choose?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (wine and spambase) |
| 3 | [practice.py](practice.py) | write 6 functions: folds, CV summary, macro-F1, the one-SE rule, a row check and a small API |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your table, your decision and your one-page guide |
| 6 | [interview_notes.md](interview_notes.md) | 20 questions on Days 16 to 26: say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py`.
The shared code of the contest is in `shootout_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_13_choosing_models/day_26_model_shootout -k test_cv_summary
```

## Other files
| File | What it is |
|---|---|
| `shootout_tools.py` | loading, the Day 1 split, the four models, the preparations, the folds |
| `time_models.py` | measures fit and predict time (the numbers change on every run) |
| `train_model.py` | fits the chosen spam model and saves it with joblib |
| `app.py` | the FastAPI server for that model (`POST /predict`) |
| `make_plots.py` | makes the two pictures |

The server needs `train_model.py` to run first. Both commands are in lesson section 12.

## Datasets
| Data | Source and licence |
|---|---|
| `datasets/spambase.csv` | **Spambase**: M. Hopkins, E. Reeber, G. Forman and J. Suermondt (1999), UCI Machine Learning Repository, [doi.org/10.24432/C53G6X](https://doi.org/10.24432/C53G6X). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/94/spambase): **CC BY 4.0**. 4,601 e-mails, 57 numbers each (no e-mail text). |
| breast cancer | **Breast Cancer Wisconsin (Diagnostic)**, built into scikit-learn (`load_breast_cancer`). UCI licence: **CC BY 4.0**. Not copied into the book. |
| digits | **Optical Recognition of Handwritten Digits**, built into scikit-learn (`load_digits`). UCI licence: **CC BY 4.0**. Not copied into the book. |
| wine | **Wine**, built into scikit-learn (`load_wine`), used only in `dataset_practice.md`. UCI licence: **CC BY 4.0**. Not copied into the book. |

The spambase CSV was made from the ARFF file of OpenML dataset 44. Only the file format and the column names changed (for example `char_freq_%21` became `char_freq_exclamation`, and `class` became `spam`). The values were not edited. The file has **391 exact duplicate rows**; `load_dataset` removes them before any split (lesson section 2).

In `lesson.md`, the small tables for the hand calculations (fold scores, the spam counts) are **made up for practice**.
