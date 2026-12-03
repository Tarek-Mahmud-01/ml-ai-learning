# Day 33 — Stacking, voting and blending (Checkpoint B3: the tabular benchmark)

[← Chapter 17](../README.md)

**Question of the day:** if you put every classifier of Days 4 to 33 in one fair contest, who wins, and does combining models help?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time. Sections 3, 6 and 7 take a few minutes to run |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (linked voters, vote weights, the meta-learner, near copies, breast cancer, noisy blend weights) |
| 3 | [practice.py](practice.py) | write 6 functions: majority-vote chance, hard vote, soft vote, error correlation, out-of-fold predictions and the blend weight |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your benchmark table, your choice and your answers |
| 6 | [interview_notes.md](interview_notes.md) | **20 questions on Days 27 to 33**: say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 26 (the shoot-out and the one-standard-error rule), Day 22 (probabilities) and Days 27 to 32 (trees, forests, boosting). Days 29 and 30 are named only as members of the table.

Pictures are in `plots/`. Make them again with `make_plots.py` (about two minutes).

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_17_stacking_voting_blending/day_33_stacking_voting_blending -k test_hard_vote
```

## Other files
| File | What it is |
|---|---|
| `ens_tools.py` | the data split, the folds, the three members of the ensembles and the list of 22 models of the benchmark |
| `benchmark.py` | runs the whole benchmark and prints the times (the numbers change at each run) |
| `train_model.py` | fits the chosen model (extra trees) on the training and validation rows and saves it with joblib |
| `app.py` | the FastAPI server: `GET /health` and `POST /predict` |
| `check_api.py` | 3 tests of the API with `TestClient` (no server needed). The name does not start with `test_` on purpose, so that the command above runs only your practice tests |

Run the API tests (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_17_stacking_voting_blending/day_33_stacking_voting_blending/check_api.py
```
The API was tested in-process with `TestClient`. A real server start-up with `uvicorn` was **not** run while writing this day.

## Datasets
We use the **Day 1 split** (seed 42) after the 391 exact duplicate rows are removed: 2,947 training, 631 validation and 632 test rows. **The test rows are not used today.**

| Data | Source and licence |
|---|---|
| `datasets/spambase.csv` | **Spambase**: M. Hopkins, E. Reeber, G. Forman and J. Suermondt (1999), UCI Machine Learning Repository, [doi.org/10.24432/C53G6X](https://doi.org/10.24432/C53G6X). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/94/spambase): **CC BY 4.0** (checked on 2 December 2026). 4,601 e-mails, 57 numbers each (no e-mail text). It is the same file as on Days 26, 28 and 31 |
| breast cancer | **Breast Cancer Wisconsin (Diagnostic)**, built into scikit-learn (`load_breast_cancer`). UCI licence: **CC BY 4.0**. Not copied into the book. Used in `dataset_practice.md` |
| the voters of `dataset_practice.md`, lesson 1 | a **simulation made for practice**, with a fixed seed |
| the 3 voters and the 3 e-mails of the hand calculations | **made up for practice** |

The spambase CSV was made from the ARFF file of OpenML dataset 44. Only the file format and the column names changed (for example `char_freq_%21` became `char_freq_exclamation`, and `class` became `spam`). The values were not edited.
