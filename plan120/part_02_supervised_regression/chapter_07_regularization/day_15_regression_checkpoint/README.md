# Day 15 — Regression checkpoint: the Price predictor

[← Chapter 7](../README.md)

**Question of the day:** can I turn Part 2 into one pipeline that predicts prices honestly, from a new file or through an API?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check |
| 3 | [practice.py](practice.py) | write 6 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your V1 → V4 table |
| 6 | [interview_notes.md](interview_notes.md) | the 20 checkpoint questions |
| 7 | [answers.md](answers.md) | open after you try |

Project files:

| File | What it is |
|---|---|
| [price_tools.py](price_tools.py) | the shared pipeline code, used by the lesson, the saved model and the API |
| [train_model.py](train_model.py) | trains the final model and saves it |
| [app.py](app.py) | the FastAPI server with `POST /predict` |

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_07_regularization/day_15_regression_checkpoint -k test_create_app
```

## Datasets
| Data | Source |
|---|---|
| `datasets/diamonds_sample.csv` | the `diamonds` table from the seaborn example data (`mwaskom/seaborn-data` on GitHub), known from the R package ggplot2. We kept a random sample of 8,000 of the 53,940 rows (pandas `sample`, `random_state=42`) |
| `datasets/new_diamonds.csv` | **made for practice** from 5 validation rows: price removed, an extra column, new column order, and three problems added |
| diabetes | built into scikit-learn (`load_diabetes(scaled=False)`), the Day 1 split |

The diamond prices are old and are used here for learning only. Do not use this model to price real diamonds.
