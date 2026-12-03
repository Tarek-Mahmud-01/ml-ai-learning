# Day 32 — XGBoost, LightGBM and CatBoost: gradient boosting made fast and careful

[← Chapter 16](../README.md)

**Question of the day:** what do the three famous libraries add to the boosting loop of Day 31, and how do you choose between them?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time. A CatBoost block takes up to a minute |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (split luck, a leaf by hand, tree growth, a useless column, the threshold, the learning rate) |
| 3 | [practice.py](practice.py) | write 6 pieces: gradients and Hessians, a leaf value, a split gain, the best cut of a column, histogram bins and CatBoost's ordered statistic |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest (one test compares your best cut with XGBoost) |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 31 (the boosting loop, the log-loss leaf), Day 26 (stratified folds) and Day 22 (thresholds). SHAP and Optuna are named only as "Day 41": they are not installed here.

Pictures are in `plots/`. Make them again with `make_plots.py` (about a minute).
The data split and the early-stopping code for the four libraries are in `gbm_tools.py`. Read it once.
`time_libraries.py` measures time and size (the numbers change at each run).

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_16_boosting/day_32_xgboost_lightgbm_catboost -k test_leaf_weight
```

## Datasets
We use the **Day 1 split** (seed 42) after the 6 exact duplicate rows are removed: 10,495 training, 2,249 validation and 2,250 test rows. **The test rows are not used today.**

| Data | Source and licence |
|---|---|
| `datasets/adult_sample.csv` | **Adult** (also called "Census Income"): Barry Becker and Ronny Kohavi (1996), UCI Machine Learning Repository, [doi.org/10.24432/C5XW20](https://doi.org/10.24432/C5XW20). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/2/adult): **CC BY 4.0** (checked on 2 December 2026). The original has 48,842 rows from the 1994 US census; we took its file `adult.data` (32,561 rows) and **a random sample of 15,000 rows** (pandas `sample`, `random_state=42`) so that the file stays under 2 MB. 14 columns (6 numbers and 8 text columns) and the target `over_50k` (1 = income over 50K a year, 24% of the rows). |
| the six students (hours and score) | **made up for practice** (the same six as Day 31) |
| the made-up numeric table in `time_libraries.py` | **made for practice** with `make_classification` (100,000 rows, 30 columns, fixed seed). It is not saved in the book |
| 3000 random groups in lesson section 6 | **made up by us**, with a fixed seed |

Changes to the UCI file: the column names are lower case with `_` (for example `education-num` became `education_num`), the `?` that marks a missing value is an empty field, and the text `>50K` or `<=50K` became the number 1 or 0 in the column `over_50k`. The values are not edited. The columns `race` and `sex` are in the data. We use it to **compare libraries**: predicting a person's income from such columns is a topic of fairness and law, and the data is from 1994.
