# Day 8 — Assumptions, statsmodels and p-values

[← Part 2](../README.md)

**Question of the day:** can we **trust** the weights of a regression model?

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

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_04_linear_regression/day_08_assumptions_p_values -k test_standard_errors
```

## Datasets
| Data | Source |
|---|---|
| diabetes (442 patients) | built into scikit-learn; from Efron, Hastie, Johnstone and Tibshirani, "Least Angle Regression", 2004 |
| `engel` (235 households, Belgium, 1857) | built into statsmodels; used by Koenker and Bassett (1982) |
| `macrodata` (US quarterly data, 1959 to 2009) | built into statsmodels; compiled from Federal Reserve (FRED) and Bureau of Labor Statistics data; public domain |
| `datasets/tips.csv` | seaborn example data (a copy of the Day 3 file) |
| `datasets/titanic.csv` | seaborn example data (a copy of the Day 2 file) |

We use the Day 1 split of the diabetes data. The 67 test rows are not used today.
