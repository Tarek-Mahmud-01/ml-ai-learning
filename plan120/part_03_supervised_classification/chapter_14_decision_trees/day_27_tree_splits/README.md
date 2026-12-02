# Day 27 — How a decision tree chooses a split

[← Chapter page](../README.md)

**Question of the day:** a tree asks yes/no questions. How does it decide which question is best?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (breast cancer, wine, diabetes) |
| 3 | [practice.py](practice.py) | write 7 functions: Gini, entropy, information gain, gain ratio, best cut, variance reduction, best split |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py`.
The data loading and the split functions of the lesson are in `tree_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_14_decision_trees/day_27_tree_splits -k test_gini
```

## Datasets
| Data | Source and licence |
|---|---|
| the 14-day "play outside" table | A classic teaching table (J. R. Quinlan, 1986), written out by hand inside `tree_tools.py` and the lesson. It is **made for practice**, not measured data. No data file was copied. |
| breast cancer | **Breast Cancer Wisconsin (Diagnostic)**, built into scikit-learn (`load_breast_cancer`). UCI licence: **CC BY 4.0**. Not copied into the book. |
| wine | **Wine**, built into scikit-learn (`load_wine`). UCI licence: **CC BY 4.0**. Not copied into the book. |
| diabetes | built into scikit-learn (`load_diabetes`); also used on Day 1 and Day 3. Loaded at run time, not copied into the book. |
| the small tables for the hand calculations (hours and passed, flat size and price) | **made up for practice** |

No file is downloaded. Everything is loaded from scikit-learn when the code runs.
