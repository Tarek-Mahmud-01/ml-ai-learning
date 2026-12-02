# Day 28 — A tree from scratch: overfitting and pruning

[← Chapter page](../README.md)

**Question of the day:** a tree can reach 100% on its training rows. How do we stop it from memorising?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (breast cancer, with noise added by us) |
| 3 | [practice.py](practice.py) | write 6 pieces: best split, a tree class, and four numbers of pruning |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py` (it takes about a minute).
The spam data split and the tree from scratch are in `tree_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_14_decision_trees/day_28_tree_pruning -k test_cost_complexity
```

## Datasets
| Data | Source and licence |
|---|---|
| `datasets/spambase.csv` | **Spambase**: M. Hopkins, E. Reeber, G. Forman and J. Suermondt (1999), UCI Machine Learning Repository, [doi.org/10.24432/C53G6X](https://doi.org/10.24432/C53G6X). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/94/spambase): **CC BY 4.0**. 4,601 e-mails, 57 numbers each (no e-mail text). It is the same file as on Day 26. It has 391 exact duplicate rows, removed by `spam_split` before the split. |
| breast cancer | **Breast Cancer Wisconsin (Diagnostic)**, built into scikit-learn (`load_breast_cancer`). UCI licence: **CC BY 4.0**. Used in `dataset_practice.md`. Not copied into the book. |
| the 8 students (hours and passed) | **made up for practice** |
| flipped labels and random columns in `dataset_practice.md` | **noise made by us**, with fixed random seeds |

The spambase CSV was made from the ARFF file of OpenML dataset 44. Only the file format and the column names changed (for example `char_freq_%21` became `char_freq_exclamation`, and `class` became `spam`). The values were not edited.

We use the Day 1 split (seed 42) after the duplicates are removed: 2,947 training rows, 631 validation rows and 632 test rows. **The test rows are not used today.**
