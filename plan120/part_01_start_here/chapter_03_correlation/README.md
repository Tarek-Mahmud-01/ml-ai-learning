# Chapter 3 — Correlation (Day 3)

[← Part 1](../README.md)

**Question of the day:** do two columns move together?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check |
| 3 | [practice.py](practice.py) | write 5 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_01_start_here/chapter_03_correlation -k test_covariance
```

## Datasets
| File | Source |
|---|---|
| `datasets/tips.csv` | seaborn example data |
| `datasets/penguins.csv` | Palmer Penguins |
| `datasets/anscombe.csv` | F. J. Anscombe, "Graphs in Statistical Analysis", 1973 |
| diabetes | built into scikit-learn |
