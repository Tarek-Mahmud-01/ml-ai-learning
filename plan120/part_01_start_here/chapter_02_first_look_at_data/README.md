# Chapter 2 — First look at data: EDA and basic statistics (Day 2)

[← Part 1](../README.md) · [Book contents](../../README.md)

## Read and work in this order
| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | Read **one section** and answer its Quick check |
| 2 | [answers.md](answers.md) | Check your Quick check, only after you try |
| 3 | [dataset_practice.md](dataset_practice.md) | Do the dataset lesson for the same topic |
| 4 | [practice.py](practice.py) | Write the eight functions, one at a time |
| 5 | [test_practice.py](test_practice.py) | Run the tests |
| 6 | [eda_report.md](eda_report.md) | Write your one-page report |
| 7 | [results_log.md](results_log.md) | Write results and decisions |
| 8 | [interview_notes.md](interview_notes.md) | Revise: answer aloud |

Charts: run [make_plots.py](make_plots.py); the pictures are in [plots/](plots/).
Data: [datasets/](datasets/) has `tips.csv`, `titanic.csv` and `penguins.csv`.

## Run the tests (from the project folder)
```text
venv\Scripts\python.exe -m pytest plan120/part_01_start_here/chapter_02_first_look_at_data -v
venv\Scripts\python.exe -m pytest plan120/part_01_start_here/chapter_02_first_look_at_data -k test_mean
```
Run **one chapter folder at a time**.

## Done when
- [ ] Your functions pass the tests
- [ ] Your one-page EDA report is written
- [ ] You can explain the CLT using the chart
