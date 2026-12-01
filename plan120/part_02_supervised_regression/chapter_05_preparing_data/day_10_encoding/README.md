# Day 10 — Encoding categories

[← Chapter 5](../README.md)

**Question of the day:** how can a model read a column that holds words?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check |
| 3 | [practice.py](practice.py) | write 6 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_05_preparing_data/day_10_encoding -k test_ordinal
```

## Datasets

| File | Rows | Source |
|---|---|---|
| `datasets/ames_houses.csv` | 2,930 | Dean De Cock, "Ames, Iowa: Alternative to the Boston Housing Data", *Journal of Statistics Education*, 2011. The version on [OpenML, dataset 43926](https://www.openml.org/d/43926) (licence there: public), which comes from the R package `AmesHousing`. We keep 8 of its 81 columns |
| `datasets/hospital_payments.csv` | 12,000 | Centers for Medicare & Medicaid Services (CMS), Medicare inpatient provider data, fiscal year 2011. From [OpenML, dataset 42559](https://www.openml.org/d/42559) (licence there: Public) |
| `datasets/drg_names.csv` | 100 | the names of the treatment codes, taken from the same OpenML dataset |

**How the hospital sample was made:** from the 163,065 rows we took 12,000 at random with `pandas` `sample(12000, random_state=42)`. We kept the treatment code, the hospital ID, the state, the number of discharges and the average total payment (rounded to cents). The other money columns would be leakage, so we left them out.

**About the Ames file:** this version has no empty cells. The source package already replaced missing values (for example, with a category such as `No_Basement`).

**Libraries used:** scikit-learn, `category_encoders` and PyTorch (on the CPU).
