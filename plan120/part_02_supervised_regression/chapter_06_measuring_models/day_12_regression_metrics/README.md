# Day 12 — Regression metrics

[← Chapter 6](../README.md)

**Question of the day:** how wrong is the model, and does it matter?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check |
| 3 | [practice.py](practice.py) | write 8 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_06_measuring_models/day_12_regression_metrics -k test_mae
```

## Datasets

| Data | Rows | Source |
|---|---|---|
| diabetes | 442 | built into scikit-learn (`load_diabetes(scaled=False)`). Same split as Day 1: 309 training, 66 validation, 67 test |
| `datasets/bike_hourly.csv` | 17,379 | Fanaee-T and Gama, "Event labeling combining ensemble detectors and background knowledge", *Progress in Artificial Intelligence*, 2013. The UCI Bike Sharing data (Capital Bikeshare, Washington, D.C., 2011 and 2012), from [OpenML, dataset 42712](https://www.openml.org/d/42712) (licence there: Public) |

**Bike columns:** `year`, `month`, `hour`, `weekday`, `workingday` (1 = not a weekend or holiday), `weather`, `temp` (degrees Celsius), `rentals` (bikes rented in that hour; **the target**). Today the lesson uses only `year`, `month`, `hour`, `workingday` and `rentals`.

**Bike split by time:** train = 2011, validation = January to June 2012, test = July to December 2012 (not used).

**Libraries used:** scikit-learn and statsmodels.
