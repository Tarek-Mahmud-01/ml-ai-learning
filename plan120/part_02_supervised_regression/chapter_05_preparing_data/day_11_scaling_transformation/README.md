# Day 11 — Scaling and transformation

[← Chapter 5](../README.md)

**Question of the day:** should every feature speak in the same voice?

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
venv\Scripts\python.exe -m pytest plan120/part_02_supervised_regression/chapter_05_preparing_data/day_11_scaling_transformation -k test_min_max
```

## Datasets

| Data | Rows | Source |
|---|---|---|
| `datasets/california_housing.csv` | 20,640 | California housing from the 1990 US census (Pace and Barry, "Sparse Spatial Autoregressions", *Statistics and Probability Letters*, 1997), loaded with scikit-learn `fetch_california_housing`. Saved with fewer digits (at most 4 or 5 after the point) |
| wine | 178 | built into scikit-learn (`load_wine`), from the UCI Machine Learning Repository |
| diabetes | 442 | built into scikit-learn (`load_diabetes(scaled=False)`) |

**California columns:** `MedInc` = median income of the area in units of 10,000 dollars; `HouseAge` = median age of the houses; `AveRooms`, `AveBedrms` = average rooms and bedrooms per household; `Population` = people in the area; `AveOccup` = average people per household; `Latitude`, `Longitude` = position; `MedHouseVal` = median house value in units of 100,000 dollars (**the target**).

**A change from the course map:** the map asks to show a skewed **salary** before and after a log. This book does not use pay data, so we use **median income** and **population** of areas from the California data.
