# Day 22 — Thresholds and calibration (checkpoint: a churn classifier)

[← Chapter 9](../README.md)

**Question of the day:** where do you put the threshold when a miss costs ten false alarms, and can you trust a probability of 0.3?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check |
| 3 | [practice.py](practice.py) | write 6 functions |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [project/](project/churn_model.py) | the checkpoint: read the model and the API, run the API tests |
| 6 | [results_log.md](results_log.md) | write your results |
| 7 | [interview_notes.md](interview_notes.md) | say the answers aloud (20 questions on Days 16 to 22) |
| 8 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 20 (metrics and the ROC and PR curves) and Day 21 (class weights and leakage). The lesson uses `class_weight="balanced"` once, as an example of a model with wrong probabilities.

Pictures are in `plots/`. Make them again with `make_plots.py`.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_22_thresholds_calibration -k test_best_threshold
```

## The checkpoint project (Days 16 to 22)
The folder `project/` holds a small churn classifier with a web API:

| File | What it is |
|---|---|
| `project/churn_model.py` | loads the data, makes the Day 1 split, trains a calibrated random forest, and holds the costs and the threshold (20 ÷ 220 = 0.0909) |
| `project/app.py` | a FastAPI app: `GET /health` and `POST /predict`. Pydantic checks the input |
| `project/check_api.py` | 6 tests of the API with `TestClient` (no server needed). One test checks that the input rules accept every real training and validation row |

Run the API tests (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_03_supervised_classification/chapter_09_classification_metrics/day_22_thresholds_calibration/project/check_api.py
```

Start the API (from the `project` folder), then open `http://127.0.0.1:8000/docs` in a browser:
```text
cd plan120\part_03_supervised_classification\chapter_09_classification_metrics\day_22_thresholds_calibration\project
..\..\..\..\..\venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

`check_api.py` is not named `test_*.py` on purpose, so that the command above for `test_practice.py` only runs your practice tests. The model is trained when the program starts (about a second), so there is no model file in the folder. The API was tested in-process with `TestClient`. The server start-up with `uvicorn` was **not** run while writing this day.

## Datasets
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. The test rows are used **once**, at the end of the lesson (section 9).

| Data | One row is... | Source and licence |
|---|---|---|
| `datasets/churn.csv` | one phone customer of an Iranian telecom company. 3,150 rows, 495 churned. `churn` 1 = the customer left | **Iranian Churn Dataset**, UCI Machine Learning Repository, [doi.org/10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). Licence on the [UCI dataset page](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset): **CC BY 4.0** |
| 10 customers, 6 scores, the costs 20 and 200 | — | **made up** for hand calculation (written inside the lesson) |

The only change to the UCI file `Customer Churn.csv` is the column names: lower case, spaces replaced by `_`, `Call  Failure` to `call_failures` and `Complains` to `complaints`. The values are not edited. The UCI page says that all columns except `churn` are summed over the first 9 months, and `churn` is the state of the customer at the end of 12 months.

| Column | Meaning (from the UCI page) |
|---|---|
| `call_failures`, `seconds_of_use`, `frequency_of_use`, `frequency_of_sms`, `distinct_called_numbers` | failed calls, seconds of calls, number of calls, number of text messages, number of distinct numbers called |
| `complaints` | 1 = the customer complained |
| `subscription_length` | months of subscription |
| `charge_amount` | ordinal, 0 (lowest) to 9 (highest). The file also has the value 10 in 7 rows, so the API accepts 0 to 10 |
| `age_group`, `age` | age group 1 (younger) to 5 (older), and the age |
| `tariff_plan` | 1 = pay as you go, 2 = contract |
| `status` | 1 = active, 2 = non-active |
| `customer_value` | a calculated value of the customer (the UCI page gives no scale) |

300 of the 3,150 rows are exact copies of another row. We keep them. On Day 20 we checked that removing the validation rows with a copy in the training rows changes the forest's average precision by about 0.002.

**The costs are made up** (a wasted offer costs 20, a lost customer costs 200). A real company gives you these numbers.
