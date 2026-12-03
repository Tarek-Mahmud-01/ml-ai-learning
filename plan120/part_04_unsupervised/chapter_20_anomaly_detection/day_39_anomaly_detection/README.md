# Day 39 — Anomaly detection and the Part 4 checkpoint: the Anomaly service

[← Chapter page](../README.md)

**Question of the day:** with no labels, how do we find the rows that do not fit, how do we know that the detector works, and how do we turn it into a small web service?

This day is the **checkpoint of Part 4** (Days 34 to 39): the anomaly detector, a FastAPI service with a test, and 20 interview questions.
The course map points to the HRM project for this detector. This book does **not** use HR or HRM data before the final capstone, so the detector works on **public network data** (connections to a web server) instead.

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (network data, breast cancer, a tiny table) |
| 3 | [practice.py](practice.py) | write 7 pieces: z-score, the Isolation Forest score, precision@k, recall@k, LOF, and the FastAPI app |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | the **20 checkpoint questions** of Days 34 to 39 |
| 7 | [answers.md](answers.md) | open after you try |

**Before this day:** Day 9 (outliers, z-score), Day 20 (precision, recall), Day 29 (random cuts), Day 15 (the first API) and the tools of Days 34 to 38. **After this day:** Part 5 (evaluation and special ML).

Project files:

| File | What it is |
|---|---|
| [anomaly_tools.py](anomaly_tools.py) | the data split, the injected anomalies, `precision_at_k`, `recall_at_k` and `RobustZ`, used by the lesson |
| [app.py](app.py) | the FastAPI server with `POST /score` |
| [train_model.py](train_model.py) | trains the detector of the service and saves `anomaly_model.joblib` (made when you run it) |
| `make_plots.py` | makes the pictures in `plots/` (about 15 seconds) |

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_04_unsupervised/chapter_20_anomaly_detection/day_39_anomaly_detection -k test_create_app
```

## Datasets
**No data file is copied into this book.** The data is loaded through scikit-learn when the code runs.
We use the **Day 1 split** (seed 42): `order = np.random.default_rng(42).permutation(n)`, the first 70% for training, the next 15% for validation, the rest for test. For the network data that is 41,107 training, 8,808 validation and 8,810 test rows. **The detectors never see the labels while they fit.** The test rows come from their own function, `http_test()`, and the lesson opens them **once** (section 11).

| Data | One row is... | Source and licence |
|---|---|---|
| network data, "http" part of **KDD Cup 1999** (`fetch_kddcup99(subset="http")`) | one connection to a web server: `duration`, `src_bytes`, `dst_bytes`, each as `log(x + 0.1)` (done by scikit-learn). 58,725 rows. 2,209 are attacks (2,203 of the kind `back`), the others are normal. Labels: normal or an attack name | **KDD Cup 1999 Data**: S. Stolfo, W. Fan, W. Lee, A. Prodromidis and P. Chan, UCI Machine Learning Repository, [doi.org/10.24432/C51C7N](https://doi.org/10.24432/C51C7N). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/130/kdd+cup+1999+data): **CC BY 4.0**. Loaded through scikit-learn, not copied. It describes simulated traffic of a 1998 research network: no real person is in it |
| breast cancer (`load_breast_cancer`), `dataset_practice.md` | one tumour sample, 30 numbers | **Breast Cancer Wisconsin (Diagnostic)**, UCI, [doi.org/10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic): **CC BY 4.0**. Loaded through scikit-learn, not copied |
| the 120 injected anomalies, the 7 numbers of dataset practice 5, the 20 fake tumour rows, the cloud of 305 points of section 5, the test tables | — | **made up by us** with NumPy (fixed seeds) for practice and for the tests |

**The download.** The first time you run the code, `fetch_kddcup99` downloads the 10% file (about 2 MB) from `ndownloader.figshare.com` and scikit-learn keeps its own copy in the folder `scikit_learn_data` of your home folder (about 100 MB on disk). After that, no internet is needed. The tests need no data and no internet.

The licence sentence on the UCI page reads: "This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license." (read on 2 December 2026).
