# Day 34 — K-Means: group the rows without labels

[← Chapter page](../README.md)

**Question of the day:** there is no answer column. How can a computer find groups of similar rows, and how do we know the groups are any good?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (customers, penguins, simulations) |
| 3 | [practice.py](practice.py) | write 7 functions: Lloyd's algorithm, k-means++ chances, silhouette |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py` (it takes less than a minute).
The data splits and the K-Means code of the lesson are in `cluster_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_04_unsupervised/chapter_18_clustering/day_34_kmeans -k test_assign
```

## Datasets
| Data | Source and licence |
|---|---|
| `datasets/wholesale_customers.csv` | **Wholesale customers**: M. Cardoso (2013), UCI Machine Learning Repository, [doi.org/10.24432/C5030X](https://doi.org/10.24432/C5030X). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/292/wholesale+customers): **CC BY 4.0**. 440 clients of a wholesale distributor in Portugal, with their yearly spending (in monetary units) on 6 kinds of goods. `Channel` (1 = Horeca, 2 = Retail) and `Region` (1 = Lisbon, 2 = Oporto, 3 = other) are labels, hidden in the lesson. The file is the one that the UCI page offers (`data.csv`), with the name changed. Nothing was edited. No names, phone numbers or e-mails. |
| `datasets/penguins.csv` | **Palmer Penguins**: K. Gorman, T. Williams and W. Fraser (2014), *PLoS ONE* 9(3): e90081. Licence **CC0** (public domain), stated in the [palmerpenguins README](https://github.com/allisonhorst/palmerpenguins). It is the same file as in Days 1 to 7 (the seaborn copy). 342 penguins have the 4 numbers we use. |
| six points, blobs, moons, flat clouds | **made up for practice**: written in the code, or made with `make_blobs` and `make_moons` (simulations with fixed seeds) |

We use the Day 1 split (seed 42): wholesale customers 308 train, 66 validation, 66 test; penguins (342 rows without missing numbers) 239, 51 and 52. **The test rows are not used today.** Clustering has no final score to report, so no test set is needed. The labels (`Channel`, `Region`, `species`) are hidden while fitting, and used afterwards only to measure.
