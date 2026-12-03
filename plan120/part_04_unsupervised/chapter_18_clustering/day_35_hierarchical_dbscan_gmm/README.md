# Day 35 — Hierarchical clustering, DBSCAN and Gaussian mixtures

[← Chapter page](../README.md)

**Question of the day:** K-Means needs k and finds only round groups. What do we use when the groups are curved, tilted, or have strays, and how do we choose from the shape of the data?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (penguins and customers) |
| 3 | [practice.py](practice.py) | write 7 functions: adjusted Rand index, linkage distance, DBSCAN, and the two steps of EM |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py` (about a minute).
The four simulated shapes, the penguin split and the rules that choose epsilon are in `shape_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_04_unsupervised/chapter_18_clustering/day_35_hierarchical_dbscan_gmm -k test_dbscan
```

## Datasets
| Data | Source and licence |
|---|---|
| `datasets/penguins.csv` | **Palmer Penguins**: K. Gorman, T. Williams and W. Fraser (2014), *PLoS ONE* 9(3): e90081. Licence **CC0** (public domain), stated in the [palmerpenguins README](https://github.com/allisonhorst/palmerpenguins). The same file as on Day 34 and Days 1 to 7. 342 penguins have the 4 numbers we use. |
| `datasets/wholesale_customers.csv` | **Wholesale customers**: M. Cardoso (2013), UCI Machine Learning Repository, [doi.org/10.24432/C5030X](https://doi.org/10.24432/C5030X). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/292/wholesale+customers): **CC BY 4.0**. The same file as on Day 34 (440 customers, yearly spending on 6 kinds of goods). Used only in `dataset_practice.md`. |
| blobs, tilted blobs, moons, circles; two bell-shaped groups; ten points on a line; injected strays | **made up for practice**: simulations with fixed seeds (`make_blobs`, `make_moons`, `make_circles`, NumPy), or numbers written in the lesson |

The penguins use the Day 1 split (seed 42): 239 training rows and 51 validation rows (of 342); the 52 test rows are not used. The **simulated shapes are drawn whole**: nothing is predicted, so they need no split and no test rows. The labels (`species`, `sex`, `Channel`) and the true groups of the simulations are hidden while fitting, and used afterwards only to measure.
