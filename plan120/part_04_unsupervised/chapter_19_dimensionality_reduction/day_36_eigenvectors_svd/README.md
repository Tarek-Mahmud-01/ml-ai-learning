# Day 36 — Eigenvectors, the covariance matrix and SVD: the maths behind PCA

[← Chapter page](../README.md)

**Question of the day:** which directions does a matrix only stretch, how do they describe the spread of data, and how can the SVD keep the important part of a table or a picture and drop the rest?

## Reading order

| Step | File | What you do |
|---|---|---|
| 1 | [lesson.md](lesson.md) | read, one section at a time |
| 2 | [dataset_practice.md](dataset_practice.md) | predict, run, check (penguins, two pictures, small tables) |
| 3 | [practice.py](practice.py) | write 7 functions: eigenvalues of a 2 × 2 matrix, covariance matrix, power iteration, rank-k approximation, energy |
| 4 | [test_practice.py](test_practice.py) | test your code with pytest |
| 5 | [results_log.md](results_log.md) | write your results |
| 6 | [interview_notes.md](interview_notes.md) | say the answers aloud |
| 7 | [answers.md](answers.md) | open after you try |

Pictures are in `plots/`. Make them again with `make_plots.py` (a few seconds).
The loaders (the penguin training rows and the grey flower) are in `svd_tools.py`. Read it once.

Test one function (from the project folder):
```text
venv\Scripts\python.exe -m pytest plan120/part_04_unsupervised/chapter_19_dimensionality_reduction/day_36_eigenvectors_svd -k test_covariance
```

## Datasets
| Data | Source and licence |
|---|---|
| `datasets/penguins.csv` | **Palmer Penguins**: K. Gorman, T. Williams and W. Fraser (2014), *PLoS ONE* 9(3): e90081. Licence **CC0** (public domain), stated in the [palmerpenguins README](https://github.com/allisonhorst/palmerpenguins). The same file as on Days 1 to 7 and Days 34 and 35. Only the 239 training rows (Day 1 split, seed 42) are loaded. |
| `flower.jpg`, `china.jpg` | **scikit-learn sample images** (`load_sample_image`), loaded from the installed package, **not copied** into the book. Licence in the scikit-learn file `datasets/images/README.txt`: **Creative Commons Attribution 2.0** ([creativecommons.org/licenses/by/2.0](https://creativecommons.org/licenses/by/2.0/)). The README of that folder says "Some rights reserved by danielbuechele" for both pictures, and links to the Flickr pages [vultilion/6056698931](https://www.flickr.com/photos/vultilion/6056698931/) (`flower.jpg`) and [danielbuechele/6061409035](https://www.flickr.com/photos/danielbuechele/6061409035/) (`china.jpg`), so we credit both names. The picture `plots/flower_ranks.png` shows grey and low-rank versions made by us, and carries this credit. |
| digits (`load_digits`), one 8 × 8 image | **Optical Recognition of Handwritten Digits**: E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository, [doi.org/10.24432/C50P49](https://doi.org/10.24432/C50P49). Licence on the [UCI page](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits): **CC BY 4.0**. scikit-learn ships a copy of the test part. Loaded through scikit-learn, not copied. |
| small tables, the simulated cloud | **made up for practice**: written in the code, or made with NumPy and a fixed seed |

**No split is needed for the pictures and the small tables:** they are not predictions. The covariance matrices come from the 239 training penguins only. No validation or test rows are loaded today.
