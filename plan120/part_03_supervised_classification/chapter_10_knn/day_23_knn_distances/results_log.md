# Day 23 — My results

[← Day page](README.md)

## Distances by hand: a = (1, 1) and b = (4, 5)
| Distance | My calculation | Result | Same as my `minkowski_distance`? |
|---|---|---|---|
| Manhattan (p = 1) | | | |
| Euclidean (p = 2) | | | |
| Minkowski p = 3 | | | |
| Chebyshev (largest gap) | | | |

## KNN from scratch and the library (breast cancer, validation rows)
| Setting | My `knn_classify` errors | scikit-learn errors | Different answers |
|---|---|---|---|
| k = 1 | | | |
| k = 13 | | | |
| k = 13, weights 1/d | | | |

## The improve ladder (85 validation rows, positive class = malignant)
| Version | k | Errors | Accuracy | Cancers found (of 29) |
|---|---|---|---|---|
| V0 always benign | - | | | |
| V1 k = 1, raw columns | | | | |
| V2 tuned k, raw columns | | | | |
| V3 tuned k, scaled | | | | |
| V4 + weights 1/d | | | | |
| V5 + another distance | | | | |

Which step gave the biggest gain, and which steps made no clear difference?

## My own functions
| Function | Passes the tests? | What was hard |
|---|---|---|
| minkowski_distance | | |
| cosine_similarity | | |
| nearest_rows | | |
| knn_classify | | |
| knn_regress | | |
| standardize | | |
| choose_k | | |
| box_side | | |

## Final task (4 sentences)
1.
2.
3.
4.

## One thing I learned

## One thing that is still not clear
