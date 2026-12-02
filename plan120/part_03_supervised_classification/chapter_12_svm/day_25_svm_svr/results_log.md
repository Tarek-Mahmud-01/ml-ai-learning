# Day 25 — My results

[← Day page](README.md)

## The street by hand (six rows of lesson section 3, w = (1, 0), b = -2)
| Row | w . x + b | y * (w . x + b) | On the edge of the street? |
|---|---|---|---|
| (1,1) class -1 | | | |
| (1,3) class -1 | | | |
| (0,2) class -1 | | | |
| (3,2) class +1 | | | |
| (4,3) class +1 | | | |
| (5,1) class +1 | | | |

Margin 2 / ||w|| = ... Support vectors: ...

## Hinge loss and C by hand
| Street | Hinge sum | J with C = 0.05 | J with C = 1 |
|---|---|---|---|
| 2 wide: w = (1, 0), b = -2 | | | |
| 4 wide: w = (0.5, 0), b = -1 | | | |

## Sub-gradient descent from scratch (scaled breast cancer, C = 1)
| Number | Mine | SVC(kernel="linear") |
|---|---|---|
| objective J | | |
| validation errors | | |
| same answers on (of 85 rows) | | |

## The improve ladder (breast cancer, 85 validation rows, positive class = malignant)
| Version | Errors | Cancer found (of 29) | False alarms | Support vectors |
|---|---|---|---|---|
| V0 always benign | | | | |
| V1 linear, raw columns | | | | |
| V2 RBF, raw columns | | | | |
| V3 linear, scaled | | | | |
| V4 RBF, scaled, defaults | | | | |
| V5 RBF, scaled, tuned C and gamma | | | | |

Which step gave the biggest gain, and which differences are only one or two rows?

## My own functions
| Function | Passes the tests? | What was hard |
|---|---|---|
| margin_width | | |
| hinge_loss | | |
| svm_objective | | |
| svm_subgradient | | |
| train_linear_svm | | |
| rbf_kernel_matrix | | |
| svm_decision | | |
| epsilon_insensitive_loss | | |

## Final task (4 sentences)
1.
2.
3.
4.

## One thing I learned

## One thing that is still not clear
