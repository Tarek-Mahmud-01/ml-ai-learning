# Day 24 — My results

[← Day page](README.md)

## Spam probability by hand (toy corpus of lesson section 2)
| New message | alpha | spam score | ham score | P(spam) |
|---|---|---|---|---|
| free now you | 0 | | | |
| free now you | 1 | | | |
| free prize | 1 | | | |

## LDA by hand (class 0: (1,1), (2,3), (3,2); class 1: (5,5), (6,7), (7,6); new row (4, 3))
| Number | My calculation | Result |
|---|---|---|
| shared covariance matrix | | |
| its inverse | | |
| delta_0 | | |
| delta_1 | | |
| answer | | |

## The improve ladder (SMS spam, 775 validation rows, positive class = spam)
| Version | alpha | Errors | Spam found (of 96) | Log loss |
|---|---|---|---|---|
| V0 always ham | - | | | |
| V1 counts, no smoothing | 0 | | | |
| V2 counts, Laplace | 1 | | | |
| V3 counts, tuned alpha | | | | |
| V4 TF-IDF, same alpha | 1 | | | |
| V5 TF-IDF, tuned alpha | | | | |

Which step helped most, and which differences are only a few messages?

## Breast cancer (85 validation rows, positive class = malignant)
| Model | Validation errors | Malignant found (of 29) | Log loss |
|---|---|---|---|
| Gaussian NB | | | |
| LDA | | | |
| QDA with reg_param = 0.1 | | | |

## My own functions
| Function | Passes the tests? | What was hard |
|---|---|---|
| toy_spam_probability | | |
| softmax_rows | | |
| multinomial_nb_scores | | |
| gaussian_nb_scores | | |
| class_covariance | | |
| lda_scores | | |
| qda_scores | | |

## Final task (4 sentences)
1.
2.
3.
4.

## One thing I learned

## One thing that is still not clear
