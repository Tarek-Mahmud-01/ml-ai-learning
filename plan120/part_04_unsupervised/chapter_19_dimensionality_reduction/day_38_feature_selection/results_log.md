# Day 38 — My results

## Filters on the extended table (training rows)
| Filter | Columns it keeps | Noise columns among them | Comment |
|---|---|---|---|
| variance limit 0 | | | |
| correlation, best 10 | | | |
| mutual information, best 10 | | | |

## Score against the number of columns (CV AUC)
| Method | k = 3 | k = 8 | k = 15 | all 72 |
|---|---|---|---|---|
| mutual information | | | | |
| RFE | | | | |
| L1 logistic | | | | |

## My improve ladder (30 real columns)
| Version | Columns | CV AUC | Validation AUC |
|---|---|---|---|
| V0 all columns | 30 | | |
| V1 VIF filter | | | |
| V2 mutual information | | | |
| V3 RFE | | | |
| V4 L1 | | | |
| V5 PCA | | | |

## Final task (4 sentences)
1.
2.
3.
4.

## One thing I learned

## One thing that is still not clear
