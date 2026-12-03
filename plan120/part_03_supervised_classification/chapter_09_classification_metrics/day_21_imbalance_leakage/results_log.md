# Day 21 — My results

## By hand and in code
| Question | By hand | From my code |
|---|---|---|
| balanced weights for 1,000 payments, 20 fraud | | |
| the SMOTE point from (1, 2) and (2, 4) with λ = 0.5 | | |
| Tomek links of the line 1, 2, 3, 7, 8 (normal) and 3.4, 6.6, 9.5 (fraud) | | |

## My practice functions
| Function | Passes its test? | One thing that was hard |
|---|---|---|
| class_weights | | |
| smote | | |
| random_oversample | | |
| tomek_links | | |
| best_f1_cut | | |
| inside_folds | | |
| leaky_columns | | |

## The ladder (payments, validation rows)
| Version | Recall | Precision | F1 | PR-AUC | What I think |
|---|---|---|---|---|---|
| V0 always "no fraud" | | | | | |
| V1 logistic regression | | | | | |
| V2 + class weights | | | | | |
| V3 + SMOTE inside CV | | | | | |
| V4 V1 + tuned cut | | | | | |

## Leakage tests
| Test | Score with the leak | Score without the leak | Is it a big lie? |
|---|---|---|---|
| SMOTE before CV (forest, F1) | | | |
| scaling before the split (churn, PR-AUC) | | | |
| selecting columns before CV (noise, accuracy) | | | |
| a column known only after the outcome (PR-AUC) | | | |

## Final task (4 sentences)
1.
2.
3.
4.

## One thing I learned

## One thing that is still not clear
