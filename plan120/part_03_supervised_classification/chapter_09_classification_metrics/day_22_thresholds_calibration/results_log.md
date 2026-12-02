# Day 22 — My results

[← Day page](README.md)

## By hand: the 10 customers (costs 20 and 200)
| Threshold | FP | FN | Cost |
|---|---|---|---|
| nobody | | | |
| 0.9 | | | |
| 0.5 | | | |
| 0.2 | | | |

Brier score of the 10 customers:

## The improve ladder (forest, validation rows)
| Version | Threshold | FP | FN | Cost | Brier |
|---|---|---|---|---|---|
| V0 nobody leaves | | | | | |
| V1 forest at 0.5 | | | | | |
| V2 forest at the best threshold | | | | | |
| V3 calibrated, formula threshold | | | | | |

Which version do I keep, and why?

## Calibration
| Model | Mean score | Real share | Brier before | Brier after (sigmoid) |
|---|---|---|---|---|
| random forest | | | | |
| logistic, balanced | | | | |

## The checkpoint (test rows, used once)
| Decision | FP | FN | Cost |
|---|---|---|---|
| nobody leaves | | | |
| threshold 0.5 | | | |
| formula threshold | | | |

API tests: how many pass? What did I change?

## My own functions
| Function | Passes the tests? | What was hard |
|---|---|---|
| expected_cost | | |
| cost_threshold | | |
| best_threshold | | |
| brier_score | | |
| calibration_table | | |
| expected_calibration_error | | |

## Final task (5 sentences)
1.
2.
3.
4.
5.

## One thing I learned

## One thing that is still not clear
