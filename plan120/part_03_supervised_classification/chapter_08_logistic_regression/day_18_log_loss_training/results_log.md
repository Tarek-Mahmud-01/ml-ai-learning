# Day 18 — My results

## Log loss by hand and in code
| Example | By hand | My `log_loss` | scikit-learn `log_loss` |
|---|---|---|---|
| y = 1, 0, 1, 1 and p = 0.9, 0.2, 0.6, 0.3 | | | |
| the final task (3 rows) | | | |

## Entropy, cross-entropy and KL
| Truth p | Belief q | H(p) | H(p, q) | KL(p‖q) |
|---|---|---|---|---|
| (0.9, 0.1) | (0.5, 0.5) | | | |
| (0.9, 0.1) | (0.8, 0.2) | | | |

## My training from scratch (validation rows, 85)
| Version | α or C | Train loss | Validation loss | Right (of 85) |
|---|---|---|---|---|
| baseline: always the training share | | | | |
| V1 raw numbers | | | | |
| V2 scaled | | | | |
| V3 scaled, tuned α | | | | |
| V4 scaled, L2 penalty | | | | |
| scikit-learn, same C | | | | |

Does my model match scikit-learn within 1%? (largest gap in probability: )

## Final task (by hand)
1.
2.
3.
4.

## One thing I learned

## One thing that is still not clear
