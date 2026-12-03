# Day 39 — My results

## My detectors on the real validation rows (labels used only to measure)
| Detector | AUC | AP | Precision@k (k = number of attacks) |
|---|---|---|---|
| z-score | | | |
| robust z-score | | | |
| Isolation Forest | | | |
| LOF | | | |

## Injected anomalies (60 spikes and 60 corners): how many are in the top 120?
| Detector | Spikes | Corners |
|---|---|---|
| z-score | | |
| Isolation Forest | | |
| LOF | | |

## My alert budget
| Contamination | False alarms among the normal validation rows | Corners found |
|---|---|---|
| | | |

## My improve ladder (precision, recall and F1 of the alerts on the validation rows)
| Version | Alerts | Precision | Recall | F1 |
|---|---|---|---|---|
| V1 z-score | | | | |
| V2 robust z-score | | | | |
| V3 Isolation Forest | | | | |
| V4 rule + model | | | | |

## My service
- [ ] `test_create_app` passes
- [ ] I started the server and tried `POST /score` in the browser at `/docs`

## Final task (4 sentences)
1.
2.
3.
4.

## One thing I learned

## One thing that is still not clear
