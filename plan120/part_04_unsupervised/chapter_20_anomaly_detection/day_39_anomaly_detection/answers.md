# Day 39 — Answers

**Open this only after you try.**

## Quick checks

| Section | Answer |
|---|---|
| 1 | **Precision = 10 ÷ 50 = 0.2** (10 of the 50 alerts are real). **Recall = 10 ÷ 20 = 0.5** (the detector found half of the real anomalies). |
| 2 | Yes. The anomalies are a common, repeated pattern, so a detector that learns "usual" from the rows can learn the attack as usual (K-Means, a mixture and LOF all did). Remove the known pattern from the training rows, or use robust statistics. |
| 3 | The std is bigger: the mean is 22 and the std is about 39, while the MAD is `1.4826 × 1` = 1.48. I would trust the **MAD**: one outlier (100) pulls the mean and the std, but not the median and the MAD. |
| 4 | It is the **average path of a row alone in a tree of 2 rows**: one cut separates them. A leaf with 2 identical rows is not cut any more, so we add `c(2) = 1` to the depth, as if they were cut once. |
| 5 | The rows have the **same density as their neighbours**: no point stands in a thinner area. There is no local outlier (or all the anomalies are in dense groups and hide each other). |
| 6 | `nu = 0.01`: it is about the share of rows outside the boundary. (Then check how many alerts that gives.) |
| 7 | **No, it is not useless: it is inverted.** An AUC of 0.04 is an AUC of 0.96 when the score is turned around. The attacks are the most "usual" rows for a mixture, because they form a dense group. But with no labels you could not know that you must turn it around, so the real lesson is the cause: a detector that learns "usual" from data learns a common anomaly as usual. |
| 8 | Each column of a corner row is only slightly unusual, so every |z| is small (on average about 1.6 for `src_bytes` and 2.5 for `dst_bytes`). The z-score looks at **one column at a time**. The combination is rare, and only a multi-column method sees that. |
| 9 | `contamination = 20 ÷ 10,000 = 0.002` (0.2%). It is an alert budget. Check on injected examples what it finds, and what it misses. |
| 10 | **The rule is blind to every kind it was not written for**: the injected spikes and corners are below its limit, so it finds none of them. The model adds some false alarms, but it is the only part that can find a new kind. |
| 11 | **No.** It shows that the model finds the `back` kind (a very big request, the kind the rule was written for). We have no test attack of another kind. The injection test is our only evidence for new kinds, and the injected rows are made up. |
| 12 | So that the person who reads the alert knows **why** it was raised. A rule that fired is a clear reason ("the request is above the limit"). A model score alone is a number that nobody can check. |

## Final task (example answer)
1. `contamination` is the share of rows that will be flagged, not the number of anomalies. If the real anomaly rate is 0.3% or 5%, setting 1% gives too many false alarms or misses most of them.
2. I would ask how many alerts a person can read in a day and how costly a miss is, then pick the threshold from the table of false alarms against injected anomalies found.
3. I would inject made-up anomalies of the kinds I fear into held-out normal rows, and count how many are in the top alerts. A detector that finds none of them is not ready.
4. False alarms are real but unusual events. A few are the price of any detector, and I would add context rules and ask the people who close alerts to tell us which kinds to ignore.

## Practice code
Try each function first. If you are stuck, ask the coach for **a hint**.
