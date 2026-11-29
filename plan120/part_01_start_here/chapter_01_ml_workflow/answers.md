# Day 1 — Answers

> Stop. Did you try first? Write or speak your own answer, then compare.
> Your words may be different. What matters is the idea.

## Think and discuss: short notes
- **Salary from salary rules:** not ML. The rule is known, so write the rule.
- **Classification version:** "Will this patient's score be above a limit chosen with a doctor: yes or no?"
- **"I want 100% accuracy":** Real data has things we do not measure, so we cannot promise that. Ask which
  mistake hurts most, what is done today, and what level would be useful.
- **`medicine_started_after_check`:** drop it. It is not known at the moment of prediction.
- **`patient_id`:** not a feature. It is a name written as a number. A model may memorize it.
- **Blood pressure 0:** it is not missing, but it is impossible. It is probably a hidden "missing" code.
- **Fill with the mean of all rows:** yes, it is leakage. The effect may be small, but the rule is the same:
  compute the mean on train only.
- **Baseline for tomorrow's sales:** "same as today" or "same as the same weekday last week" is often much
  stronger than the mean of all days.
- **99% normal payslips:** "always say normal" gets 99% accuracy and finds no wrong payslip.
- **Errors 2,2,2,2:** MAE 2, RMSE 2. **Errors 0,0,0,8:** MAE 2, RMSE 4.
- **Multiply by 10:** MAE and RMSE become 10 times bigger. MSE becomes 100 times bigger.
- **50 million rows by month:** use SQL in the database, then bring only the small result into pandas.
- **RMSE 74.9 against 75.30:** do not celebrate. The difference is far smaller than the change between splits.
- **RMSE 2.1:** check for leakage first (a copy of the target, a future column, the same rows in train and
  validation).

## Practice A: on paper
Mean = 500 / 5 = **100**. Median = **80**.

| y | error from 100 | error from 80 |
|---|---|---|
| 40 | −60 | −40 |
| 60 | −40 | −20 |
| 80 | −20 | 0 |
| 100 | 0 | 20 |
| 220 | 120 | 140 |

| Prediction | MAE | MSE | RMSE |
|---|---|---|---|
| mean 100 | 240/5 = **48** | 20000/5 = **4000** | **63.25** |
| median 80 | 220/5 = **44** | 22000/5 = **4400** | **66.33** |

The median wins on MAE. The mean wins on RMSE. The value 220 pulls the mean up. This reduces the largest
error, which matters a lot after squaring.

## Practice D: the four bugs
1. **Scaling before the split.** The mean and standard deviation use the test rows (leakage).
   Fix: split first, compute them on train, then apply the same numbers to the other parts.
2. **No `random_state`.** Each run gives a different split. Fix: set it and write it down.
3. **`baseline = y.mean()`** uses all targets, including test. Fix: `y_train.mean()`.
4. **`k` is chosen on the test set,** so the final score is too hopeful. Fix: make a validation set (or use
   cross-validation inside train), choose `k` there, and use test once.

(The loop also never saves `best_score`, so the code would not run as written.)

## Practice E: one good example
- **Questions:** What happens to a flagged payslip? When must the check finish? What does "wrong" mean? How are
  errors found today? How many flags can the team check each month?
- **Specification:** *Before salary approval each month, use data known at that time to rank payslips that may
  be wrong. An HR officer checks the top ones. The method must find more real errors than the current checks,
  with a number of flags that the team can handle. A person makes every change.*
- **Data map:** `basic_salary`, `days_present`, `overtime_hours`, `deductions`, `last_month_net`,
  `joining_date`. Not allowed: `correction_made_after_payment` (known later).
- **No-ML baseline:** rules, such as "net pay below zero" or "net pay changed by more than a limit from last
  month with no recorded reason".
- **Cost:** a missed wrong payment costs money and trust. Too many false flags make people ignore the system.
  Ask the business to give numbers for both.
- **Split:** by time. Train on earlier months and validate on later months.

## Interview answers

### Level 1
1. **ML:** a computer learns a rule from examples. In normal programming, a person writes the rule.
2. **Regression** predicts a number. **Classification** predicts a group.
3. **Train** fits the model, **validation** helps us choose, and **test** gives a final check on data that did
   not affect our choices.
4. **Baseline:** a simple method. It gives the score to beat and helps us find bugs.
5. **MAE:** average size of the errors. **MSE:** average of the squared errors. **RMSE:** square root of MSE,
   in the target's unit.

### Level 2
6. **RMSE** when big misses are much more costly. **MAE** when cost grows evenly with the error size, or when
   rare extreme values should not control the result. The business cost decides.
7. **Leakage:** training uses information that it should not have. Examples: a column created after the
   outcome; scaling or choosing features before the split.
8. A seed makes the run **repeatable**. It does not make the result more correct. A lucky seed is still luck,
   so check several splits.
9. It must be known at the moment of prediction, have a stable meaning, be allowed by law and policy, and not
   be a copy of the target.
10. Otherwise the filled value contains information from validation and test rows.

### Level 3
11. Chance in a small split; easier or less spread-out validation rows; regularization or dropout that is active
    only in training; or a problem such as duplicate rows in both parts. Check several splits.
12. Compare real inputs with training inputs (types, units, ranges, missing values). Check that every feature is
    available at prediction time. Check that the same preparation code runs in both places. Check how the split
    was made. Check whether the world changed. Study real errors by group and date.
13. Split by **time** if you predict future months. If the system must also work for new employees, keep each
    employee in only one part, and test that case too.
14. Accuracy (share of exact matches) does not fit a number prediction well. Agree on a rule such as "RMSE below
    X" or "90% of predictions within ±Y", where X or Y come from the business need. Show the baseline.
15. Check the change over many splits or with cross-validation, look at the groups, and compare the gain with the
    cost of a more complex model. It may be only chance.

### Level 4
16. See section 7.7: `L(c) = spread + (ȳ − c)²`. The first part is fixed, and the second is smallest (zero)
    at `c = ȳ`.
17. When `c` moves right, the total grows once for each value on the left and falls once for each value on the
    right. The slope is (number on the left − number on the right) / n. It changes sign at the median. With an
    even count, the slope is zero between the two middle values, so every point there is a minimum.
18. The proof is about the rows used to compute the number. Validation is a different sample, with its own mean.
    On validation, the best constant would be the validation mean, which we are not allowed to use.
19. **No.** Let `aᵢ = |eᵢ|`. The variance of `a` cannot be negative: `mean(a²) − mean(a)² ≥ 0`. So
    `mean(a²) ≥ mean(a)²`, and after the square root, `RMSE ≥ MAE`. They are equal only when all error sizes
    are the same.
20. The test set became a validation set. Your choices have adapted to it, so its score is too hopeful. Say so
    honestly, and get new unseen data (for time data, a newer period) for the final check.
21. Not automatically. Find out whether it is a data mistake (fix it at the source), a real but rare case (keep
    it, and maybe treat it with care), or outside the scope of the model (write down the rule). Never delete a
    row only to improve the score. Record what you did.
22. Feature selection or tuning used the validation rows (leakage), or the model was lucky after very many
    tries. Redo every step inside the training part, use repeated or nested cross-validation, and compare with
    the baseline. Section 5 shows this with pure noise.
