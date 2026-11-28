# tataplay-copilot

## Overview

A capstone project that uses synthetic Tata Play data to predict subscriber cancellations, estimate revenue at risk, and help support teams classify tickets and answer policy questions.

## Reproduce

Run these numbered commands in PowerShell from the repository folder using Python 3.12.

1. Create a virtual environment with `py -3.12 -m venv .venv`.
2. Install dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
3. Generate the data with `.\.venv\Scripts\python.exe generate_data.py`.
   The final line should be `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.
4. Audit the raw data with `.\.venv\Scripts\python.exe audit_data.py`.
5. Clean the data with `.\.venv\Scripts\python.exe clean_data.py`.
6. Create the SQLite database and run the SQL queries with `.\.venv\Scripts\python.exe build_database.py`.
7. Train and evaluate the churn models, then save the selected pipeline and test scores with `.\.venv\Scripts\python.exe train_churn.py`.

## Part A

### Raw data audit

I ran `audit_data.py` on the original CSV files before cleaning them.

| File | Rows | Columns | Exact duplicate rows | Distinct IDs |
|---|---:|---:|---:|---:|
| subscribers.csv | 2,415 | 17 | 15 | 2,400 |
| recharges.csv | 13,055 | 6 | 60 | 12,995 |

#### Subscriber columns

| Column | Data type | Missing count | Missing percent |
|---|---|---:|---:|
| subscriber_id | str | 0 | 0.00% |
| city | str | 0 | 0.00% |
| plan_id | str | 0 | 0.00% |
| tenure_months | int64 | 0 | 0.00% |
| age | float64 | 99 | 4.10% |
| payment_mode | str | 116 | 4.80% |
| auto_renew | str | 0 | 0.00% |
| add_on_count | int64 | 0 | 0.00% |
| monthly_recharge_inr | int64 | 0 | 0.00% |
| hours_watched_per_week | float64 | 0 | 0.00% |
| hd_hours_per_week | float64 | 0 | 0.00% |
| sports_hours_per_week | float64 | 0 | 0.00% |
| channels_watched | int64 | 0 | 0.00% |
| support_calls_90d | int64 | 0 | 0.00% |
| closure_request_logged | str | 0 | 0.00% |
| next_cycle_recharge_inr | float64 | 516 | 21.37% |
| churned | int64 | 0 | 0.00% |

#### Recharge columns

| Column | Data type | Missing count | Missing percent |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.00% |
| subscriber_id | str | 0 | 0.00% |
| recharge_date | str | 0 | 0.00% |
| amount_inr | str | 0 | 0.00% |
| status | str | 0 | 0.00% |
| channel | str | 0 | 0.00% |

#### Other audit checks

| Check | Count |
|---|---:|
| Subscriber ages outside 10–100 | 6 |
| Distinct raw city spellings | 22 |
| Distinct raw auto-renew spellings | 6 |
| Recharge amounts that were not plain numbers | 366 |
| Distinct raw recharge status spellings | 6 |
| Recharges with no matching subscriber ID | 10 |

### Clean subscribers

I removed 15 exact duplicate rows, leaving 2,400 subscribers. I standardized
892 city values by trimming spaces, ignoring case, and mapping alternate names
such as Bangalore to Bengaluru. I standardized 695 auto-renew values to Yes
or No and turned 6 ages outside 10–100 into missing values.

The clean file has 104 missing ages and 114 missing payment modes. I left
these blank so Part B can learn how to fill them using only training data.
A total of 514 subscribers cancelled (21.42%).

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |

| Auto-renew | Subscribers |
|---|---:|
| No | 1,355 |
| Yes | 1,045 |

### Clean recharges and plans

I removed 60 exact duplicate recharge rows and 10 rows whose subscriber ID
did not exist in the subscriber table. I converted status values to lowercase,
changing 5,099 values. I rebuilt 364 nonnumeric amounts using the matching
subscriber's monthly recharge amount and parsed all 12,985 recharge dates.

| Recharge status | Rows |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |
| Total | 12,985 |

Successful recharges totaled INR 6,457,573. I copied `plans.csv` unchanged.
I left missing subscriber values blank so that Part B can learn how to fill
them from the training data only.

### SQLite query results

I loaded the three cleaned CSVs into `data/tataplay.db` as the `subscribers`,
`recharges`, and `plans` tables. I ran the queries in `sql/queries.sql` using
`python build_database.py`.

#### Q1 — Revenue by plan

| Plan | Total revenue (INR) | Average successful recharge (INR) | Distinct subscribers |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A separate pandas `groupby` confirmed the Premium row: INR 1,471,199 total,
INR 860.35 per successful recharge, and 339 distinct subscribers.

#### Q2 — Subscribers with no successful recharge

76 subscribers had no successful recharge, including 68 with zero months of
tenure.

An `INNER JOIN` would keep only subscribers with a matching successful
recharge, so all 76 would disappear. The `LEFT JOIN` keeps those subscribers
and lets us find them by checking for a `NULL` recharge ID.

#### Q3 — Top spenders in each city

| City | Subscribers with RANK = 1 | Subscribers with ROW_NUMBER = 1 |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

First four rows for Kolkata:

| Subscriber | Total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

I used `RANK() = 1` to include every tied top spender. `DENSE_RANK() = 1`
returns the same top spenders and differs at later positions, while
`ROW_NUMBER() = 1` picks only one subscriber per city.

#### Q4 — Running total for TP00010

| Recharge ID | Date | Amount (INR) | Running total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

TP00010 had five successful recharges, totaling INR 2,490.

## Part B

### Problem framing

| Question | Answer |
|---|---|
| What decision does the prediction support? | Which subscribers should the retention team contact before they cancel? |
| Who acts, and what do they do differently? | The retention team contacts subscribers flagged as likely to cancel and considers an eligible offer. |
| What is the exact target column? | `churned`. A value of `1` means the subscriber cancelled in April 2026. A value of `0` means they stayed. |
| Is the target a number or a category? | A category with two possible outcomes, stored as 0 or 1. |
| What does a wrong prediction cost? | Missing a subscriber who cancels costs INR 1,200. Offering a deal to someone who would have stayed costs INR 300. |

Of the 2,400 subscribers, 514 cancelled (21.42%).

### Features, split, and leakage

I used 12 numeric features and 4 categorical features. From recharge history
through March 31, 2026, I computed successful recharge count, failed recharge
count, and days since the last successful recharge. The 76 subscribers with
no successful recharge had a missing recency value.

| Set | Subscribers | Churners |
|---|---:|---:|
| Training | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

The training set fits the pipelines, the validation set compares models and
selects alert thresholds, and the test set is used for final evaluation
after those choices are locked.

| Random forest experiment | Validation accuracy | Validation churn F1 |
|---|---:|---:|
| Without leakage | 0.823 | 0.514 |
| With leakage | 0.983 | 0.961 |

`closure_request_logged` was recorded while the subscriber was leaving, and
`next_cycle_recharge_inr` was known only after the next cycle. The leaky
model cannot be used for a March 31 prediction because those inputs would
be unavailable at that time.

### Preprocessing

I filled numeric blanks with training medians and scaled the numeric
columns. I filled categorical blanks with the most frequent training value
and one-hot encoded the categories.

| Check | Result |
|---|---:|
| Output columns | 31 |
| Training median age | 38.0 |
| Training mean tenure in months | 22.65 |
| Full-data mean tenure in months | 22.46 |

The means differ because the scaler learned from the training subset, which
has a slightly different mix of subscribers. I confirmed in code that the
transformed training data has no missing values.

### Baseline, model comparison, and overfitting

| Model | Training accuracy | Validation accuracy | Validation precision | Validation recall | Validation churn F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline (always predicts stays) | — | 0.785 | — | — | 0.000 |
| Logistic regression | — | 0.833 | 0.646 | 0.495 | 0.560 |
| Unrestricted decision tree | 1.000 | — | — | — | 0.459 |
| Default random forest | 1.000 | — | — | — | 0.514 |

The majority baseline achieved 0.785 accuracy because most subscribers
stayed. It caught zero churners, giving it a churn F1 of 0.000.

| Tree max_depth | Training accuracy | Validation churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

After depth 6, training accuracy kept rising while validation F1 stayed
below its peak, showing that the deeper trees fit the training data better
but caught churn less effectively on unseen rows. A greedy tree chooses the
best split at each step on the rows it has, so deep branches can learn
patterns specific to small groups in the training data.

### Cross-validation

I used five stratified folds with shuffling and `random_state=42`.
Both grid searches scored churn-class F1 using only the training rows.

| Model | Settings tried | Cross-validation fits | Best parameters | Mean CV F1 | Standard deviation |
|---|---:|---:|---|---:|---:|
| Logistic regression | 5 | 25 | `C=100` | 0.507 | 0.035 |
| Random forest | 45 | 225 | `max_depth=8`, `max_features=5`, `n_estimators=100` | 0.439 | 0.061 |

Logistic regression was more consistent because its F1 varied less across
the five folds. That matters because a model that performs similarly across
different training splits gives the retention team a more dependable estimate
of how it may perform on new subscribers.

### Cost-based alert threshold and final test

I tested thresholds from 0.10 to 0.90 in steps of 0.05 on the validation
set. Each missed churner cost INR 1,200, and each unnecessary offer cost
INR 300.

| Model | Selected threshold | Validation cost (INR) |
|---|---:|---:|
| Logistic regression | 0.20 | 56,400 |
| Random forest | 0.30 | 53,100 |

I selected the random forest because it had the lowest validation cost,
saving INR 3,300 compared with logistic regression on that set. Logistic
regression is easier to explain because its coefficients show the direction
of each feature's association with churn. The random forest's lower
validation cost justified using the more complex model, and its feature
importances can help the retention desk understand which inputs it relies on.

| Test policy | TN | FP | FN | TP | Precision | Recall | Churn F1 | Cost (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression at 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| Random forest at 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| No action | 377 | 0 | 103 | 0 | — | — | — | 123,600 |
| Offer everyone | 0 | 377 | 0 | 103 | — | — | — | 113,100 |

The selected random forest cost 44.4% of no action, below the 60% limit.
Its recall of 0.718 and churn F1 of 0.607 exceeded the minimums of 0.55
and 0.50. Logistic regression had a lower test cost, and the selection
was already fixed before test evaluation.

I fitted and tuned the pipelines using training rows, selected the
thresholds and model using validation rows, and evaluated the fixed
choices on test rows. No imputer, scaler, encoder, or threshold search
saw the test rows.

### Model explanation and saved outputs

| Random forest feature | Importance | What it means for the retention team |
|---|---:|---|
| `numeric__support_calls_90d` | 0.1961 | Recent support call volume was the model's most important input. |
| `numeric__recency_days` | 0.0906 | The model used how long it had been since a subscriber last recharged successfully. |
| `numeric__tenure_months` | 0.0818 | How long someone had been subscribed helped the model estimate churn risk. |
| `numeric__n_success_6m` | 0.0786 | The number of successful recharges helped the model distinguish subscribers with different recharge histories. |
| `numeric__hd_hours_per_week` | 0.0668 | Weekly HD viewing gave the model information about how much a subscriber used the service. |

Random forest importance shows how much the model relied on a feature.
The logistic regression coefficients show the direction of each association
when the other inputs are held fixed.

| Logistic regression feature | Coefficient | Business reading |
|---|---:|---|
| `support_calls_90d` | +1.0747 | More support calls were associated with higher predicted churn risk. |
| `tenure_months` | -0.5112 | Longer tenure was associated with lower predicted churn risk. |
| `n_failed_6m` | +0.2111 | More failed recharges were associated with higher predicted churn risk. |

I saved the selected random forest pipeline to `outputs/churn_model.joblib`.
After reloading it, I verified that it reproduced the original test
probabilities exactly. `outputs/test_scores.csv` contains 480 rows with
the columns `subscriber_id`, `churn_probability`, and `churned`.
