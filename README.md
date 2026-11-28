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
