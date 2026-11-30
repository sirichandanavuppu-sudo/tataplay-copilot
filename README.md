# tataplay-copilot

## Overview

A capstone project that uses synthetic Tata Play data to predict subscriber cancellations, estimate revenue at risk, and help support teams classify tickets and answer policy questions.

## Reproduce

Run these numbered commands in PowerShell from the repository folder using Python 3.12.

1. Create a virtual environment with `py -3.12 -m venv .venv`.
2. Install dependencies with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
3. Generate the data with `.\.venv\Scripts\python.exe generate_data.py`.
4. Audit the raw data with `.\.venv\Scripts\python.exe audit_data.py`.
5. Clean the data with `.\.venv\Scripts\python.exe clean_data.py`.
6. Create the SQLite database and run the SQL queries with `.\.venv\Scripts\python.exe build_database.py`.
7. Train and evaluate the churn models, then save the selected pipeline and test scores with `.\.venv\Scripts\python.exe train_churn.py`.
8. Build the subscriber segments with `.\.venv\Scripts\python.exe segment_subscribers.py`.
9. Train the spend models and build the priority list with `.\.venv\Scripts\python.exe train_spend.py`.
10. Run the offline chat client demonstrations with `.\.venv\Scripts\python.exe demo_llm_client.py`.
11. Compare the three ticket classification prompts and save the results with `.\.venv\Scripts\python.exe classify_tickets.py`.
12. Extract and validate ticket records with `.\.venv\Scripts\python.exe extract_tickets.py`.
13. Evaluate policy retrieval and grounded answers with `.\.venv\Scripts\python.exe policy_assistant.py`.
14. Generate and validate the 15 retention briefs with `.\.venv\Scripts\python.exe copilot.py`.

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

I would use `ROW_NUMBER() = 1` to select exactly one top spender per city,
breaking ties by `subscriber_id`, because `RANK() = 1` and `DENSE_RANK() = 1`
both return multiple subscribers when the highest total is tied.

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

I used 12 numeric features and 4 categorical features:

- Numeric: `tenure_months`, `age`, `add_on_count`, `monthly_recharge_inr`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched`, `support_calls_90d`, `n_success_6m`, `n_failed_6m`, `recency_days`
- Categorical: `city`, `plan_id`, `payment_mode`, `auto_renew`

From recharge history through March 31, 2026, I computed `n_success_6m`, `n_failed_6m`, and `recency_days`. The 76 subscribers with no successful recharge had a missing recency value.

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

## Part C

### Choosing the number of segments

I standardized tenure in months, weekly viewing hours, and monthly recharge
amount for all 2,400 subscribers before running K-means.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

Inertia is lower at K=8 because more centers let subscribers sit closer
to their assigned centers. K=2 has the highest silhouette here because the
two broad groups are better separated relative to how spread out they are.
I chose K=4 because the gains in inertia get smaller after four groups,
the silhouette scores for K=3 to K=5 are close, and four groups give the
business enough detail to consider different actions.

### Segment profiles and recommended actions

| ID | Segment | Subscribers | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---:|---|---:|---:|---:|---:|---:|---|
| 0 | Budget Viewers | 593 | 23.583 | 7.077 | 301.325 | 22.4% | Help subscribers find low-cost packs that suit what they watch. |
| 1 | Established Regulars | 543 | 34.162 | 22.239 | 559.727 | 13.4% | Recommend content already included in their plan. |
| 2 | Premium | 480 | 34.202 | 33.639 | 942.323 | 10.6% | Prioritize resolving service issues to maintain their viewing experience. |
| 3 | At-Risk | 784 | 6.316 | 14.851 | 513.508 | 32.8% | Offer an early check-in to help resolve setup or recharge issues. |

The segment IDs are labels with no order. Premium has the highest mean
monthly recharge, and At-Risk has the highest churn rate. I used churn only
to describe the groups after clustering. The four profiles support distinct
actions for budget viewers, established regulars, heavy premium viewers,
and newer subscribers with higher churn.

### Assigning a new subscriber

The new subscriber has 4 months of tenure, watches 15 hours per week, and
recharges INR 520 per month. I subtracted the fitted mean and divided by the
fitted standard deviation for each feature. The scaled inputs were
`[-1.2063, -0.3226, -0.1429]` in tenure, viewing, and recharge order.

| Segment ID | Scaled centroid | Euclidean distance |
|---:|---|---:|
| 0 | `[0.0734, -1.0834, -0.9806]` | 1.7083 |
| 1 | `[0.7629, 0.3727, 0.0075]` | 2.0937 |
| 2 | `[0.7673, 1.4673, 1.4749]` | 3.1170 |
| 3 | `[-1.0560, -0.3379, -0.1667]` | 0.1529 |

For each centroid, I squared the three differences, added them, and took
the square root. Segment 3 (At-Risk) had the smallest distance, and
`KMeans.predict()` also returned segment 3.

### Viewing correlations and spend prediction

| Viewing feature | Weekly hours | HD hours | Sports hours | Channels watched |
|---|---:|---:|---:|---:|
| Weekly hours | 1.000 | 0.979 | 0.947 | 0.938 |
| HD hours | 0.979 | 1.000 | 0.927 | 0.921 |
| Sports hours | 0.947 | 0.927 | 1.000 | 0.891 |
| Channels watched | 0.938 | 0.921 | 0.891 | 1.000 |

Five pairs had absolute correlation above 0.90: weekly hours and HD hours
(0.979), weekly hours and sports hours (0.947), weekly hours and channels
watched (0.938), HD hours and sports hours (0.927), and HD hours and
channels watched (0.921).

I trained the spend models using only subscribers who stayed, because their
next-cycle recharge amounts were available. The split had 1,508 training
rows and 378 test rows. I scaled features inside each pipeline and tuned
Ridge and Lasso using five-fold cross-validation on the training set.

| Model | Best alpha | Mean CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| Linear regression | N/A | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

Lasso set `tenure_months`, `hours_watched_per_week`, and `channels_watched`
to exactly zero. Several viewing features carry similar information,
so keeping all of them adds little predictive value. Lasso penalizes
nonzero coefficients and can keep some of those correlated features
while setting redundant ones to zero.

Across five 80% samples of the training set, the population standard
deviation of the standardized weekly viewing coefficient was 1.9451 for
linear regression and 0.8955 for Ridge with alpha 30. Ridge made the
coefficient more stable. With correlated features, a model can predict
well even when the coefficient of an individual feature changes
substantially across samples.

### Revenue at risk

I used the best Ridge model (alpha 0.01) to estimate the next recharge
amount for all 480 Part B test subscribers, including those who cancelled.
For each subscriber, I multiplied the churn probability by the predicted
recharge amount and saved the 15 highest results.

| Result | Value |
|---|---:|
| Subscribers scored | 480 |
| Subscribers on the priority list | 15 |
| Total estimated revenue at risk for the top 15 (INR) | 8,716.53 |
| Top 15 subscribers who actually cancelled | 12 |

`outputs/retention_priority.csv` contains the subscriber ID, churn
probability, predicted next recharge, revenue at risk, segment name,
and actual churn outcome for each of the 15 subscribers.

This list illustrates the method using test subscribers whose outcomes
are already known, so it does not measure performance on future subscribers.

## Part D

### Chat API client

| Check | Result |
|---|---|
| Request without Authorization | HTTP 401 |
| Request to the wrong URL | HTTP 404 |
| Request with `max_tokens=3` | `finish_reason` was `length` |
| Asked “What is my name?” alone | I do not know your name. |
| Asked with the earlier messages included | Your name is Asha. |
| 30 client requests after reset | 3 rate limits recovered, 33 total calls to `post` |

The client uses `mock_llm.py` by default. It retries only HTTP 429,
with up to three waits of 0.05, 0.10, and 0.20 seconds. It logs a warning
when the reply is cut short.

Optional live mode uses `requests` when `LLM_MODE=live` and reads the
key from `OPENROUTER_API_KEY`. All reported results use the offline mock.

### Ticket classification

I compared three prompts on 146 readable tickets. The few-shot prompt
included 13 labeled examples. I reset the mock before each run.

| Prompt | Valid labels | Correct | Accuracy | Recovered rate limits |
|---|---:|---:|---:|---:|
| Weak | 0 of 146 | 0 of 146 | 0.00% | 18 |
| Strong zero-shot | 146 of 146 | 123 of 146 | 84.25% | 18 |
| Few-shot | 146 of 146 | 142 of 146 | 97.26% | 18 |

The weak prompt produced explanatory sentences, so none matched the
required label format. The classifier saved the zero-shot and few-shot
labels to `outputs/ticket_classification.csv`.

| Ticket | Text | Correct label | Few-shot label |
|---|---|---|---|
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

All four tickets mention two possible intents. I would tell the model
to prioritize the action the subscriber is asking for and recognize when
they explicitly say they do not want an action. I would also add labeled
examples of mixed and negated intents, then test on fresh tickets.

A reasoning prompt can justify its extra token cost when the model has
to weigh several conditions or interpret conflicting evidence. This
classifier has four fixed labels and the few-shot prompt already reaches
97.26%, so a longer reasoning response adds little value to this task.

### Validated ticket extraction

Pydantic converted the urgency string `"3"` to the integer `3`.
It rejected urgency `9` with `less_than_equal` on the `urgency` field
and category `"refund"` with `literal_error` on the `category` field.

| Outcome | Tickets |
|---|---:|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Valid after two retries | 0 |
| Sent to manual review | 4 |
| Total | 150 |

| First-attempt failure | Tickets |
|---|---:|
| Invalid JSON wrapped in chatty prose | 12 |
| Invalid JSON from unreadable tickets | 4 |
| Valid JSON with an invalid category | 10 |
| Valid JSON with urgency outside 1–5 | 6 |
| Total | 32 |

The client recovered from 23 rate limits. Of the 146 valid records,
31 requested a refund and 75 had no subscriber ID in the extracted record.

The manual-review tickets were `T0018`, `T0059`, `T0104`, and `T0141`.
In production, I would send these to a support agent with the original
ticket and validation error so the agent could request clearer details.

The script saved all 150 results to `outputs/ticket_extractions.jsonl`.

### Policy retrieval

I used Chroma with cosine distance and
`SentenceTransformerEmbeddingFunction` with `all-MiniLM-L6-v2`.
The index used 400-character chunks with 60 characters of overlap.

| Policy file | Chunks |
|---|---:|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |
| Total | 13 |

| Retrieval result | Value |
|---|---:|
| Correct file in the top 3 | 12 of 12 |
| Correct file at rank 1 | 12 of 12 |
| Keyword baseline correct at rank 1 | 9 of 12 |
| Answerable top-1 similarity range | 0.334 to 0.637 |
| Answerable mean top-1 similarity | 0.514 |
| Unanswerable top-1 similarity range | -0.047 to 0.304 |

| Unanswerable question | Top-1 similarity |
|---|---:|
| Who won the cricket world cup final? | 0.069 |
| Give me a recipe for paneer butter masala. | -0.047 |
| Does the company offer a student discount? | 0.295 |
| Is international roaming available on the mobile app? | 0.304 |

Meaning-based search can connect phrases such as “cheaper pack” and
“downgrade” even when the question and policy use different words.
The international roaming question came closest to passing, likely
because “mobile app” sounds related to the service even though the
policies do not cover roaming.

I chose 0.3188 as the midpoint between the highest unanswerable score
and the lowest answerable score. The gap is only about 0.030, leaving
roughly 0.015 on each side of the cutoff. A different embedding build
could move a borderline question across it.

### Grounded answers and chunk size

The grounded assistant included the expected fact in 12 of 12 answerable
questions. All 4 unanswerable questions were below the similarity cutoff
and received the fallback without a model call.

All 16 ungrounded requests returned the same invented reply: “As of my
last update, this is usually processed within 3 working days and the fee
is typically INR 500.”

| Chunk size / overlap | Chunks | Expected fact in top 3 chunks | Grounded answers with the expected fact |
|---|---:|---:|---:|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | 25 | 11 of 12 | 8 of 12 |

Smaller chunks can split a policy rule from the condition that explains
when it applies. Even when a retrieved chunk contains the expected fact,
the missing surrounding text can make the model pick a different sentence.

I saved all 16 evaluation rows to `outputs/rag_eval.csv`.

### Retention Copilot

I generated 15 briefs from the Part C priority list. For each subscriber,
I read tenure and failed recharges from SQLite, rebuilt the Part B
features, and re-scored the subscriber with the saved churn model.
All 15 probabilities matched the saved scores to four decimal places.
All 15 briefs passed validation and cited `retention_offers_policy.txt`.

| Risk band | Churn probability | Briefs |
|---|---|---:|
| High | 0.40 or higher | 14 |
| Medium | At least 0.20 and below 0.40 | 1 |
| Low | Below 0.20 | 0 |

The rules are applied in the order shown.

| Condition | Recommended action | Briefs |
|---|---|---:|
| High risk and at least 3 failed recharges | Auto-renew setup call and a 7-day grace extension | 4 |
| Otherwise High risk with tenure of at least 12 months | 15 percent loyalty discount on the next three recharges | 4 |
| Otherwise High risk | Free add-on pack for 2 months | 6 |
| Medium or Low risk | Keep monitoring the account without a retention offer | 1 |

`TP01015` was High in this run because its churn probability was 0.4021.
I saved the subscriber facts and validated briefs to
`outputs/retention_briefs.jsonl`.

## Limitations and Next Steps

- The subscribers, tickets, and policies are synthetic. Before using
  this approach in practice, evaluate it on approved real data.
- Churn is measured over one month. Test on later months to see whether
  model performance and the cost-based threshold hold up over time.
- The spend model learns from subscribers who stayed. Estimates for
  subscribers who left assume their spending would be comparable if they
  stayed, and their hypothetical recharge cannot be checked directly.
- The priority list uses test subscribers with known outcomes. Evaluate
  it on a future cohort before using it to guide outreach.
- The deterministic mock covers a narrow set of responses. Test a
  production model on more varied tickets and policy questions before use.
- The retrieval cutoff has only about 0.015 of margin on either side in
  this evaluation. Validate it on a larger, separate set of questions.