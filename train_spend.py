import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VIEWING_COLUMNS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    *VIEWING_COLUMNS,
    "support_calls_90d",
]

ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

subscribers = pd.read_csv("data/clean/subscribers.csv")

# Check how closely the viewing features move together.
correlations = subscribers[VIEWING_COLUMNS].corr()
print("\nViewing correlation matrix")
print(correlations.round(3).to_string())

print("\nPairs with absolute correlation above 0.90")
for index, first in enumerate(VIEWING_COLUMNS):
    for second in VIEWING_COLUMNS[index + 1:]:
        correlation = correlations.loc[first, second]
        if abs(correlation) > 0.90:
            print(f"{first} and {second}: {correlation:.3f}")

# Train the spend models using subscribers with a next-cycle recharge.
stayed = subscribers.loc[subscribers["churned"].eq(0)]
X = stayed[SPEND_FEATURES]
y = stayed["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\nSpend split: {len(X_train):,} train / {len(X_test):,} test")

linear = make_pipeline(StandardScaler(), LinearRegression())
linear_cv_r2 = cross_val_score(
    linear, X_train, y_train, cv=5, scoring="r2"
).mean()
linear.fit(X_train, y_train)

ridge_search = GridSearchCV(
    make_pipeline(StandardScaler(), Ridge()),
    {"ridge__alpha": ALPHAS},
    cv=5,
    scoring="r2",
)
ridge_search.fit(X_train, y_train)

lasso_search = GridSearchCV(
    make_pipeline(StandardScaler(), Lasso(max_iter=10000)),
    {"lasso__alpha": ALPHAS},
    cv=5,
    scoring="r2",
)
lasso_search.fit(X_train, y_train)

best_ridge = ridge_search.best_estimator_
best_lasso = lasso_search.best_estimator_

print("\nSpend model comparison")
print("Model | Best alpha | Mean CV R² | Test R² | MAE (INR) | RMSE (INR)")

for name, pipeline, alpha, cv_r2 in [
    ("Linear regression", linear, "N/A", linear_cv_r2),
    ("Ridge", best_ridge, ridge_search.best_params_["ridge__alpha"], ridge_search.best_score_),
    ("Lasso", best_lasso, lasso_search.best_params_["lasso__alpha"], lasso_search.best_score_),
]:
    predictions = pipeline.predict(X_test)
    test_r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print(f"{name} | {alpha} | {cv_r2:.4f} | {test_r2:.4f} | {mae:.2f} | {rmse:.2f}")

lasso_coefficients = pd.Series(
    best_lasso.named_steps["lasso"].coef_,
    index=SPEND_FEATURES,
)
print("\nFeatures with exactly zero Lasso coefficients")
for feature in lasso_coefficients[lasso_coefficients.eq(0)].index:
    print(feature)

# Check how much the weekly viewing coefficient changes across samples.
hours_index = SPEND_FEATURES.index("hours_watched_per_week")
linear_hours_coefficients = []
ridge_hours_coefficients = []

for seed in range(5):
    sample_X = X_train.sample(frac=0.8, random_state=seed)
    sample_y = y_train.loc[sample_X.index]

    sample_linear = make_pipeline(StandardScaler(), LinearRegression())
    sample_ridge = make_pipeline(StandardScaler(), Ridge(alpha=30))
    sample_linear.fit(sample_X, sample_y)
    sample_ridge.fit(sample_X, sample_y)

    linear_hours_coefficients.append(
        sample_linear.named_steps["linearregression"].coef_[hours_index]
    )
    ridge_hours_coefficients.append(
        sample_ridge.named_steps["ridge"].coef_[hours_index]
    )

print("\nWeekly viewing coefficient stability (population standard deviation)")
print(f"Linear regression: {np.std(linear_hours_coefficients, ddof=0):.4f}")
print(f"Ridge (alpha=30): {np.std(ridge_hours_coefficients, ddof=0):.4f}")

test_scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

assert len(test_scores) == 480
assert test_scores["subscriber_id"].is_unique

# Match the test subscribers to their inputs and segment names by ID.
priority = test_scores.merge(
    subscribers[["subscriber_id", *SPEND_FEATURES]],
    on="subscriber_id",
    how="left",
    validate="one_to_one",
).merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one",
)

assert priority[SPEND_FEATURES + ["segment_name"]].notna().all().all()

priority["predicted_next_recharge_inr"] = best_ridge.predict(
    priority[SPEND_FEATURES]
)
priority["revenue_at_risk_inr"] = (
    priority["churn_probability"] * priority["predicted_next_recharge_inr"]
)

output_columns = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned",
]

top_15 = priority.sort_values(
    ["revenue_at_risk_inr", "subscriber_id"],
    ascending=[False, True],
).head(15)[output_columns]

top_15.to_csv("outputs/retention_priority.csv", index=False)

print("\nTop 15 subscribers by revenue at risk")
print(top_15.round(4).to_string(index=False))
print(f"Total revenue at risk: INR {top_15['revenue_at_risk_inr'].sum():,.2f}")
print(f"Actually churned: {top_15['churned'].sum()} of {len(top_15)}")
print("Saved: outputs/retention_priority.csv")