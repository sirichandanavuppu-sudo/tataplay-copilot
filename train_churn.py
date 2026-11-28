import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier
from features import build_features
from sklearn.metrics import confusion_matrix

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
data = build_features(subscribers, recharges)

# First, set aside 20% as the test set.
development, test = train_test_split(
    data,
    test_size=0.20,
    stratify=data["churned"],
    random_state=42,
)

# Then use 25% of the remaining rows for validation.
train, validation = train_test_split(
    development,
    test_size=0.25,
    stratify=development["churned"],
    random_state=42,
)

print("Missing recency_days:", data["recency_days"].isna().sum())
print("Numeric features:", len(NUMERIC_FEATURES))
print("Categorical features:", len(CATEGORICAL_FEATURES))

for name, rows in [("Train", train), ("Validation", validation), ("Test", test)]:
    print(f"{name}: {len(rows):,} rows, {rows['churned'].sum()} churners")

def make_preprocessor(numeric_columns, categorical_columns):
    """Create the steps for preparing numeric and categorical features."""
    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_steps, numeric_columns),
        ("categorical", categorical_steps, categorical_columns),
    ])


y_train = train["churned"]
y_validation = validation["churned"]

for experiment, numeric_columns, categorical_columns in [
    ("Without leakage", NUMERIC_FEATURES, CATEGORICAL_FEATURES),
    (
        "With leakage",
        NUMERIC_FEATURES + ["next_cycle_recharge_inr"],
        CATEGORICAL_FEATURES + ["closure_request_logged"],
    ),
]:
    columns = numeric_columns + categorical_columns
    forest = Pipeline([
        ("preprocess", make_preprocessor(numeric_columns, categorical_columns)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    forest.fit(train[columns], y_train)
    predictions = forest.predict(validation[columns])

    print(f"\n{experiment}")
    print(f"Validation accuracy: {accuracy_score(y_validation, predictions):.3f}")
    print(f"Validation churn F1: {f1_score(y_validation, predictions):.3f}")

    if experiment == "Without leakage":
        clean_forest = forest

preprocessor = clean_forest.named_steps["preprocess"]
numeric_pipeline = preprocessor.named_transformers_["numeric"]
imputer = numeric_pipeline.named_steps["imputer"]
scaler = numeric_pipeline.named_steps["scaler"]

transformed = preprocessor.transform(train[MODEL_FEATURES])
if hasattr(transformed, "toarray"):
    transformed = transformed.toarray()
assert not np.isnan(transformed).any(), "Missing values remain after preprocessing"

print("\nPreprocessing checks")
print("Output columns:", transformed.shape[1])
print("Training median age:", imputer.statistics_[NUMERIC_FEATURES.index("age")])
print(f"Training mean tenure: {scaler.mean_[NUMERIC_FEATURES.index('tenure_months')]:.2f}")
print(f"Full-data mean tenure: {data['tenure_months'].mean():.2f}")
print("No missing values after preprocessing: confirmed")

X_train = train[MODEL_FEATURES]
X_validation = validation[MODEL_FEATURES]


def make_churn_pipeline(model):
    """Prepare the input features and fit the given classifier."""
    return Pipeline([
        ("preprocess", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("model", model),
    ])


baseline_predictions = np.zeros(len(validation), dtype=int)
print("\nMajority baseline (always predicts stays)")
print(f"Validation accuracy: {accuracy_score(y_validation, baseline_predictions):.3f}")
print(f"Validation churn F1: {f1_score(y_validation, baseline_predictions):.3f}")

logistic = make_churn_pipeline(LogisticRegression(max_iter=1000))
logistic.fit(X_train, y_train)
logistic_predictions = logistic.predict(X_validation)

print("\nLogistic regression")
print(f"Validation accuracy: {accuracy_score(y_validation, logistic_predictions):.3f}")
print(f"Validation precision: {precision_score(y_validation, logistic_predictions):.3f}")
print(f"Validation recall: {recall_score(y_validation, logistic_predictions):.3f}")
print(f"Validation churn F1: {f1_score(y_validation, logistic_predictions):.3f}")

tree = make_churn_pipeline(DecisionTreeClassifier(random_state=42))
tree.fit(X_train, y_train)

print("\nUnrestricted tree and default forest")
for name, pipeline in [("Decision tree", tree), ("Random forest", clean_forest)]:
    train_accuracy = pipeline.score(X_train, y_train)
    validation_f1 = f1_score(y_validation, pipeline.predict(X_validation))
    print(f"{name}: training accuracy {train_accuracy:.3f}, validation F1 {validation_f1:.3f}")

print("\nDecision tree depth sweep")
print("Depth | Training accuracy | Validation churn F1")
for depth in range(1, 11):
    limited_tree = make_churn_pipeline(
        DecisionTreeClassifier(max_depth=depth, random_state=42)
    )
    limited_tree.fit(X_train, y_train)
    train_accuracy = limited_tree.score(X_train, y_train)
    validation_f1 = f1_score(y_validation, limited_tree.predict(X_validation))
    print(f"{depth:>5} | {train_accuracy:>17.3f} | {validation_f1:>19.3f}")

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

logistic_search = GridSearchCV(
    estimator=make_churn_pipeline(LogisticRegression(max_iter=1000)),
    param_grid={"model__C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=folds,
)

forest_search = GridSearchCV(
    estimator=make_churn_pipeline(RandomForestClassifier(random_state=42)),
    param_grid={
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5],
    },
    scoring="f1",
    cv=folds,
)

for name, search in [
    ("Logistic regression", logistic_search),
    ("Random forest", forest_search),
]:
    search.fit(X_train, y_train)

    combinations = len(search.cv_results_["params"])
    best_std = search.cv_results_["std_test_score"][search.best_index_]

    print(f"\nCross-validation: {name}")
    print("Parameter combinations:", combinations)
    print("Cross-validation fits:", combinations * search.n_splits_)
    print("Best parameters:", search.best_params_)
    print(f"Best mean CV F1: {search.best_score_:.3f}")
    print(f"CV F1 standard deviation: {best_std:.3f}")

MISSED_CHURN_COST = 1200
UNNEEDED_OFFER_COST = 300
THRESHOLDS = [percent / 100 for percent in range(10, 91, 5)]

tuned_models = {
    "Logistic regression": logistic_search.best_estimator_,
    "Random forest": forest_search.best_estimator_,
}

validation_choices = {}

print("\nValidation threshold search")
for name, pipeline in tuned_models.items():
    probabilities = pipeline.predict_proba(X_validation)[:, 1]
    costs = []

    print(f"\n{name}")
    print("Threshold | Validation cost (INR)")
    for threshold in THRESHOLDS:
        predicted = (probabilities >= threshold).astype(int)
        _, fp, fn, _ = confusion_matrix(
            y_validation, predicted, labels=[0, 1]
        ).ravel()
        cost = MISSED_CHURN_COST * fn + UNNEEDED_OFFER_COST * fp
        costs.append((threshold, cost))
        print(f"{threshold:.2f}      | {cost:,}")

    # If two thresholds cost the same, choose the lower one.
    best_threshold, best_cost = min(costs, key=lambda row: (row[1], row[0]))
    validation_choices[name] = (best_threshold, best_cost)
    print(f"Chosen threshold: {best_threshold:.2f}, cost INR {best_cost:,}")

# Lock the model choice using validation cost before scoring the test rows.
# If costs tie, choose logistic regression because it is easier to explain.
selected_name = min(
    validation_choices,
    key=lambda name: (
        validation_choices[name][1],
        name != "Logistic regression",
    ),
)
print(f"\nSelected by validation cost: {selected_name}")

X_test = test[MODEL_FEATURES]
y_test = test["churned"]
no_action_cost = MISSED_CHURN_COST * y_test.eq(1).sum()
offer_everyone_cost = UNNEEDED_OFFER_COST * y_test.eq(0).sum()

print("\nTest policy comparisons")
print(f"No action: INR {no_action_cost:,}")
print(f"Offer everyone: INR {offer_everyone_cost:,}")

for name, pipeline in tuned_models.items():
    threshold, _ = validation_choices[name]
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    if name == selected_name:
        selected_test_probabilities = probabilities
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
    cost = MISSED_CHURN_COST * fn + UNNEEDED_OFFER_COST * fp

    print(f"\nTest results: {name}")
    print(f"Threshold: {threshold:.2f}")
    print(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
    print(f"Precision: {precision_score(y_test, predicted, zero_division=0):.3f}")
    print(f"Recall: {recall_score(y_test, predicted, zero_division=0):.3f}")
    print(f"Churn F1: {f1_score(y_test, predicted, zero_division=0):.3f}")
    print(f"Total cost: INR {cost:,} ({cost / no_action_cost:.1%} of no action)")

print("\nTop five tuned random forest features")
best_forest = tuned_models["Random forest"]
forest_feature_names = best_forest.named_steps["preprocess"].get_feature_names_out()

forest_importances = pd.Series(
    best_forest.named_steps["model"].feature_importances_,
    index=forest_feature_names,
)
for feature, importance in forest_importances.nlargest(5).items():
    print(f"{feature}: {importance:.4f}")

print("\nTuned logistic regression coefficients")
best_logistic = tuned_models["Logistic regression"]
logistic_feature_names = (
    best_logistic.named_steps["preprocess"].get_feature_names_out()
)
logistic_coefficients = pd.Series(
    best_logistic.named_steps["model"].coef_[0],
    index=logistic_feature_names,
)
for feature in [
    "support_calls_90d",
    "tenure_months",
    "n_failed_6m",
]:
    print(f"{feature}: {logistic_coefficients[f'numeric__{feature}']:+.4f}")

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

model_path = output_dir / "churn_model.joblib"
joblib.dump(tuned_models[selected_name], model_path)

reloaded_model = joblib.load(model_path)
reloaded_probabilities = reloaded_model.predict_proba(X_test)[:, 1]
np.testing.assert_array_equal(
    selected_test_probabilities,
    reloaded_probabilities,
)
print("\nReloaded model reproduced test probabilities exactly.")

test_scores = test[["subscriber_id", "churned"]].copy()
test_scores.insert(1, "churn_probability", selected_test_probabilities)
scores_path = output_dir / "test_scores.csv"
test_scores.to_csv(scores_path, index=False)

print(f"Saved model: {model_path}")
print(f"Saved {len(test_scores)} test scores: {scores_path}")