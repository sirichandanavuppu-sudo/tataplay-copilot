import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

subscribers = pd.read_csv("data/clean/subscribers.csv")

segment_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(subscribers[segment_features])

print(f"Subscribers included: {len(subscribers):,}")
print("K | Inertia | Silhouette")

for k in range(2, 9):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(scaled_features)
    silhouette = silhouette_score(scaled_features, labels)
    print(f"{k} | {model.inertia_:.1f} | {silhouette:.3f}")

final_model = KMeans(n_clusters=4, n_init=10, random_state=42)

segmented = subscribers.copy()
segmented["segment_id"] = final_model.fit_predict(scaled_features)

profiles = segmented.groupby("segment_id").agg(
    subscribers=("subscriber_id", "size"),
    mean_tenure_months=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
)

print("\nSegment profiles")
print(profiles.round(3).to_string())
print("Premium segment ID:", profiles["mean_monthly_recharge_inr"].idxmax())
print("At-Risk segment ID:", profiles["churn_rate"].idxmax())

# Feature order: tenure in months, weekly hours, monthly recharge in INR.
new_subscriber = np.array([4, 15, 520])
scaled_new = (new_subscriber - scaler.mean_) / scaler.scale_

print("\nNew subscriber's scaled values:", scaled_new.round(4))
print("Segment ID | Scaled centroid | Distance")

distances = []
for segment_id, centroid in enumerate(final_model.cluster_centers_):
    distance = np.sqrt(np.sum((scaled_new - centroid) ** 2))
    distances.append(distance)
    print(f"{segment_id} | {centroid.round(4)} | {distance:.4f}")

manual_segment = int(np.argmin(distances))
predicted_segment = int(final_model.predict(scaled_new.reshape(1, -1))[0])

assert manual_segment == predicted_segment
print("Nearest segment by distance:", manual_segment)
print("Segment from K-means predict:", predicted_segment)

premium_id = profiles["mean_monthly_recharge_inr"].idxmax()
at_risk_id = profiles["churn_rate"].idxmax()
budget_id = profiles["mean_monthly_recharge_inr"].idxmin()

segment_names = {
    premium_id: "Premium",
    at_risk_id: "At-Risk",
    budget_id: "Budget Viewers",
}
remaining_id = profiles.index.difference(list(segment_names)).item()
segment_names[remaining_id] = "Established Regulars"

segmented["segment_name"] = segmented["segment_id"].map(segment_names)
segments = segmented[["subscriber_id", "segment_id", "segment_name"]]

assert len(segments) == 2400
assert segments["subscriber_id"].is_unique
assert segments["segment_name"].notna().all()

output_path = Path("outputs/segments.csv")
output_path.parent.mkdir(exist_ok=True)
segments.to_csv(output_path, index=False)
print(f"Saved {len(segments):,} subscribers to {output_path}")