import pandas as pd

WINDOW_START = pd.Timestamp("2025-10-01")
SNAPSHOT_DATE = pd.Timestamp("2026-03-31")


def build_features(subscribers, recharges):
    """Add recharge counts and days since the last successful recharge."""
    dates = pd.to_datetime(recharges["recharge_date"])
    in_window = dates.between(WINDOW_START, SNAPSHOT_DATE)
    history = recharges.loc[in_window].copy()
    history["recharge_date"] = dates.loc[in_window]

    successful = history.loc[history["status"].eq("success")]
    failed = history.loc[history["status"].eq("failed")]

    success_counts = successful.groupby("subscriber_id").size()
    failed_counts = failed.groupby("subscriber_id").size()
    last_success = successful.groupby("subscriber_id")["recharge_date"].max()

    result = subscribers.copy()
    subscriber_ids = result["subscriber_id"]
    result["n_success_6m"] = subscriber_ids.map(success_counts).fillna(0).astype(int)
    result["n_failed_6m"] = subscriber_ids.map(failed_counts).fillna(0).astype(int)
    recency_by_subscriber = (SNAPSHOT_DATE - last_success).dt.days
    result["recency_days"] = subscriber_ids.map(recency_by_subscriber)
    return result


if __name__ == "__main__":
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    recharges = pd.read_csv("data/clean/recharges.csv")
    features = build_features(subscribers, recharges)

    print("Subscriber rows:", len(features))
    print("Missing recency_days:", features["recency_days"].isna().sum())