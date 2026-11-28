from pathlib import Path

import pandas as pd

raw = pd.read_csv("data/raw/subscribers.csv")
subscribers = raw.drop_duplicates().copy()

city_map = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "chennai": "Chennai", "madras": "Chennai",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
    "delhi": "Delhi", "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
}
auto_renew_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}

clean_city = subscribers["city"].str.strip().str.lower().map(city_map)
clean_auto_renew = (
    subscribers["auto_renew"].str.strip().str.lower().map(auto_renew_map)
)

assert clean_city.notna().all(), "Unexpected city spelling"
assert clean_auto_renew.notna().all(), "Unexpected auto-renew spelling"

print("Duplicates removed:", len(raw) - len(subscribers))
print("City values changed:", subscribers["city"].ne(clean_city).sum())
print("Auto-renew values changed:", subscribers["auto_renew"].ne(clean_auto_renew).sum())

subscribers["city"] = clean_city
subscribers["auto_renew"] = clean_auto_renew

invalid_age = (subscribers["age"] < 10) | (subscribers["age"] > 100)
subscribers.loc[invalid_age, "age"] = float("nan")

print("Invalid ages changed to blank:", invalid_age.sum())
print("Clean subscriber rows:", len(subscribers))
print("Missing ages:", subscribers["age"].isna().sum())
print("Missing payment modes:", subscribers["payment_mode"].isna().sum())
print("Churned subscribers:", subscribers["churned"].sum())
print(f"Churn rate: {subscribers['churned'].mean():.2%}")
print("\nCity counts:")
print(subscribers["city"].value_counts().to_string())
print("\nAuto-renew counts:")
print(subscribers["auto_renew"].value_counts().to_string())

Path("data/clean").mkdir(parents=True, exist_ok=True)
subscribers.to_csv("data/clean/subscribers.csv", index=False)

from shutil import copyfile

raw_recharges = pd.read_csv("data/raw/recharges.csv")
recharges = raw_recharges.drop_duplicates().copy()
print("\nRecharge duplicates removed:", len(raw_recharges) - len(recharges))

has_subscriber = recharges["subscriber_id"].isin(subscribers["subscriber_id"])
print("Recharges with no matching subscriber removed:", (~has_subscriber).sum())
recharges = recharges.loc[has_subscriber].copy()

clean_status = recharges["status"].str.lower()
print("Recharge status spellings changed:", recharges["status"].ne(clean_status).sum())
recharges["status"] = clean_status

amounts = pd.to_numeric(recharges["amount_inr"], errors="coerce")
rebuild = amounts.isna() & recharges["amount_inr"].notna()
monthly_amounts = subscribers.set_index("subscriber_id")["monthly_recharge_inr"]
amounts.loc[rebuild] = recharges.loc[rebuild, "subscriber_id"].map(monthly_amounts)
recharges["amount_inr"] = amounts.astype("Int64")
print("Recharge amounts rebuilt:", rebuild.sum())

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], format="%Y-%m-%d"
)
print("Recharge dates parsed:", recharges["recharge_date"].notna().sum())

print("Clean recharge rows:", len(recharges))
print(recharges["status"].value_counts().to_string())
successful = recharges.loc[recharges["status"].eq("success"), "amount_inr"]
print(f"Total successful recharge amount: INR {successful.sum():,}")

recharges.to_csv("data/clean/recharges.csv", index=False)
copyfile("data/raw/plans.csv", "data/clean/plans.csv")