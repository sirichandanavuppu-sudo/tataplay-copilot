import pandas as pd

subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

print("Subscriber rows:", len(subscribers))
print("Duplicate subscriber rows:", subscribers.duplicated().sum())

print("Recharge rows:", len(recharges))
print("Duplicate recharge rows:", recharges.duplicated().sum())

def show_column_audit(name, table):
    print(f"\n{name} shape (rows, columns): {table.shape}")

    summary = pd.DataFrame({
        "data_type": table.dtypes.astype(str),
        "blank_count": table.isna().sum(),
        "blank_percent": (table.isna().mean() * 100).round(2),
    })
    print(summary.to_string())


show_column_audit("Subscribers", subscribers)
show_column_audit("Recharges", recharges)

age = subscribers["age"]
invalid_age = (age < 10) | (age > 100)

amount = pd.to_numeric(recharges["amount_inr"], errors="coerce")
nonnumeric_amount = recharges["amount_inr"].notna() & amount.isna()

missing_subscriber = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)

print("\nExtra subscriber checks")
print("Unique subscriber IDs:", subscribers["subscriber_id"].nunique())
print("Ages outside 10–100:", invalid_age.sum())
print("Different city spellings:", subscribers["city"].nunique())
print("Different auto-renew spellings:", subscribers["auto_renew"].nunique())

print("\nExtra recharge checks")
print("Unique recharge IDs:", recharges["recharge_id"].nunique())
print("Amounts that are not plain numbers:", nonnumeric_amount.sum())
print("Different status spellings:", recharges["status"].nunique())
print("Recharges with no matching subscriber:", missing_subscriber.sum())