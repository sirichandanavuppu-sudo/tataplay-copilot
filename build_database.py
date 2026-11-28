import sqlite3
from pathlib import Path

import pandas as pd

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

sql_text = Path("sql/queries.sql").read_text(encoding="utf-8")
queries = [query.strip() for query in sql_text.split(";") if query.strip()]

with sqlite3.connect("data/tataplay.db") as database:
    subscribers.to_sql("subscribers", database, if_exists="replace", index=False)
    recharges.to_sql("recharges", database, if_exists="replace", index=False)
    plans.to_sql("plans", database, if_exists="replace", index=False)

    revenue, never_recharged, rankings, running_total = [
        pd.read_sql_query(query, database) for query in queries
    ]

print("\nQ1. Revenue by plan")
print(revenue.to_string(index=False))

successful = recharges.loc[recharges["status"].eq("success")]
joined = successful.merge(
    subscribers[["subscriber_id", "plan_id"]], on="subscriber_id"
).merge(plans[["plan_id", "plan_name"]], on="plan_id")

pandas_revenue = joined.groupby("plan_name").agg(
    revenue_inr=("amount_inr", "sum"),
    average_recharge_inr=("amount_inr", "mean"),
    subscribers=("subscriber_id", "nunique"),
)
pandas_revenue["average_recharge_inr"] = (
    pandas_revenue["average_recharge_inr"].round(2)
)
premium_sql = revenue.set_index("plan_name").loc["Premium"]
premium_pandas = pandas_revenue.loc["Premium"]
assert premium_sql.to_dict() == premium_pandas.to_dict()
print("Pandas check for Premium:", premium_pandas.to_dict())

print("\nQ2. Subscribers with no successful recharge:", len(never_recharged))
print("Of those, tenure is 0 months:", never_recharged["tenure_months"].eq(0).sum())

print("\nQ3. Number of rank-1 subscribers per city")
print(rankings.loc[rankings["spending_rank"].eq(1)].groupby("city").size())
print("\nNumber of row-number-1 subscribers per city")
print(rankings.loc[rankings["row_num"].eq(1)].groupby("city").size())
print("\nFirst four rows for Kolkata")
print(rankings.loc[rankings["city"].eq("Kolkata")].head(4).to_string(index=False))

print("\nQ4. Running total for TP00010")
print(running_total.to_string(index=False))