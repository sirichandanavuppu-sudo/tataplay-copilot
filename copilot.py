import json
import sqlite3
from collections import Counter
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
from features import SNAPSHOT_DATE, WINDOW_START, build_features
from llm_client import call_llm
from policy_assistant import format_context, load_policies, retrieve

RETENTION_POLICY = "retention_offers_policy.txt"

SYSTEM_PROMPT = (
    "RETENTION BRIEF. Reply with one JSON object only. "
    "Use only the policy context to recommend an action. "
    "Include subscriber_id, risk_band, recommended_action, and policy_source."
)


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


@lru_cache(maxsize=1)
def load_inputs():
    """Load the saved model, priority list, segment names, and policy files."""
    model = joblib.load("outputs/churn_model.joblib")
    priority = pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id")
    segments = pd.read_csv("outputs/segments.csv").set_index("subscriber_id")
    return model, priority, segments, set(load_policies())


def read_subscriber(subscriber_id):
    """Read subscriber data and independently count failed recharges in SQL."""
    with closing(sqlite3.connect("data/tataplay.db")) as database:
        subscriber = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            database,
            params=(subscriber_id,),
        )
        if subscriber.empty:
            raise ValueError(f"Subscriber not found: {subscriber_id}")

        recharges = pd.read_sql_query(
            """
            SELECT subscriber_id, recharge_date, status
            FROM recharges
            WHERE subscriber_id = ?
              AND recharge_date BETWEEN ? AND ?
            """,
            database,
            params=(subscriber_id, WINDOW_START.date().isoformat(),
                    SNAPSHOT_DATE.date().isoformat()),
        )

        failed_count = database.execute(
            """
            SELECT COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0)
            FROM recharges
            WHERE subscriber_id = ?
              AND recharge_date BETWEEN ? AND ?
            """,
            (subscriber_id, WINDOW_START.date().isoformat(),
             SNAPSHOT_DATE.date().isoformat()),
        ).fetchone()[0]

    return subscriber.replace({None: np.nan}), recharges, int(failed_count)


def risk_band_for(probability):
    """Turn a churn probability into the assignment's risk band."""
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def expected_action(risk_band, tenure_months, n_failed):
    """Return the action required by the assignment's retention rules."""
    if risk_band != "High":
        return "No retention offer applies; keep monitoring the account."
    if n_failed >= 3:
        return "Offer an auto-renew setup call and a 7 day grace extension."
    if tenure_months >= 12:
        return "Offer a loyalty discount of 15 percent on the next three recharges."
    return "Offer a free add-on pack for 2 months."


def parse_brief(messages, facts, policy_files, retrieved_sources):
    """Validate a brief and retry up to twice with the validation error."""
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    original_request = messages[-1]["content"]
    required_action = expected_action(
        facts["risk_band"], facts["tenure_months"], facts["failed_recharges_6m"]
    )

    for attempt in range(1, 4):
        reply = call_llm(messages)
        try:
            brief = parser.parse(reply)
            if brief.subscriber_id != facts["subscriber_id"]:
                raise ValueError("The subscriber ID must match the supplied facts.")
            if brief.risk_band != facts["risk_band"]:
                raise ValueError("The risk band must match the supplied facts.")
            if (
                brief.policy_source not in policy_files
                or brief.policy_source not in retrieved_sources
                or brief.policy_source != RETENTION_POLICY
            ):
                raise ValueError("Cite the retrieved retention_offers_policy.txt.")
            if brief.recommended_action != required_action:
                raise ValueError("The recommended action must follow the retention policy.")
            return brief
        except (OutputParserException, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(
                    f"Invalid brief for {facts['subscriber_id']} after 3 attempts."
                ) from error
            messages.extend([
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": f"VALIDATION ERROR: {error}\n\n{original_request}",
                },
            ])


def build_brief(subscriber_id):
    """Re-score one subscriber and return the facts and validated brief."""
    model, priority, segments, policy_files = load_inputs()
    subscriber, recharges, n_failed = read_subscriber(subscriber_id)

    # Use the same feature builder as Part B, with data read from SQLite.
    features = build_features(subscriber, recharges)
    assert int(features["n_failed_6m"].iloc[0]) == n_failed

    model_inputs = features.loc[:, list(model.feature_names_in_)]
    rescored = float(model.predict_proba(model_inputs)[0, 1])
    probability = float(priority.at[subscriber_id, "churn_probability"])
    assert round(rescored, 4) == round(probability, 4), (
        f"Churn probability mismatch for {subscriber_id}: {rescored} vs {probability}"
    )

    tenure_months = int(subscriber["tenure_months"].iloc[0])
    risk_band = risk_band_for(probability)
    segment = segments.at[subscriber_id, "segment_name"]

    facts = {
        "subscriber_id": subscriber_id,
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment,
        "churn_probability": probability,
    }

    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed} failed recharges"
    )
    matches = retrieve(query, k=3)
    context = format_context(matches)

    user_message = (
        "FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment}\n\n"
        f"POLICY CONTEXT:\n{context}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    sources = {match["source"] for match in matches}
    brief = parse_brief(messages, facts, policy_files, sources)

    return {"facts": facts, "brief": brief.model_dump(mode="json")}


def main():
    """Build the 15 priority briefs and save their results."""
    mock_llm.reset()
    _, priority, _, _ = load_inputs()
    assert len(priority) == 15 and priority.index.is_unique
    results = [build_brief(subscriber_id) for subscriber_id in priority.index]

    output_path = Path("outputs/retention_briefs.jsonl")
    with output_path.open("w", encoding="utf-8") as output:
        for result in results:
            output.write(json.dumps(result) + "\n")

    bands = Counter(result["brief"]["risk_band"] for result in results)
    actions = Counter(result["brief"]["recommended_action"] for result in results)

    print(f"Valid briefs: {len(results)} of {len(priority)}")
    print("Re-scored probabilities matched to 4 decimals.")
    print("\nRisk bands")
    for band in ("High", "Medium", "Low"):
        print(f"{band}: {bands[band]}")

    print("\nRecommended actions")
    for action, count in sorted(actions.items()):
        print(f"{count} | {action}")

    print(f"\nAll briefs cite {RETENTION_POLICY}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()