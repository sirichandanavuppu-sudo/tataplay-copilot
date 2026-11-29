import json
from collections import Counter
from pathlib import Path
from typing import Literal

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from classify_tickets import call_from_prompt
from llm_client import client_stats


class TicketRecord(BaseModel):
    subscriber_id: str | None = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demo_validation():
    """Show how Pydantic handles a numeric string and two invalid values."""
    example = {
        "subscriber_id": None,
        "category": "billing",
        "urgency": "3",
        "wants_refund": True,
    }

    record = TicketRecord.model_validate(example)
    print(f"Urgency '3' became {record.urgency} ({type(record.urgency).__name__})")

    for invalid_values in [{"urgency": 9}, {"category": "refund"}]:
        try:
            TicketRecord.model_validate({**example, **invalid_values})
        except ValidationError as error:
            for detail in error.errors():
                print(f"Invalid field: {detail['loc'][0]} | Error type: {detail['type']}")


def first_failure_kind(reply):
    """Identify the first failure using the raw reply and the ticket schema."""
    try:
        payload = json.loads(reply)
    except json.JSONDecodeError:
        if reply.startswith("Sure!"):
            return "Chatty prose around invalid JSON"
        return "Other invalid JSON"

    try:
        TicketRecord.model_validate(payload)
    except ValidationError as error:
        fields = ", ".join(str(detail["loc"][0]) for detail in error.errors())
        return f"Schema error: {fields}"

    return "Other parser error"


def extract_ticket(ticket_text, prompt, parser):
    """Try extraction up to three times and return a record or manual review."""
    latest_reply = ""

    def call_and_capture(prompt_value):
        """Keep the raw model reply so it can be included on a retry."""
        nonlocal latest_reply
        latest_reply = call_from_prompt(prompt_value)
        return latest_reply

    chain = prompt | call_and_capture | parser
    feedback = []
    first_failure = None

    for attempt in range(1, 4):
        try:
            record = chain.invoke({"ticket_text": ticket_text, "feedback": feedback})
            return record, attempt, first_failure
        except OutputParserException as error:
            if attempt == 1:
                first_failure = first_failure_kind(latest_reply)
            if attempt < 3:
                feedback.extend([
                    ("ai", latest_reply),
                    ("human", f"VALIDATION ERROR: {error}"),
                ])

    return None, 3, first_failure


def main():
    """Run extraction in file order, save each result, and print the totals."""
    demo_validation()

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract the ticket fields.\n{format_instructions}"),
        ("human", "{ticket_text}"),
        MessagesPlaceholder("feedback"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv("data/raw/tickets.csv")
    output_path = Path("outputs/ticket_extractions.jsonl")
    output_path.parent.mkdir(exist_ok=True)

    mock_llm.reset()
    client_stats.update(post_calls=0, recovered_rate_limits=0)
    outcomes = Counter()
    first_failures = Counter()
    refund_count = 0
    missing_id_count = 0
    manual_review_ids = []

    with output_path.open("w", encoding="utf-8") as output:
        for ticket in tickets.itertuples(index=False):
            record, attempts, first_failure = extract_ticket(ticket.text, prompt, parser)
            if first_failure is not None:
                first_failures[first_failure] += 1

            if record is None:
                status = "manual_review"
                record_data = None
                outcomes["Manual review"] += 1
                manual_review_ids.append(ticket.ticket_id)
            else:
                status = "valid"
                record_data = json.loads(record.model_dump_json())
                outcomes[f"Valid on attempt {attempts}"] += 1
                refund_count += int(record.wants_refund)
                missing_id_count += int(record.subscriber_id is None)

            result = {
                "ticket_id": ticket.ticket_id,
                "status": status,
                "attempts": attempts,
                "record": record_data,
            }
            output.write(json.dumps(result) + "\n")

    print("\nExtraction outcomes")
    print(f"Valid on first attempt: {outcomes['Valid on attempt 1']}")
    print(f"Valid after one retry: {outcomes['Valid on attempt 2']}")
    print(f"Valid after two retries: {outcomes['Valid on attempt 3']}")
    print(f"Manual review: {outcomes['Manual review']}")
    print("Manual review ticket IDs:", ", ".join(manual_review_ids))

    print(f"\nFirst-attempt failures: {sum(first_failures.values())}")
    for kind, count in sorted(first_failures.items()):
        print(f"{kind}: {count}")

    print(f"\nRecovered rate limits: {client_stats['recovered_rate_limits']}")
    print(f"Valid records requesting a refund: {refund_count}")
    print(f"Valid records with no subscriber ID: {missing_id_count}")
    print(f"Saved {len(tickets)} rows to {output_path}")


if __name__ == "__main__":
    main()