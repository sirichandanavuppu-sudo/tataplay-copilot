from pathlib import Path

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import call_llm, client_stats

LABELS = {"billing", "signal", "plan_change", "cancellation"}

WEAK_PROMPT = "TICKET CLASSIFIER. Classify the ticket."

STRONG_PROMPT = (
    "TICKET CLASSIFIER. You are a subscriber support ticket classifier. "
    "Classify the main intent of the ticket. "
    "Use one of these four labels: billing, signal, plan_change, cancellation. "
    "Respond with only the label. Do not create new labels."
)


def call_from_prompt(prompt_value):
    """Convert LangChain messages to chat messages and return the reply."""
    roles = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [
        {"role": roles[message.type], "content": message.content}
        for message in prompt_value.to_messages()
    ]
    return call_llm(messages)


def classify_tickets(tickets, system_prompt):
    """Run one prompt over the readable tickets and report its results."""
    mock_llm.reset()
    client_stats.update(post_calls=0, recovered_rate_limits=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "{instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(instructions=system_prompt)

    chain = prompt | call_from_prompt | StrOutputParser()

    predictions = tickets["text"].map(
        lambda text: chain.invoke({"ticket_text": text}).strip()
    )
    valid_count = predictions.isin(LABELS).sum()
    correct_count = predictions.eq(tickets["true_category"]).sum()

    print(f"Valid labels: {valid_count} of {len(tickets)}")
    print(f"Correct: {correct_count} of {len(tickets)} ({correct_count / len(tickets):.2%})")
    print(f"Recovered rate limits: {client_stats['recovered_rate_limits']}")
    return predictions


def main():
    """Compare three prompts and save the two label-only result columns."""
    tickets = pd.read_csv("data/raw/tickets.csv")
    readable = tickets.loc[tickets["text"].str.strip().ne("...")].copy()

    examples = pd.read_csv("data/raw/few_shot_examples.csv")
    example_text = "\n\n".join(
        f"Ticket: {example.text}\nLabel: {example.label}"
        for example in examples.itertuples(index=False)
    )
    few_shot_prompt = f"{STRONG_PROMPT}\n\n{example_text}"

    print(f"Readable tickets: {len(readable)}")
    print(f"Few-shot examples: {len(examples)}")

    print("\nWeak prompt")
    classify_tickets(readable, WEAK_PROMPT)

    print("\nStrong zero-shot prompt")
    readable["zero_shot"] = classify_tickets(readable, STRONG_PROMPT)

    print("\nFew-shot prompt")
    readable["few_shot"] = classify_tickets(readable, few_shot_prompt)

    output_path = Path("outputs/ticket_classification.csv")
    output_path.parent.mkdir(exist_ok=True)
    columns = ["ticket_id", "true_category", "zero_shot", "few_shot"]
    readable[columns].to_csv(output_path, index=False)

    wrong = readable.loc[readable["few_shot"].ne(readable["true_category"])]
    print("\nTickets the few-shot prompt got wrong")
    print(wrong[["ticket_id", "text", "true_category", "few_shot"]].to_string(index=False))
    print(f"\nSaved {len(readable)} rows to {output_path}")


if __name__ == "__main__":
    main()