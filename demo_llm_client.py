import mock_llm
from llm_client import MODEL, call_llm, client_stats

headers = {
    "Authorization": "Bearer offline-demo",
    "Content-Type": "application/json",
}
messages = [{"role": "user", "content": "Hello."}]
payload = {"model": MODEL, "messages": messages, "max_tokens": 300}

mock_llm.reset()
response = mock_llm.post(mock_llm.URL, json=payload)
print("Missing Authorization:", response.status_code)

mock_llm.reset()
response = mock_llm.post(mock_llm.URL + "/wrong", headers=headers, json=payload)
print("Wrong URL:", response.status_code)

mock_llm.reset()
response = mock_llm.post(
    mock_llm.URL,
    headers=headers,
    json={**payload, "max_tokens": 3},
)
print("Finish reason with max_tokens=3:", response.json()["choices"][0]["finish_reason"])

name_question = {"role": "user", "content": "What is my name?"}

mock_llm.reset()
print("Without prior messages:", call_llm([name_question]))

mock_llm.reset()
print(
    "With prior messages:",
    call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Hello, Asha."},
        name_question,
    ]),
)

mock_llm.reset()
client_stats.update(post_calls=0, recovered_rate_limits=0)
for _ in range(30):
    call_llm(messages)

print("Recovered rate limits:", client_stats["recovered_rate_limits"])
print("Total calls to post:", client_stats["post_calls"])