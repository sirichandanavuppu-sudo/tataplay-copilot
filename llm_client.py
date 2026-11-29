import logging
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3

logger = logging.getLogger(__name__)
client_stats = {"post_calls": 0, "recovered_rate_limits": 0}


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return the chat reply, retrying only HTTP 429 responses."""
    if os.getenv("LLM_MODE") == "live":
        import requests

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENROUTER_API_KEY before using live mode.")
        post = requests.post
    else:
        api_key = "offline-mock"
        post = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    rate_limits = 0
    for attempt in range(MAX_RETRIES + 1):
        client_stats["post_calls"] += 1
        response = post(mock_llm.URL, headers=headers, json=payload)

        if response.status_code == 200:
            client_stats["recovered_rate_limits"] += rate_limits
            choice = response.json()["choices"][0]
            if choice["finish_reason"] == "length":
                logger.warning("The reply was cut short by max_tokens.")
            return choice["message"]["content"]

        if response.status_code == 429 and attempt < MAX_RETRIES:
            rate_limits += 1
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue

        raise RuntimeError(
            f"Chat request failed with HTTP {response.status_code}: {response.text}"
        )