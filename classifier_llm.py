import json
import os
import time

from openai import (OpenAI, APIConnectionError, APITimeoutError,
                    InternalServerError, RateLimitError)

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY"),
)

MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
VALID_THEMES = ["support", "delivery", "pricing", "app", "other"]
VALID_SENTIMENTS = ["positive", "neutral", "negative"]
MAX_RETRIES = 3

RETRYABLE = (RateLimitError, APIConnectionError, APITimeoutError,
             InternalServerError, json.JSONDecodeError, AttributeError)


def build_prompt(feedback):
    return f"""Classify this customer feedback.

Feedback: "{feedback}"

Themes: {", ".join(VALID_THEMES)}
Sentiments: {", ".join(VALID_SENTIMENTS)}

Pick exactly one theme and one sentiment based on the overall meaning.
Return only JSON:
{{"theme": "delivery", "sentiment": "negative"}}"""


def parse_json(text):
    """Extract JSON from the model's response and parse it."""
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


def call_llm_json(feedback, max_tokens=128):
    """Send a prompt to the LLM and return the parsed JSON as a dict."""
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": feedback}],
                temperature=0,
                max_tokens=max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return parse_json(response.choices[0].message.content)

        except RETRYABLE as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)   # 1s, 2s

    raise RuntimeError(f"Failed after {MAX_RETRIES} attempts: {last_error}")


def classify_feedback(feedback):
    output = call_llm_json(build_prompt(feedback))

    theme = str(output.get("theme", "")).strip().lower()
    sentiment = str(output.get("sentiment", "")).strip().lower()

    if theme not in VALID_THEMES:
        theme = "other"
    if sentiment not in VALID_SENTIMENTS:
        sentiment = "neutral"

    return {"theme": theme, "sentiment": sentiment}


if __name__ == "__main__":
    from evaluate import evaluate

    evaluate(classify_feedback, delay=0.5, label="llm")