from classifier_llm import call_llm_json

THEMES = ["support", "delivery", "pricing", "app", "other"]
SENTIMENTS = ["positive", "neutral", "negative"]
AGE_GROUPS = ["18-24", "25-34", "35-44", "45-54"]

PROMPT = """You convert a question about survey feedback into search filters.
Return ONLY a JSON object with these keys:
- "search_text": a short phrase to search for
- "theme": one of {themes}, or null
- "sentiments": a list using only {sentiments}, or null
- "age_group": one of {ages}, or null
Use null when the question does not clearly mention it.
Question: {question}.
Set "theme" ONLY if the question explicitly names a topic
(support, delivery, pricing, app). Do not infer it from tone or wording."""


def parse_query(question):
    prompt = PROMPT.format(
        themes=THEMES, sentiments=SENTIMENTS, ages=AGE_GROUPS, question=question
    )
    data = call_llm_json(prompt, max_tokens=128)

    theme = data.get("theme")
    if theme not in THEMES:
        theme = None

    sentiments = [s for s in (data.get("sentiments") or []) if s in SENTIMENTS]
    sentiments = sentiments or None

    age_group = data.get("age_group")
    if age_group not in AGE_GROUPS:
        age_group = None

    return {
        "search_text": data.get("search_text") or question,
        "theme": theme,
        "sentiments": sentiments,
        "age_group": age_group,
    }