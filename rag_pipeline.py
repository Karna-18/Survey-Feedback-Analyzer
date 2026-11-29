from classifier_llm import call_llm_json
from query_parser import parse_query
from rag_search import search

ANSWER_PROMPT = """You are analysing survey feedback.
Answer the question using ONLY the responses below.
Cite respondent ids in square brackets, for example [104].
If the responses do not answer the question, say so.

Summarize in 2-3 sentences. Group similar complaints together.
Do not just copy the responses. Use only the responses that are relevant to the question and ignore the rest.
If only one or two are relevant, say so. If none answer the question, say that
the responses do not contain the answer.

Question: {question}

Responses:
{context}

Return ONLY JSON: {{"answer": "<short answer>", "cited_ids": [<ids>]}}"""


def answer_question(question, k=10):
    filters = parse_query(question)
    results = search(
        filters["search_text"],
        k=k,
        theme=filters["theme"],
        sentiments=filters["sentiments"],
        age_group=filters["age_group"],
    )
    if not results:
        return {"answer": "No matching responses found.", "cited_ids": [], "filters": filters}

    context = "\n".join(
        f'[{row["respondent_id"]}] ({row["age_group"]}) {row["feedback"]}'
        for _, row in results
    )
    output = call_llm_json(
        ANSWER_PROMPT.format(question=question, context=context),
        max_tokens=512,
    )

    retrieved_ids = {row["respondent_id"] for _, row in results}
    cited = [str(i) for i in output.get("cited_ids", [])]

    return {
        "cited_ids": [i for i in cited if i in retrieved_ids],
        "answer": output.get("answer", ""),
        "filters": filters,
    }


if __name__ == "__main__":
    questions = [
        "Which customers said delivery was fine but something else went wrong?",
        "What do customers say about the refund policy?",
        "Anything about rude behaviour?"
    ]
    for question in questions:
        result = answer_question(question)
        print("Question:", question)
        print("Filters:", result["filters"])
        print("Answer:", result["answer"])
        print("Cited:", result["cited_ids"])
        print("-" * 40)