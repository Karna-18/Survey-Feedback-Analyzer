import csv

from django.db.models import query

from query_parser import parse_query
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


rows = load_rows("data/classified_test_set.csv")
seen = set()
unique_rows = []
for row in rows:
    if row["respondent_id"] not in seen:
        seen.add(row["respondent_id"])
        unique_rows.append(row)
rows = unique_rows
texts = [row["feedback"] for row in rows]
embeddings = model.encode(texts, normalize_embeddings=True)


def search(query, k=10, theme=None, sentiments=None, age_group=None):
    query_vec = model.encode([query], normalize_embeddings=True)[0]
    scores = embeddings @ query_vec

    candidates = []
    for i, row in enumerate(rows):
        if theme and row["pred_theme"] != theme:
            continue
        if sentiments and row["pred_sentiment"] not in sentiments:
            continue
        if age_group and row["age_group"] != age_group:
            continue
        candidates.append(i)

    candidates.sort(key=lambda i: scores[i], reverse=True)
    return [(float(scores[i]), rows[i]) for i in candidates[:k]]


if __name__ == "__main__":
    while True:
        user_query = input("Do you have any questions? If yes, please enter your question here:; if no, just type 'exit' to quit: ")
        if user_query.lower() == "exit":
            print("Thank you for using the survey feedback search tool. Goodbye!")
            break

        print(f"Query: {user_query}")
        parsed_query = parse_query(user_query)
        for score, row in search(user_query, theme=parsed_query["theme"], sentiments=parsed_query["sentiments"], age_group=parsed_query["age_group"], k=10):
            print(round(score, 3), row["respondent_id"], ",", row["age_group"],",", row["feedback"],",", row["pred_theme"], ",", row["pred_sentiment"])