# Survey Feedback Analyzer

Classifies open-ended survey feedback into a **theme** and a **sentiment**, and lets you ask plain-language questions about the responses (RAG). Built as a learning project, with every claim measured on held-out data.

**Headline results**

- On unseen data, an LLM classifier reached **96% theme accuracy** versus **58%** for a keyword baseline. The same keyword rules scored about 93% on the 15-response set they were written against, which shows how badly they overfit.
- Embedding search finds topics well but not tone or polarity. Combining it with LLM-extracted filters fixes part of that, and the remaining failures (sarcasm, counting questions) are documented below.

## Problem

Open-ended survey responses are hard to analyze at scale. This project:

1. Tags each response with a **theme** (`support`, `delivery`, `pricing`, `app`, `other`) and a **sentiment** (`positive`, `neutral`, `negative`).
2. Answers questions such as "What are people unhappy about with delivery?" using retrieval plus an LLM, citing the respondent IDs it used.
3. Exposes all of this as a small REST API.

## Data

All data is **synthetic**. No company or client data was used, for confidentiality reasons.

| File | Rows | Purpose |
|------|------|---------|
| `data/survey_responses.csv` | 15 | Development set the keyword rules were written against (`respondent_id`, `age_group`, `rating`, `feedback`) |
| `data/test_set.csv` | 50 | Held-out evaluation set (adds `truth_theme`, `truth_sentiment`), labelled by one person |
| `data/classified_test_set.csv` | 50 | Same responses with the **LLM's predicted** theme and sentiment (`pred_theme`, `pred_sentiment`); this is what search and filters run on, because real data would not have truth labels |

The test set deliberately includes negation ("Not bad at all"), sarcasm, typos ("delivry"), mixed feelings and multi-theme responses.

## Approaches

### 1. Keyword baseline (`classifier_keyword.py`)

- **Theme:** whole-word keyword matching per theme.
- **Sentiment:** derived from the `rating` column (4-5 positive, 3 neutral, 1-2 negative).

### 2. LLM classifier (`classifier_llm.py`)

- Model: `nvidia/nemotron-3.5-super-vl-120b-a12b` through NVIDIA's OpenAI-compatible API.
- The model sees **only the feedback text**, not the rating.
- Reliability measures: `temperature=0`, JSON-only prompt with tolerant JSON extraction, retries with exponential backoff on transient errors only (rate limits, timeouts, 5xx, bad JSON), and output validation (values are lowercased, invalid values fall back to `other` / `neutral`).
- A shared `call_llm_json(prompt)` helper is reused by the query parser and the RAG answer step.

Both classifiers are scored by the shared `evaluate.py`, so the comparison is like-for-like.

## Classification results

Evaluated on the 50-row test set (measured on 2026-11-25; the LLM prompt was not tuned on the test set).

| Approach | Theme accuracy | Sentiment accuracy | Combined accuracy |
|----------|----------------|--------------------|-------------------|
| Keyword  | 58%            | 100%*              | 58%               |
| LLM      | 96%            | 90%                | 86%               |

*Combined accuracy counts a response as correct only if both theme and sentiment match.*

*\*Keyword sentiment is derived from the rating column, and this test set's ratings align with the truth labels by construction, so 100% is not a fair comparison. A test set with ratings that disagree with the text (for example rating 4 with a complaint inside) would be a fairer test of sentiment.*

### Keyword baseline history

| Stage | Result |
|-------|--------|
| Rules written and checked on the 15-response development set | about 93% |
| Same rules on the unseen 50-row test set | 62% theme accuracy |
| After fixing a substring-matching bug (found after seeing test results) | 58% theme accuracy |

The bug: `"app" in text` also matched "dis**app**ointed". Switching to whole-word matching fixed that error but broke word forms such as "prices", "overpriced" and "helpful", so accuracy went down. Rule-based matching has trouble on both sides.

## Error analysis (classification)

- **Mixed feedback (sentiment):** "Support was ok but they took forever to reply" (103), "Product is good but the app is clunky" (114), "Delivery was on time but the item was slightly scratched" (124) and "Prices went up again but the service is still decent" (139) were labelled neutral, and the LLM said negative. "Nice interface. Could use dark mode" (136) was labelled positive, and the LLM said neutral. These are defensible either way.
- **Multi-theme responses:** "Login keeps failing and nobody helps me" (119) is labelled `app`; the LLM said `support`. Both are valid, but only one theme is allowed.
- **Label subjectivity:** "Not bad at all. Actually pretty impressed with the speed." (101) is labelled `app`; the LLM said `delivery`. The text does not say which kind of speed.
- **Keyword baseline:** most errors (17 of 19 in the first run) were responses with no matching keyword, such as "The courier left my parcel outside and it got wet" (104) and "Customer care hung up on me twice" (112). The rest were the substring bug and word-form misses described above.

## RAG: asking questions about the responses

```
question -> query parser (LLM) -> filtered embedding search -> LLM answer with cited IDs
```

1. **Query parser** (`query_parser.py`): an LLM turns the question into `search_text` plus optional filters (`theme`, `sentiments`, `age_group`). Values are validated against the allowed lists. A theme is set only when the question explicitly names a topic.
2. **Search** (`rag_search.py`): `all-MiniLM-L6-v2` (sentence-transformers) embeds every response locally. Vectors are normalized, so a dot product gives cosine similarity. Filters are applied on the predicted labels, then the top-k responses are returned.
3. **Answer** (`rag_pipeline.py`): the retrieved responses, tagged with their IDs, go to the LLM with instructions to answer only from them. The pipeline keeps only cited IDs that were actually retrieved.

### What worked and what did not

| Finding | Detail |
|---------|--------|
| Topic queries work | "app crashing" and "delivery staff behaviour" return relevant responses |
| Negation is handled by the parser | "Pricing feedback that is not positive" becomes `sentiments=[negative, neutral]` and positive responses are excluded, which plain embedding search cannot do |
| Embeddings capture topic, not polarity | "rude staff" first returned "Helpful team and quick answers"; a sentiment filter fixed this |
| Parser over-filtering | "Anything about rude behaviour" was assigned `theme=support`, which hid 117 ("The delivry guy was rude..."). Fixed by telling the parser to set a theme only when it is stated |
| Prompt wording matters | An answer-prompt line asking to "cover every distinct issue" made the LLM pad answers with irrelevant responses. Replacing it with "use only relevant responses" fixed that |
| Sarcasm is not found | "Which customers sound sarcastic?" returned "Meh" and "It is fine I guess" and missed 102 and 130, the sarcastic ones. Semantic search matches the word, not the tone |
| Counting is not a RAG task | "What is the most common complaint?" got "support" from the LLM, but counting negative responses by theme gives app 7, delivery 6, support 5, pricing 4, other 3. This is now a deterministic `/stats` endpoint |
| Contrast questions are hard | "Which customers said delivery was fine but something else went wrong?" gave 2 correct responses out of 3 cited |

## API

Start the server with `uvicorn main:app --reload`, then open `http://127.0.0.1:8000/docs` for an interactive test page.

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | Liveness check |
| POST | `/classify` | Theme and sentiment for one feedback text |
| POST | `/ask` | Answer a question about the responses, with cited IDs and the filters used |
| GET | `/stats/negative-themes` | Count of negative responses per theme (pandas, no LLM) |

**`POST /classify`**

```json
{ "feedback": "The courier left my parcel outside and it got wet" }
```
```json
{ "theme": "delivery", "sentiment": "negative" }
```

**`POST /ask`**

```json
{ "question": "What are people unhappy about with delivery?" }
```
```json
{
  "answer": "People are unhappy about wrong addresses, long waits, parcels left outside getting wet, tracking not updating, rude couriers, and damaged boxes.",
  "cited_ids": ["145", "111", "104", "140", "117"],
  "filters": {
    "search_text": "delivery",
    "theme": "delivery",
    "sentiments": ["negative"],
    "age_group": null
  }
}
```
LLM answers can differ between runs and between wordings of the same question.

**`GET /stats/negative-themes`**

```json
{ "app": 7, "delivery": 6, "support": 5, "pricing": 4, "other": 3 }
```

**Errors:** `422` for an empty or too-long input, `502` when the LLM service fails after retries.

## Limitations

- **Small, synthetic data.** The test set has 50 rows, so results are directional, and real survey text will be messier.
- **One annotator.** Labels were written by one person with no agreement check, and several "errors" are arguably valid alternatives.
- **Single run.** LLM variance was not measured, and only one LLM was evaluated.
- **Tuning on test results.** The keyword substring bug was fixed after seeing test results. The classifier prompt was not tuned on the test set, but the query-parser and answer prompts were adjusted after seeing results on a few RAG questions.
- **RAG evaluated by reading answers.** Retrieval was not scored against a labelled list of relevant IDs, so there is no recall@k number yet.
- **Citations show provenance, not correctness.** The pipeline checks that cited IDs were retrieved, not that they support the claim, and a cited answer can still be wrong.
- **Errors compound.** Search filters use predicted labels, so classifier mistakes (sentiment about 90%) affect retrieval, and close counts such as app 7 versus delivery 6 should not be over-interpreted.
- **No authentication or rate limiting.** Do not expose the API publicly as it is, because anyone could spend the LLM quota.

## Future work

- Add fields such as `is_sarcastic` or `tone` at classification time so they can be filtered on.
- Measure retrieval with labelled relevant IDs (recall@k), with and without filters.
- Route counting questions to the stats endpoints automatically.
- Try a stronger embedding model or a reranker.
- Evaluate on a larger and noisier dataset, and measure LLM run-to-run variance.
- Add authentication, rate limiting and Docker packaging.

## Project structure

```
survey-analyzer/
├── data/
│   ├── survey_responses.csv
│   ├── test_set.csv
│   └── classified_test_set.csv
├── classifier_keyword.py   # keyword baseline
├── classifier_llm.py       # LLM classifier and call_llm_json helper
├── evaluate.py             # shared accuracy evaluation
├── query_parser.py         # question -> search text and filters
├── rag_search.py           # embeddings and filtered search
├── rag_pipeline.py         # question -> answer with cited IDs
├── main.py                 # FastAPI app
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Set your NVIDIA API key as an environment variable (never hardcode it):

   ```bash
   # macOS / Linux
   export NVIDIA_API_KEY=your_key_here

   # Windows (PowerShell)
   $env:NVIDIA_API_KEY="your_key_here"
   ```

3. Evaluate the classifiers from the project root:

   ```bash
   python classifier_keyword.py
   python classifier_llm.py
   ```

   Each run prints theme, sentiment and combined accuracy plus the wrong predictions, and saves per-row predictions to `results_<label>.csv` (git-ignored).

4. Start the API:

   ```bash
   uvicorn main:app --reload
   ```

   The first start downloads the embedding model (about 90 MB) and embeds the responses, so it takes a little longer.