import logging
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from rag_pipeline import answer_question
from classifier_llm import classify_feedback


logger = logging.getLogger("survey-analyzer")

app = FastAPI(title="Survey Feedback Analyzer")

class FeedbackRequest(BaseModel):
    # "   " maari spaces mattum irundhaalum reject aaganum, adhukku strip_whitespace
    model_config = ConfigDict(str_strip_whitespace=True)

    feedback: str = Field(min_length=1, max_length=2000, description="Customer feedback text to classify")


class ClassificationResponse(BaseModel):
    theme: str
    sentiment: str

class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=500)


class AskResponse(BaseModel):
    answer: str
    cited_ids: list[str]
    filters: dict

@app.get("/")
def root():
    return {"message": "Survey Feedback Analyzer API. Go to /docs to try it."}


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/classify", response_model=ClassificationResponse)
def classify(request: FeedbackRequest):
    try:
        return classify_feedback(request.feedback)
    except Exception as e:
        logger.exception("LLM classification failed")
        raise HTTPException(
            status_code=502,
            detail="Upstream LLM service failed. Please try again later.",
        )

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        return answer_question(request.question)
    except Exception as e:
        logger.exception("RAG pipeline failed")
        raise HTTPException(
            status_code=502,
            detail="Upstream LLM service failed. Please try again later.",
        ) from e


@app.get("/stats/negative-themes")
def negative_themes():
    df = pd.read_csv("data/classified_test_set.csv")
    negative = df[df["pred_sentiment"] == "negative"]
    counts = negative["pred_theme"].value_counts()
    return {theme: int(count) for theme, count in counts.items()}
