"""FastAPI surface for golden RAG lab (Ch 15). Run: uvicorn api.main:app --reload"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from pydantic import BaseModel

from src.pipeline import rag_query

app = FastAPI(title="Golden RAG Lab", version="0.1.0")


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]
    retrieve_ms: float
    generate_ms: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest) -> AskResponse:
    result = rag_query(body.question)
    return AskResponse(**result)
