from fastapi import FastAPI
from pydantic import BaseModel, Field
from src.config import CONFIG
from src.engine import LoreRAGEngine

app = FastAPI(
    title="Eldoria Story & Lore RAG API",
    description="Offline-capable RAG API with 3-stage hallucination guardrails for fantasy game lore.",
    version="1.0.0",
)

engine = LoreRAGEngine()

class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, examples=["What are the races?"])
    persona: str = Field(default=CONFIG.persona)
    fallback_phrase: str = Field(default=CONFIG.fallback_phrase)

class AskResponse(BaseModel):
    answer: str
    grounded: bool
    blocked_by: str | None

@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": len(engine.paragraphs), "device": engine.device}

@app.post("/ask", response_model=AskResponse)
def ask_lore(request: AskRequest):
    return engine.ask(
        question=request.question,
        persona=request.persona,
        fallback_phrase=request.fallback_phrase,
    )
