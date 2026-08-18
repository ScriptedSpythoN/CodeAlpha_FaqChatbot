"""FastAPI server for the FAQ chatbot: serves the chat UI and the /api/chat endpoint."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from chatbot import FaqBot

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="FAQ Chatbot", version="1.0.0")

bot = FaqBot()

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str
    matched_question: str | None = None
    category: str | None = None
    confidence: float
    fallback: bool
    type: str
    suggestions: list[str]


@app.get("/", response_class=FileResponse)
def index() -> str:
    return str(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "faqs": len(bot.faqs)}


@app.get("/api/faqs")
def list_faqs() -> list[dict]:
    return [
        {"question": faq["question"], "answer": faq["answer"], "category": faq["category"]}
        for faq in bot.faqs
    ]


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    if not req.message.strip():
        return ChatResponse(
            answer="Please type a message so I can help you.",
            matched_question=None,
            confidence=0.0,
            fallback=True,
            type="empty",
            suggestions=bot.suggestions(),
        )
    return ChatResponse(**bot.answer(req.message))
