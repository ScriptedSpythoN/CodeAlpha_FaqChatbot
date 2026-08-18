# FAQ Chatbot

A FAQ chatbot that answers support questions using NLTK-based preprocessing and TF-IDF cosine-similarity matching, with a FastAPI backend and a browser chat UI.

## Features

- 34-question generic product-support FAQ dataset (fully replaceable via `data/faqs.json`)
- NLP preprocessing pipeline: tokenization, stopword removal, Porter stemming (NLTK)
- TF-IDF vectorization + cosine similarity scoring for best-answer retrieval
- Synonym `tags` per FAQ boost recall for paraphrased questions
- Confidence threshold with graceful fallback + suggestion chips
- Greeting / thanks / goodbye handling
- Chat UI: bubbles, typing indicator, clickable suggestion chips, Enter-to-send
- Fully offline-capable (bundled stopword list, no NLTK data downloads required)

## Setup

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m uvicorn main:app --port 8000
```

Open http://localhost:8000

## Project structure

- `chatbot.py` — NLP engine (preprocessing, TF-IDF index, cosine matching)
- `main.py` — FastAPI app (`POST /api/chat`, `GET /api/faqs`)
- `static/index.html` — chat UI
- `data/faqs.json` — FAQ dataset (edit to customize the product)
- `test_bot.py` — 9 unit tests

## Testing

```bash
.venv\Scripts\python -m unittest test_bot -v
```

## API

```json
POST /api/chat
{ "message": "where is my package" }

→ { "answer": "...", "matched_question": "...", "confidence": 0.52, "fallback": false, "type": "faq", "suggestions": [...] }
```
