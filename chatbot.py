"""FAQ chatbot core: NLTK preprocessing + TF-IDF cosine similarity matching.

Pipeline:
  1. Load FAQ dataset (questions, answers, tags).
  2. Preprocess each question (+ tags) into stemmed token vectors.
  3. Build a TF-IDF matrix over the corpus.
  4. Preprocess the user query, vectorize it with the same vocabulary,
     and return the FAQ with the highest cosine similarity.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer, word_tokenize

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FAQS_PATH = BASE_DIR / "data" / "faqs.json"
DEFAULT_STOPWORDS_PATH = BASE_DIR / "data" / "stopwords_english.txt"

CONFIDENCE_THRESHOLD = 0.18
MAX_TAG_BOOST = 1.35
GREETING_PATTERN = re.compile(r"^(hi|hiya|hey|hello|yo|greetings|good (morning|afternoon|evening)|howdy)[!. ]*$", re.IGNORECASE)
THANKS_PATTERN = re.compile(r"^(thanks|thank you|thx|ty|cheers)[!. ]*$", re.IGNORECASE)
BYE_PATTERN = re.compile(r"^(bye|goodbye|see you|cya|gtg|good night)[!. ]*$", re.IGNORECASE)

FALLBACK_ANSWER = (
    "I'm not sure I have an answer for that one. Try rephrasing your question, "
    "or pick one of the topics below. If you still need help, contact our support "
    "team and we'll take it from there."
)
GREETING_ANSWER = (
    "Hello! I'm the Acme Store assistant. I can answer questions about ordering, "
    "shipping, returns, refunds, payments, and more. What would you like to know?"
)
THANKS_ANSWER = "You're welcome! Anything else I can help you with?"
BYE_ANSWER = "Goodbye! Come back anytime. Have a great day!"


class FaqBot:
    def __init__(self, faqs_path=DEFAULT_FAQS_PATH, stopwords_path=DEFAULT_STOPWORDS_PATH):
        self.faqs = self._load_faqs(faqs_path)
        self.stopwords = self._load_stopwords(stopwords_path)
        self.tokenizer = RegexpTokenizer(r"[a-z]+'[a-z]+|[a-z]+")
        self.stemmer = PorterStemmer()
        self._docs: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._doc_norms: list[float] = []
        self._build_index()

    def _load_faqs(self, path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)["faqs"]

    def _load_stopwords(self, path):
        try:
            from nltk.corpus import stopwords as nltk_stopwords

            words = set(nltk_stopwords.words("english"))
            if words:
                return words
        except LookupError:
            pass
        with open(path, "r", encoding="utf-8") as f:
            return {line.strip() for line in f if line.strip()}

    def preprocess(self, text: str) -> list[str]:
        """Tokenize, lowercase, strip non-alphabetic tokens, drop stopwords, stem."""
        try:
            tokens = word_tokenize(text.lower())
        except LookupError:
            tokens = self.tokenizer.tokenize(text.lower())
        return [
            self.stemmer.stem(tok)
            for tok in tokens
            if tok.isalpha() and tok not in self.stopwords
        ]

    def _tokenize_doc(self, faq: dict) -> list[str]:
        tokens = self.preprocess(faq["question"])
        tag_text = " ".join(faq.get("tags", []))
        tokens += self.preprocess(tag_text)
        if len(tokens) >= 3:
            tokens = tokens[: int(len(tokens) * MAX_TAG_BOOST)]
        return tokens

    def _build_index(self):
        self._docs = [self._tokenize_doc(faq) for faq in self.faqs]
        df: dict[str, int] = {}
        for doc in self._docs:
            for token in set(doc):
                df[token] = df.get(token, 0) + 1
        n = len(self.faqs)
        self._idf = {tok: math.log((n + 1) / (count + 1)) + 1 for tok, count in df.items()}
        self._doc_norms = [math.sqrt(sum(self._idf[t] ** 2 for t in set(doc))) for doc in self._docs]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts: dict[str, int] = {}
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1
        total = len(tokens)
        return {tok: (count / total) * self._idf.get(tok, 0) for tok, count in counts.items()}

    def _cosine_scores(self, query: dict[str, float]) -> list[tuple[int, float]]:
        q_norm = math.sqrt(sum(v * v for v in query.values()))
        if q_norm == 0:
            return []
        scores = []
        for i, doc in enumerate(self._docs):
            dot = sum(self._idf.get(tok, 0) * query[tok] for tok in set(doc) & query.keys())
            scores.append((i, dot / (q_norm * self._doc_norms[i])))
        return sorted(scores, key=lambda s: s[1], reverse=True)

    def best_match(self, message: str):
        tokens = self.preprocess(message)
        query = self._vectorize(tokens)
        ranked = self._cosine_scores(query)
        if not ranked:
            return None
        idx, score = ranked[0]
        if score < CONFIDENCE_THRESHOLD:
            return None
        return {"index": idx, "score": score}

    def answer(self, message: str, suggestions: int = 4) -> dict:
        text = message.strip()
        if GREETING_PATTERN.match(text):
            return {
                "answer": GREETING_ANSWER,
                "matched_question": None,
                "confidence": 1.0,
                "fallback": False,
                "type": "greeting",
                "suggestions": self.suggestions(suggestions),
            }
        if THANKS_PATTERN.match(text):
            return {
                "answer": THANKS_ANSWER,
                "matched_question": None,
                "confidence": 1.0,
                "fallback": False,
                "type": "thanks",
                "suggestions": [],
            }
        if BYE_PATTERN.match(text):
            return {
                "answer": BYE_ANSWER,
                "matched_question": None,
                "confidence": 1.0,
                "fallback": False,
                "type": "bye",
                "suggestions": [],
            }

        match = self.best_match(text)
        if match is None:
            return {
                "answer": FALLBACK_ANSWER,
                "matched_question": None,
                "confidence": 0.0,
                "fallback": True,
                "type": "fallback",
                "suggestions": self.suggestions(suggestions),
            }

        faq = self.faqs[match["index"]]
        return {
            "answer": faq["answer"],
            "matched_question": faq["question"],
            "category": faq["category"],
            "confidence": round(match["score"], 3),
            "fallback": False,
            "type": "faq",
            "suggestions": self.suggestions(suggestions),
        }

    def suggestions(self, n: int = 4) -> list[str]:
        return [faq["question"] for faq in self.faqs[:n]]


def main():
    bot = FaqBot()
    print(f"FAQ chatbot loaded: {len(bot.faqs)} FAQs, {len(bot._idf)} vocabulary terms")
    print("Type a question, or 'quit' to exit.\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue
        result = bot.answer(query)
        print(f"Bot: {result['answer']}")
        if result.get("matched_question"):
            print(f"      (matched: {result['matched_question']} | confidence: {result['confidence']})")
        print()


if __name__ == "__main__":
    main()
