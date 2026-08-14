"""
Core NLP engine for the FAQ chatbot.

Approach: TF-IDF vectorization + cosine similarity retrieval.
This is deliberately dependency-light (scikit-learn only, no network calls,
no large model downloads) so it starts up instantly and never fails due to
missing weights or connectivity issues, while still giving solid semantic
matching for FAQ-style queries.
"""

import json
import re
import string
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Confidence threshold below which we trigger a fallback response instead
# of guessing. Tuned empirically for TF-IDF cosine similarity on short FAQ text.
CONFIDENCE_THRESHOLD = 0.25

FALLBACK_RESPONSES = [
    "I'm not fully sure I understand. Could you rephrase your question, or "
    "contact our support team at support@example.com for further help?",
    "I don't have a confident answer for that yet. You can try asking "
    "differently, or reach a human agent via support@example.com.",
]

GREETING_PATTERNS = re.compile(
    r"^\s*(hi|hello|hey|hiya|good\s(morning|afternoon|evening))\W*\s*$",
    re.IGNORECASE,
)
THANKS_PATTERNS = re.compile(r"^\s*(thanks|thank you|thx|ty)\W*\s*$", re.IGNORECASE)


def _clean_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


class FAQChatbot:
    """
    Retrieval-based chatbot. Loads a FAQ knowledge base, vectorizes the
    questions with TF-IDF, and matches incoming user queries by cosine
    similarity. Falls back gracefully when confidence is low.
    """

    def __init__(self, faq_path: str):
        self.faq_path = Path(faq_path)
        self.faqs = self._load_faqs()
        self.questions = [faq["question"] for faq in self.faqs]
        self.cleaned_questions = [_clean_text(q) for q in self.questions]

        # ngram_range=(1,2) helps catch short multi-word phrases like
        # "reset password" even when word order differs slightly.
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.cleaned_questions)

    def _load_faqs(self):
        if not self.faq_path.exists():
            raise FileNotFoundError(f"FAQ data file not found: {self.faq_path}")
        with open(self.faq_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or not data:
            raise ValueError("FAQ data must be a non-empty JSON list.")
        return data

    def get_response(self, user_message: str, context: list | None = None) -> dict:
        """
        Returns a dict:
        {
            "response": str,
            "confidence": float,
            "matched_faq_id": int | None,
            "category": str | None,
            "is_fallback": bool
        }
        `context` is an optional list of prior user messages (most recent
        last) used to lightly enrich short/ambiguous follow-up queries.
        """
        raw = (user_message or "").strip()

        if not raw:
            return {
                "response": "It looks like your message was empty — could you type your question?",
                "confidence": 0.0,
                "matched_faq_id": None,
                "category": None,
                "is_fallback": True,
            }

        if GREETING_PATTERNS.match(raw):
            return {
                "response": "Hi there! I'm your support assistant. Ask me anything about "
                "your account, billing, orders, or technical issues.",
                "confidence": 1.0,
                "matched_faq_id": None,
                "category": "greeting",
                "is_fallback": False,
            }

        if THANKS_PATTERNS.match(raw):
            return {
                "response": "You're welcome! Let me know if there's anything else I can help with.",
                "confidence": 1.0,
                "matched_faq_id": None,
                "category": "thanks",
                "is_fallback": False,
            }

        # Score the raw query on its own first.
        cleaned_query = _clean_text(raw)
        query_vec = self.vectorizer.transform([cleaned_query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix)[0]
        best_idx = int(similarities.argmax())
        best_score = float(similarities[best_idx])

        # Only fold in the previous turn for short follow-ups (e.g. "how long
        # does it take?" after "what about shipping") — and only when the raw
        # query itself shares at least one known vocabulary word with the FAQ
        # corpus. Without that guard, out-of-vocabulary/gibberish input (whose
        # TF-IDF vector is all zeros) would silently inherit whatever the
        # *previous* message matched, producing a confident but wrong answer.
        has_vocab_overlap = query_vec.nnz > 0
        if context and has_vocab_overlap and len(raw.split()) <= 4:
            last_context = context[-1].strip()
            if last_context:
                blended_vec = self.vectorizer.transform([_clean_text(f"{last_context} {raw}")])
                blended_similarities = cosine_similarity(blended_vec, self.tfidf_matrix)[0]
                blended_idx = int(blended_similarities.argmax())
                blended_score = float(blended_similarities[blended_idx])
                if blended_score > best_score:
                    best_idx, best_score = blended_idx, blended_score

        if best_score < CONFIDENCE_THRESHOLD:
            fallback_text = FALLBACK_RESPONSES[hash(raw) % len(FALLBACK_RESPONSES)]
            return {
                "response": fallback_text,
                "confidence": round(best_score, 4),
                "matched_faq_id": None,
                "category": None,
                "is_fallback": True,
            }

        matched_faq = self.faqs[best_idx]
        return {
            "response": matched_faq["answer"],
            "confidence": round(best_score, 4),
            "matched_faq_id": matched_faq["id"],
            "category": matched_faq.get("category"),
            "is_fallback": False,
        }

    def list_faqs(self):
        return self.faqs
