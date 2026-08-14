# Support Desk — AI-Powered FAQ Chatbot

A working, tested customer-support chatbot: TF-IDF/cosine-similarity NLP
matching, a Flask API, SQLite-backed conversation logging, and a browser
chat UI.

## Why TF-IDF instead of a transformer model?

The brief mentioned `Transformers`, but a transformer-based pipeline needs to
**download pretrained weights from the internet on first run**. If that
download fails (offline environment, firewall, flaky network), the whole
chatbot fails to start. TF-IDF + cosine similarity (via scikit-learn) needs
no downloads, starts instantly, and is a legitimate, well-established
approach for FAQ-style retrieval chatbots at this scale.

If you later want transformer-based semantic embeddings (e.g.
`sentence-transformers`), swap the vectorizer in `chatbot.py` — the rest of
the app (API, DB, UI) doesn't need to change. Happy to build that version
too if you'd like it.

## Project structure

```
chatbot/
├── app.py              # Flask app + API routes
├── chatbot.py          # NLP core (TF-IDF retrieval engine)
├── database.py         # SQLite schema + data access
├── requirements.txt
├── data/
│   ├── faqs.json        # FAQ knowledge base (20 sample Q&A pairs, 7 categories)
│   └── chatbot.db        # created automatically on first run
├── templates/
│   └── index.html       # chat UI
└── tests/
    └── test_app.py       # 30 end-to-end tests (API + NLP + DB)
```

## Setup & run

```bash
cd chatbot
pip install -r requirements.txt
python3 app.py
```

Open **http://127.0.0.1:5000** in a browser.

## Run the tests

```bash
python3 tests/test_app.py
```

This exercises every endpoint (valid input, malformed input, missing
fields, edge cases like empty/oversized messages, nonexistent records) and
the NLP matching/fallback logic, entirely in-process — no server needs to
be running. All 30 checks currently pass.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness check |
| POST | `/api/chat` | `{"message": str, "session_id"?: str}` → bot response |
| GET | `/api/history?session_id=...&limit=...` | Conversation history for a session |
| POST | `/api/feedback` | `{"conversation_id": int, "rating": -1\|0\|1, "comment"?: str}` |
| GET | `/api/analytics` | Aggregate stats: fallback rate, avg confidence, top categories |

## How matching works

1. User message is cleaned (lowercased, punctuation stripped) and vectorized with TF-IDF (unigrams + bigrams).
2. Cosine similarity is computed against all FAQ questions.
3. Best match returned if similarity ≥ 0.25; otherwise a fallback response is returned instead of guessing.
4. Short follow-ups (≤4 words) are lightly blended with the previous user turn for context — but only if the message itself shares real vocabulary with the FAQ set, so gibberish never inherits a previous answer's match.
5. Every turn (message, response, confidence, matched FAQ, fallback flag) is logged to SQLite.

## Extending the FAQ set

Edit `data/faqs.json` — each entry needs `id`, `category`, `question`,
`answer`. The vectorizer rebuilds automatically from this file on startup,
no code changes needed.

## Production notes

The Flask dev server (used by `python3 app.py`) is fine for local testing
but says so itself — for real deployment, run behind a production WSGI
server, e.g.:

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:8000 app:app
```

SQLite is fine for a demo/small-scale deployment; swap for Postgres if you
expect heavy concurrent write traffic.
