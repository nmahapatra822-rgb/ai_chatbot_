"""
SQLite persistence layer.

Handles schema creation and all reads/writes for conversation logs and
user feedback. Uses short-lived connections (one per operation) with
row-level locking handled by SQLite itself — perfectly fine for a
demo/small-scale FAQ chatbot's write volume.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "chatbot.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    user_message TEXT NOT NULL,
    bot_response TEXT NOT NULL,
    confidence REAL NOT NULL,
    matched_faq_id INTEGER,
    category TEXT,
    is_fallback INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    rating INTEGER NOT NULL,
    comment TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations (id)
);

CREATE INDEX IF NOT EXISTS idx_conversations_session ON conversations (session_id);
CREATE INDEX IF NOT EXISTS idx_conversations_created ON conversations (created_at);
"""


@contextmanager
def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.executescript(SCHEMA)


def log_conversation(session_id: str, user_message: str, bot_response: str,
                      confidence: float, matched_faq_id, category, is_fallback: bool) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO conversations
               (session_id, user_message, bot_response, confidence,
                matched_faq_id, category, is_fallback, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, user_message, bot_response, confidence,
             matched_faq_id, category, int(is_fallback), now),
        )
        return cur.lastrowid


def get_history(session_id: str, limit: int = 50):
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT id, session_id, user_message, bot_response, confidence,
                      matched_faq_id, category, is_fallback, created_at
               FROM conversations
               WHERE session_id = ?
               ORDER BY id ASC
               LIMIT ?""",
            (session_id, limit),
        ).fetchall()
        return [dict(row) for row in rows]


def get_recent_user_messages(session_id: str, limit: int = 5):
    """Used to build lightweight conversational context for the NLP core."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT user_message FROM conversations
               WHERE session_id = ?
               ORDER BY id DESC
               LIMIT ?""",
            (session_id, limit),
        ).fetchall()
        return [row["user_message"] for row in reversed(rows)]


def save_feedback(conversation_id: int, rating: int, comment: str = None) -> int:
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        # Validate the conversation exists to keep referential integrity clean.
        exists = conn.execute(
            "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
        if not exists:
            raise ValueError(f"Conversation id {conversation_id} does not exist.")
        cur = conn.execute(
            """INSERT INTO feedback (conversation_id, rating, comment, created_at)
               VALUES (?, ?, ?, ?)""",
            (conversation_id, rating, comment, now),
        )
        return cur.lastrowid


def get_analytics():
    with get_connection() as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM conversations").fetchone()["c"]
        fallback_count = conn.execute(
            "SELECT COUNT(*) AS c FROM conversations WHERE is_fallback = 1"
        ).fetchone()["c"]
        avg_confidence = conn.execute(
            "SELECT AVG(confidence) AS a FROM conversations"
        ).fetchone()["a"]
        top_categories = conn.execute(
            """SELECT category, COUNT(*) AS count FROM conversations
               WHERE category IS NOT NULL
               GROUP BY category ORDER BY count DESC LIMIT 5"""
        ).fetchall()
        avg_rating = conn.execute(
            "SELECT AVG(rating) AS a FROM feedback"
        ).fetchone()["a"]

        return {
            "total_conversations": total,
            "fallback_count": fallback_count,
            "fallback_rate": round(fallback_count / total, 4) if total else 0.0,
            "average_confidence": round(avg_confidence, 4) if avg_confidence else 0.0,
            "average_rating": round(avg_rating, 2) if avg_rating else None,
            "top_categories": [dict(row) for row in top_categories],
        }
