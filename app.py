"""
Flask backend for the AI-powered FAQ chatbot.

Endpoints:
    GET  /                  -> chat UI
    POST /api/chat          -> send a message, get a bot response
    GET  /api/history       -> retrieve conversation history for a session
    POST /api/feedback      -> rate a bot response (thumbs up/down)
    GET  /api/analytics     -> aggregate usage stats
    GET  /api/health        -> health check
"""

import logging
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request

import database
from chatbot import FAQChatbot

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("chatbot-app")

BASE_DIR = Path(__file__).parent
FAQ_PATH = BASE_DIR / "data" / "faqs.json"

app = Flask(__name__)

# Initialize DB and load the NLP engine once at startup.
database.init_db()
bot = FAQChatbot(str(FAQ_PATH))


def _bad_request(message: str, status: int = 400):
    return jsonify({"error": message}), status


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True)
    if payload is None:
        return _bad_request("Request body must be valid JSON.")

    message = payload.get("message")
    session_id = payload.get("session_id") or str(uuid.uuid4())

    if not isinstance(message, str) or not message.strip():
        return _bad_request("Field 'message' is required and must be a non-empty string.")

    if len(message) > 1000:
        return _bad_request("Message is too long (max 1000 characters).")

    try:
        context = database.get_recent_user_messages(session_id, limit=3)
        result = bot.get_response(message, context=context)

        conversation_id = database.log_conversation(
            session_id=session_id,
            user_message=message,
            bot_response=result["response"],
            confidence=result["confidence"],
            matched_faq_id=result["matched_faq_id"],
            category=result["category"],
            is_fallback=result["is_fallback"],
        )
    except Exception:
        logger.exception("Error processing chat message")
        return jsonify({"error": "Internal error while processing your message."}), 500

    return jsonify({
        "session_id": session_id,
        "conversation_id": conversation_id,
        "response": result["response"],
        "confidence": result["confidence"],
        "category": result["category"],
        "is_fallback": result["is_fallback"],
    })


@app.route("/api/history", methods=["GET"])
def history():
    session_id = request.args.get("session_id")
    if not session_id:
        return _bad_request("Query parameter 'session_id' is required.")

    limit = request.args.get("limit", default=50, type=int)
    if limit is None or limit <= 0:
        return _bad_request("Query parameter 'limit' must be a positive integer.")

    try:
        rows = database.get_history(session_id, limit=limit)
    except Exception:
        logger.exception("Error fetching history")
        return jsonify({"error": "Internal error while fetching history."}), 500

    return jsonify({"session_id": session_id, "history": rows})


@app.route("/api/feedback", methods=["POST"])
def feedback():
    payload = request.get_json(silent=True)
    if payload is None:
        return _bad_request("Request body must be valid JSON.")

    conversation_id = payload.get("conversation_id")
    rating = payload.get("rating")
    comment = payload.get("comment")

    if not isinstance(conversation_id, int):
        return _bad_request("Field 'conversation_id' is required and must be an integer.")
    if rating not in (-1, 0, 1):
        return _bad_request("Field 'rating' must be one of -1 (bad), 0 (neutral), 1 (good).")
    if comment is not None and not isinstance(comment, str):
        return _bad_request("Field 'comment' must be a string if provided.")

    try:
        feedback_id = database.save_feedback(conversation_id, rating, comment)
    except ValueError as e:
        return _bad_request(str(e), status=404)
    except Exception:
        logger.exception("Error saving feedback")
        return jsonify({"error": "Internal error while saving feedback."}), 500

    return jsonify({"feedback_id": feedback_id, "status": "recorded"})


@app.route("/api/analytics", methods=["GET"])
def analytics():
    try:
        stats = database.get_analytics()
    except Exception:
        logger.exception("Error computing analytics")
        return jsonify({"error": "Internal error while computing analytics."}), 500
    return jsonify(stats)


@app.errorhandler(404)
def not_found(_e):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(405)
def method_not_allowed(_e):
    return jsonify({"error": "Method not allowed"}), 405


@app.errorhandler(500)
def server_error(_e):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
