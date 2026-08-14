"""
End-to-end tests for the chatbot Flask app using Flask's built-in test client
(no live server / network needed). Run with: python3 tests/test_app.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Point the DB at a temp file for test isolation before importing app/database.
import database  # noqa: E402
_tmp_dir = tempfile.mkdtemp()
database.DB_PATH = __import__("pathlib").Path(_tmp_dir) / "test.db"

import app as app_module  # noqa: E402

client = app_module.app.test_client()

passed = 0
failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  PASS  {name}")
    else:
        failed += 1
        print(f"  FAIL  {name}  {detail}")


print("== Health check ==")
r = client.get("/api/health")
check("health returns 200", r.status_code == 200, r.status_code)
check("health returns ok status", r.get_json() == {"status": "ok"})

print("== Homepage ==")
r = client.get("/")
check("index page loads", r.status_code == 200)
check("index page has chat form", b"composer" in r.data)

print("== Chat: valid FAQ match ==")
r = client.post("/api/chat", json={"message": "How do I reset my password?", "session_id": "test-1"})
data = r.get_json()
check("chat returns 200", r.status_code == 200, r.status_code)
check("response is non-empty", bool(data.get("response")))
check("matched with reasonable confidence", data.get("confidence", 0) > 0.25, data)
check("not a fallback", data.get("is_fallback") is False)
check("category present", data.get("category") == "Account", data)
conversation_id = data.get("conversation_id")
check("conversation_id returned", isinstance(conversation_id, int))

print("== Chat: nonsense query triggers fallback ==")
r = client.post("/api/chat", json={"message": "zzz qwerty asdf unrelated gibberish 12345", "session_id": "test-1"})
data = r.get_json()
check("fallback status 200", r.status_code == 200)
check("is_fallback true", data.get("is_fallback") is True, data)

print("== Chat: greeting handled ==")
r = client.post("/api/chat", json={"message": "hello", "session_id": "test-1"})
data = r.get_json()
check("greeting handled without fallback", data.get("is_fallback") is False, data)

print("== Chat: empty message rejected ==")
r = client.post("/api/chat", json={"message": "   ", "session_id": "test-1"})
check("empty message returns 400", r.status_code == 400, r.status_code)

print("== Chat: missing message field rejected ==")
r = client.post("/api/chat", json={"session_id": "test-1"})
check("missing message returns 400", r.status_code == 400, r.status_code)

print("== Chat: non-JSON body rejected ==")
r = client.post("/api/chat", data="not json", content_type="text/plain")
check("non-json returns 400", r.status_code == 400, r.status_code)

print("== Chat: oversized message rejected ==")
r = client.post("/api/chat", json={"message": "x" * 2000, "session_id": "test-1"})
check("oversized message returns 400", r.status_code == 400, r.status_code)

print("== Chat: auto-generates session_id if missing ==")
r = client.post("/api/chat", json={"message": "what payment methods do you accept"})
data = r.get_json()
check("auto session_id generated", bool(data.get("session_id")))

print("== Context: short follow-up uses prior turn ==")
sid = "test-context"
client.post("/api/chat", json={"message": "tell me about shipping", "session_id": sid})
r = client.post("/api/chat", json={"message": "how long does it take?", "session_id": sid})
data = r.get_json()
check("follow-up gets non-fallback or reasonable response", isinstance(data.get("response"), str) and len(data["response"]) > 0, data)

print("== Context: short gibberish must NOT inherit prior match ==")
sid2 = "test-context-gibberish"
client.post("/api/chat", json={"message": "how do I cancel my subscription?", "session_id": sid2})
r = client.post("/api/chat", json={"message": "asdkfj laksdjf random gibberish", "session_id": sid2})
data = r.get_json()
check("short gibberish falls back instead of inheriting context", data.get("is_fallback") is True, data)

print("== History ==")
r = client.get("/api/history", query_string={"session_id": "test-1"})
data = r.get_json()
check("history returns 200", r.status_code == 200)
check("history has entries", len(data.get("history", [])) >= 3, data)

r = client.get("/api/history")
check("history without session_id returns 400", r.status_code == 400)

print("== Feedback ==")
r = client.post("/api/feedback", json={"conversation_id": conversation_id, "rating": 1})
check("feedback returns 200", r.status_code == 200, r.get_json())

r = client.post("/api/feedback", json={"conversation_id": 999999, "rating": 1})
check("feedback on nonexistent conversation returns 404", r.status_code == 404, r.status_code)

r = client.post("/api/feedback", json={"conversation_id": conversation_id, "rating": 5})
check("invalid rating value returns 400", r.status_code == 400, r.status_code)

print("== Analytics ==")
r = client.get("/api/analytics")
data = r.get_json()
check("analytics returns 200", r.status_code == 200)
check("analytics has total_conversations", "total_conversations" in data, data)
check("analytics total matches activity", data["total_conversations"] > 0, data)

print("== 404 handling ==")
r = client.get("/api/nonexistent")
check("unknown route returns 404", r.status_code == 404)

print("\n" + "=" * 40)
print(f"RESULTS: {passed} passed, {failed} failed")
print("=" * 40)

if failed > 0:
    sys.exit(1)
