import os
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE, ".env"))

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"

SYSTEM = (
    "You are Route-Thala, a friendly and concise travel assistant. Help with destinations, "
    "itineraries, routes, budgets, best season, local tips and packing lists. Keep answers "
    "short and practical, use plain text with short numbered lines where useful, no emojis, "
    "no em dashes. Prices are estimates; remind users to confirm before booking. "
    "If asked about something unrelated to travel, politely steer back to travel."
)

app = Flask(__name__)


@app.get("/")
def home():
    return send_from_directory(BASE, "index.html")


@app.post("/api/chat")
def chat():
    if not API_KEY:
        return jsonify(error="GEMINI_API_KEY is not set in .env"), 503
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()[:2000]
    if not message:
        return jsonify(error="Empty message"), 400

    contents = []
    for h in (data.get("history") or [])[-10:]:
        role = "user" if h.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": str(h.get("text", ""))[:2000]}]})
    contents.append({"role": "user", "parts": [{"text": message}]})

    try:
        r = requests.post(
            URL,
            headers={"x-goog-api-key": API_KEY, "Content-Type": "application/json"},
            json={
                "system_instruction": {"parts": [{"text": SYSTEM}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.7, "maxOutputTokens": 800},
            },
            timeout=30,
        )
        r.raise_for_status()
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        return jsonify(reply=text)
    except Exception as e:
        return jsonify(error=f"Model request failed: {e}"), 502


if __name__ == "__main__":
    app.run(debug=True, port=5000)
