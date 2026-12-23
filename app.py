r"""
Project 1b: the same Gemini chatbot, as a web app (Flask).

Run:   .venv\Scripts\python.exe app.py
Open:  http://127.0.0.1:5000

It reuses the Gemini setup and save/load helpers from chatbot.py,
so the terminal version keeps working exactly as before.

Project 2 adds "chat with your files": upload documents in the sidebar,
tick "Answer from my documents", and answers come from your files (see rag.py).
"""

import json
import time
from pathlib import Path

import tempfile

from flask import Flask, Response, jsonify, render_template, request
from google.genai import errors, types
from werkzeug.utils import secure_filename

import rag
from chatbot import (
    MODEL,
    SYSTEM_PROMPT,
    client,
    list_chats,
    load_chat,
    save_chat,
    to_gemini_format,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB upload limit


@app.get("/")
def index():
    return render_template("index.html", model=MODEL)


@app.post("/api/chat")
def chat():
    """Receive the whole conversation, stream Gemini's reply back as plain text.

    With use_docs on, the latest question is swapped for "excerpts + question"
    before it goes to Gemini (the browser's history keeps the plain question),
    and the excerpts used are sent back in an X-Sources header.
    """
    body = request.get_json()
    history = body.get("history", [])
    sources = []

    if body.get("use_docs") and history and history[-1]["role"] == "user":
        question = history[-1]["content"]
        # include the previous question too, so follow-ups like "tell me more" still find the right text
        earlier = [m["content"] for m in history[:-1] if m["role"] == "user"][-1:]
        try:
            hits = rag.search(" ".join(earlier + [question]))
        except (errors.APIError, OSError) as e:
            return Response(f"[Document search failed: {e}]", mimetype="text/plain")
        if hits:
            history = history[:-1] + [{"role": "user", "content": rag.build_prompt(question, hits)}]
            sources = [
                {"doc": h["doc"], "page": h["page"], "score": h["score"], "text": h["text"][:300]}
                for h in hits
            ]

    def generate():
        got_text = False
        try:
            # Gemini's free tier is sometimes "overloaded" (503). If that happens
            # before any text arrived, wait a bit and try again: 1s, 2s, 4s.
            for attempt in range(4):
                try:
                    stream = client.models.generate_content_stream(
                        model=MODEL,
                        contents=to_gemini_format(history),
                        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
                    )
                    for chunk in stream:
                        if chunk.text:
                            got_text = True
                            yield chunk.text
                    break
                except errors.ServerError:
                    if got_text or attempt == 3:
                        raise
                    time.sleep(2**attempt)
            if not got_text:
                yield "[Gemini returned no text - it may have blocked this request.]"
        except errors.ClientError as e:
            if e.code == 429:
                yield "[Free-tier rate limit hit. Wait a minute and try again.]"
            elif e.code in (400, 401, 403) and "key" in str(e).lower():
                yield "[API key problem. Check GEMINI_API_KEY in your .env file.]"
            elif e.code == 404:
                yield f"[Model '{MODEL}' not found. Set GEMINI_MODEL in .env to another model.]"
            else:
                yield f"[API error {e.code}: {e.message}]"
        except errors.ServerError as e:
            yield f"[Gemini is busy right now (error {e.code}). Try again in a minute.]"
        except OSError:
            yield "[Network error. Check your internet connection.]"

    # headers are sent before the streamed body, so the browser gets sources right away
    return Response(
        generate(),
        mimetype="text/plain",
        headers={"X-Sources": json.dumps(sources)},  # json.dumps escapes non-ASCII: header-safe
    )


# ---------- Documents (RAG) ----------
@app.get("/api/docs")
def docs():
    return jsonify(rag.list_docs())


@app.post("/api/docs")
def upload_doc():
    file = request.files.get("file")
    name = secure_filename(file.filename) if file else ""
    if not name or Path(name).suffix.lower() not in rag.ALLOWED:
        return jsonify(error="Please upload a .pdf, .txt or .md file."), 400

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        file.save(path)
        try:
            return jsonify(rag.ingest(path))
        except ValueError as e:
            return jsonify(error=str(e)), 400
        except errors.ClientError as e:
            msg = "Free-tier rate limit hit. Wait a minute." if e.code == 429 else e.message
            return jsonify(error=f"Embedding failed: {msg}"), 502
        except errors.ServerError as e:
            return jsonify(error=f"Gemini is busy (error {e.code}). Try again soon."), 502
        except Exception as e:  # e.g. a broken / encrypted PDF
            return jsonify(error=f"Could not read that file: {e}"), 400


@app.delete("/api/docs/<name>")
def remove_doc(name):
    if rag.delete_doc(name):
        return jsonify(ok=True)
    return jsonify(error="No such document."), 404


@app.get("/api/chats")
def chats():
    return jsonify([c.stem for c in reversed(list_chats())])


@app.post("/api/save")
def save():
    history = request.get_json().get("history", [])
    if not history:
        return jsonify(error="Nothing to save yet."), 400
    return jsonify(name=save_chat(history).stem)


@app.get("/api/load/<name>")
def load(name):
    try:
        return jsonify(history=load_chat(Path(name).name))  # .name blocks "../" tricks
    except (FileNotFoundError, json.JSONDecodeError):
        return jsonify(error="Could not load that chat."), 404


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser (Ctrl+C here to stop).")
    app.run(debug=True)
