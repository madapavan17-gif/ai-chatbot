"""
Project 1: CLI chatbot with memory (Google Gemini, free tier).

Features
- Streams Gemini's reply word by word
- Remembers the conversation (sends full history each turn)
- Saves / loads chats as JSON files in the chats/ folder
- Commands: /help /save /load /list /clear /quit
"""

import json
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

# ---------- Settings ----------
load_dotenv()  # reads GEMINI_API_KEY (and optional GEMINI_MODEL) from .env

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
SYSTEM_PROMPT = (
    "You are a friendly, helpful assistant. "
    "Keep answers clear and concise unless the user asks for detail."
)
CHATS_DIR = Path(__file__).parent / "chats"
CHATS_DIR.mkdir(exist_ok=True)

if not os.getenv("GEMINI_API_KEY"):
    raise SystemExit(
        "No API key found. Create a .env file next to chatbot.py containing:\n"
        "GEMINI_API_KEY=your-key-here"
    )

client = genai.Client()  # picks up GEMINI_API_KEY automatically


# ---------- Core: ask Gemini ----------
def to_gemini_format(history: list[dict]) -> list[dict]:
    """Our simple history -> the format Gemini expects.

    We store:  {"role": "user" | "assistant", "content": "text"}
    Gemini wants: {"role": "user" | "model", "parts": [{"text": "text"}]}
    """
    return [
        {
            "role": "model" if msg["role"] == "assistant" else "user",
            "parts": [{"text": msg["content"]}],
        }
        for msg in history
    ]


def ask_gemini(history: list[dict]) -> str:
    """Send the whole conversation to Gemini, stream the answer, return its text."""
    reply_parts = []

    stream = client.models.generate_content_stream(
        model=MODEL,
        contents=to_gemini_format(history),
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    for chunk in stream:
        if chunk.text:
            print(chunk.text, end="", flush=True)
            reply_parts.append(chunk.text)

    print()  # newline after the streamed reply

    reply = "".join(reply_parts)
    if not reply:
        print("[Gemini returned no text - it may have blocked this request.]")
    return reply


# ---------- Save / load ----------
def save_chat(history: list[dict]) -> Path:
    name = datetime.now().strftime("chat_%Y-%m-%d_%H-%M-%S.json")
    path = CHATS_DIR / name
    path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def list_chats() -> list[Path]:
    return sorted(CHATS_DIR.glob("*.json"))


def load_chat(filename: str) -> list[dict]:
    path = CHATS_DIR / filename
    if not path.suffix:
        path = path.with_suffix(".json")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- Main loop ----------
HELP = """Commands:
  /save          save this chat to chats/
  /list          show saved chats
  /load <file>   load a saved chat (e.g. /load chat_2026-12-17_10-00-00)
  /clear         start a fresh conversation
  /quit          exit
"""


def main():
    history: list[dict] = []
    print(f"Gemini Chatbot ({MODEL}) - type /help for commands.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        # --- commands ---
        if user_input.startswith("/"):
            cmd, _, arg = user_input.partition(" ")
            if cmd == "/quit":
                if history and input("Save before quitting? (y/n): ").lower() == "y":
                    print(f"Saved to {save_chat(history)}")
                print("Bye!")
                break
            elif cmd == "/help":
                print(HELP)
            elif cmd == "/save":
                if history:
                    print(f"Saved to {save_chat(history)}")
                else:
                    print("Nothing to save yet.")
            elif cmd == "/list":
                chats = list_chats()
                print("\n".join(c.stem for c in chats) if chats else "No saved chats.")
            elif cmd == "/load":
                try:
                    history = load_chat(arg.strip())
                    print(f"Loaded {len(history)} messages. Continue chatting!")
                except (FileNotFoundError, json.JSONDecodeError):
                    print("Could not load that file. Use /list to see names.")
            elif cmd == "/clear":
                history = []
                print("Conversation cleared.")
            else:
                print("Unknown command. Type /help.")
            continue

        # --- normal chat turn ---
        history.append({"role": "user", "content": user_input})
        print("Gemini: ", end="", flush=True)

        try:
            reply = ask_gemini(history)
            if reply:
                history.append({"role": "assistant", "content": reply})
            else:
                history.pop()
        except errors.ClientError as e:  # 4xx: bad key, rate limit, bad model name...
            history.pop()
            if e.code == 429:
                print("\n[Free-tier rate limit hit. Wait a minute and try again.]")
            elif e.code in (400, 401, 403) and "key" in str(e).lower():
                print("\n[API key problem. Check GEMINI_API_KEY in your .env file.]")
            elif e.code == 404:
                print(f"\n[Model '{MODEL}' not found. Set GEMINI_MODEL in .env to another model.]")
            else:
                print(f"\n[API error {e.code}: {e.message}]")
        except errors.ServerError as e:  # 5xx: Google's side
            history.pop()
            print(f"\n[Gemini server error {e.code}. Try again in a moment.]")
        except OSError:
            history.pop()
            print("\n[Network error. Check your internet connection.]")


if __name__ == "__main__":
    main()
