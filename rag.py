"""
Project 2: "Chat with your files" - retrieval-augmented generation (RAG).

How it works
1. Ingest:   read a PDF / TXT / MD file -> split into overlapping chunks
2. Embed:    turn every chunk into a vector (a list of numbers) with Gemini
             embeddings. Chunks with similar meaning get similar vectors.
3. Store:    save chunks + vectors to docs/<file>.json (no database needed)
4. Retrieve: embed the user's question the same way, then pick the chunks
             whose vectors point in the most similar direction (cosine similarity)
5. Generate: app.py pastes those chunks into the prompt so Gemini answers
             from your file and cites [1], [2], ...
"""

import json
import os
import re
from pathlib import Path

import numpy as np
from google.genai import types
from pypdf import PdfReader

from chatbot import client

EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
EMBED_DIMS = 768          # smaller vectors = smaller files, quality barely changes
CHUNK_SIZE = 1000         # characters per chunk (roughly 1-2 paragraphs)
CHUNK_OVERLAP = 150       # repeat a bit of text so ideas aren't cut in half
BATCH_SIZE = 100          # max texts per embedding request
ALLOWED = {".pdf", ".txt", ".md"}

DOCS_DIR = Path(__file__).parent / "docs"
DOCS_DIR.mkdir(exist_ok=True)


# ---------- 1. Read files ----------
def read_pages(path: Path) -> list[tuple[int | None, str]]:
    """Return [(page_number, text), ...]. Text files count as one 'page' (None)."""
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(path)
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    return [(None, path.read_text(encoding="utf-8", errors="replace"))]


# ---------- 2. Split into chunks ----------
def split_text(text: str) -> list[str]:
    """Cut text into ~CHUNK_SIZE pieces, preferring to break at paragraphs/sentences."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            # look backwards for a nice place to cut: paragraph, line, sentence, space
            window = text[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(sep)
                if cut > CHUNK_SIZE // 2:
                    end = start + cut + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


# ---------- 3. Embeddings ----------
def embed(texts: list[str], task: str) -> np.ndarray:
    """Embed texts in batches. Returns a (len(texts), EMBED_DIMS) array of unit vectors."""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i : i + BATCH_SIZE],
            config=types.EmbedContentConfig(task_type=task, output_dimensionality=EMBED_DIMS),
        )
        vectors.extend(e.values for e in result.embeddings)
    arr = np.array(vectors, dtype=np.float32)
    # normalise to length 1, so a plain dot product = cosine similarity
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


# ---------- 4. Store ----------
def ingest(path: Path) -> dict:
    """Read, chunk, embed and save one file. Returns a short summary."""
    chunks = [
        {"page": page, "text": piece}
        for page, text in read_pages(path)
        for piece in split_text(text)
    ]
    if not chunks:
        raise ValueError("No text found. (Scanned PDFs without a text layer aren't supported.)")

    vectors = embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    data = {
        "name": path.name,
        "model": EMBED_MODEL,
        "chunks": chunks,
        "vectors": vectors.round(5).tolist(),
    }
    (DOCS_DIR / f"{path.name}.json").write_text(json.dumps(data), encoding="utf-8")
    return {"name": path.name, "chunks": len(chunks)}


def list_docs() -> list[dict]:
    docs = []
    for f in sorted(DOCS_DIR.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        docs.append({"name": data["name"], "chunks": len(data["chunks"])})
    return docs


def delete_doc(name: str) -> bool:
    path = DOCS_DIR / f"{Path(name).name}.json"
    if path.exists():
        path.unlink()
        return True
    return False


# ---------- 5. Retrieve ----------
def search(question: str, k: int = 4) -> list[dict]:
    """Return the k chunks (across all documents) most similar to the question."""
    chunks, vectors = [], []
    for f in DOCS_DIR.glob("*.json"):
        data = json.loads(f.read_text(encoding="utf-8"))
        if data.get("model") != EMBED_MODEL:
            continue  # vectors from different models can't be compared; re-upload it
        for chunk in data["chunks"]:
            chunks.append({**chunk, "doc": data["name"]})
        vectors.extend(data["vectors"])
    if not chunks:
        return []

    query = embed([question], "RETRIEVAL_QUERY")[0]
    scores = np.array(vectors, dtype=np.float32) @ query   # cosine similarity per chunk
    best = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": round(float(scores[i]), 3)} for i in best]


def build_prompt(question: str, hits: list[dict]) -> str:
    """Wrap the user's question with the retrieved excerpts, numbered for citations."""
    excerpts = "\n\n".join(
        f"[{n}] ({h['doc']}{f', page {h['page']}' if h['page'] else ''})\n{h['text']}"
        for n, h in enumerate(hits, 1)
    )
    return (
        "Answer the question using the document excerpts below. "
        "Cite the excerpts you use like [1] or [2]. "
        "If the excerpts don't contain the answer, say so plainly, then answer from "
        "general knowledge only if that is clearly helpful (and say that you did).\n\n"
        f"--- EXCERPTS ---\n{excerpts}\n--- END EXCERPTS ---\n\n"
        f"Question: {question}"
    )
