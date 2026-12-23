# Gemini Chatbot with RAG — chat with your files

A chatbot built with Python, Flask and Google's Gemini API (free tier). It runs in the
terminal or as a web app. You can upload your own PDFs or notes and ask questions about
them: answers come from your documents and cite the passages they used.

## Features

- **Streaming replies**: answers appear word by word, as in ChatGPT
- **Conversation memory**: the bot remembers earlier messages in the chat
- **Save and load chats**: stored as JSON files
- **Chat with your files (RAG)**: upload PDF, TXT or MD files and get answers from them
- **Citations**: every document answer shows the file, page and passage it used
- **Two interfaces**: a terminal chatbot (`chatbot.py`) and a web app (`app.py`)
- **Friendly errors**: rate limits, a busy server, a bad API key and broken files are all handled

## How the RAG part works

```
Upload:  file → extract text (pypdf) → split into overlapping chunks
              → Gemini embeddings (768 numbers per chunk) → saved as JSON

Ask:     question → embedding → cosine similarity against every chunk (numpy)
              → top 4 chunks + question → Gemini → answer with [1], [2] citations
```

| Step | Where |
|---|---|
| Read PDF / text, keeping page numbers | `rag.py` → `read_pages()` |
| Split into ~1000-character chunks with 150-character overlap | `rag.py` → `split_text()` |
| Turn text into embeddings | `rag.py` → `embed()` |
| Store chunks and vectors | `rag.py` → `ingest()` |
| Find the most relevant chunks | `rag.py` → `search()` |
| Put the excerpts and the question into one prompt | `rag.py` → `build_prompt()` |
| Upload, list and delete documents; document-aware chat | `app.py` |

## Tech stack

Python 3.13 · Flask · Google Gemini API (`google-genai`) · Gemini embeddings · NumPy · pypdf · HTML/CSS/JavaScript

## Run it yourself

1. **Get a free API key** at https://aistudio.google.com/apikey

2. **Clone and install**
   ```bash
   git clone https://github.com/<your-username>/ai-chatbot.git
   cd ai-chatbot
   python -m venv .venv
   .venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```

3. **Add your key**: copy `.env.example` to `.env` and paste your key:
   ```
   GEMINI_API_KEY=your-key-here
   ```

4. **Start the app**
   ```bash
   python app.py        # web app  → open http://127.0.0.1:5000
   python chatbot.py    # or the terminal version
   ```

5. **Chat with a file**: click **Upload PDF / TXT / MD** in the sidebar, then ask a
   question about it. Click **Sources** under an answer to see which passages were used.

## Project structure

```
ai-chatbot/
├── chatbot.py          # Terminal chatbot + shared Gemini setup
├── app.py              # Flask web server (chat, save/load, document routes)
├── rag.py              # Retrieval: read, chunk, embed, store, search
├── templates/
│   └── index.html      # Web interface
├── requirements.txt
└── .env.example        # Template for your API key (the real .env is not in git)
```

## Limitations

- Scanned PDFs with no text layer can't be read (OCR isn't supported)
- Embeddings are stored as JSON files, which suits personal use. For large collections a
  vector database would be better
- Answers are shown as plain text, so markdown like `**bold**` isn't formatted yet

## Roadmap

- [x] Terminal chatbot with memory
- [x] Web app with streaming
- [x] RAG: chat with your files, with citations
- [ ] Agent with tools (function calling): calculator, notes, weather, document search
- [ ] The same agent rebuilt with LangGraph
- [ ] Markdown formatting and personas
