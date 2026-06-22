# 🤖 Personal AI Assistant

A memory-enabled AI assistant with LangGraph, Groq, ChromaDB, LangSmith, FastAPI, and Streamlit.

## Progress

| Step | Status | Notes |
|---|---|---|
| 1 | ✅ Done | Tools: calculator, weather, doc search |
| 2 | ⬜ Pending | Agent with persistent memory |
| 3 | ⬜ Pending | LangSmith tracing |
| 4 | ⬜ Pending | Guardrails |
| 5 | ⬜ Pending | FastAPI backend with streaming |
| 6 | ⬜ Pending | Streamlit UI |
| 7 | ⬜ Pending | Docker |
| 8 | ⬜ Pending | Deployment |

## Structure

```text
personal_assistant/
├── .env.example
├── README.md
├── requirements.txt
├── tools.py
├── data/
│   └── your_docs.txt
└── chroma_db/
```

## Step 1

This project starts with three tools:
- Calculator
- Weather
- Document search

Run:

```bash
pip install -r requirements.txt
cp .env.example .env
python tools.py
```