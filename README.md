# BharatAssist AI Backend

A multi-step, session-based, streaming AI backend built using:

- LangGraph (Agent Orchestration)
- Ollama (LLM Planning)
- FAISS (RAG)
- FastAPI (Backend)
- Server-Sent Events (Streaming)

## Features

- Multi-step tool planning
- LLM-based escalation reasoning
- Session-isolated conversation memory
- Streaming responses (SSE)
- Voice-ready architecture

## Run Locally

```bash
python -m uvicorn api:app --reload

