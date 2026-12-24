# LangGraph RAG Helpdesk

A retrieval-augmented generation (RAG) helpdesk chatbot built with LangGraph, a local FAISS vector store, Ollama embeddings, and email escalation support. Answers grounded queries from indexed documents and escalates unresolved requests.

> **Demo / Data Notice:** This repository uses placeholder `.env.example` configuration and expects synthetic/demo documents. No real credentials or customer data are included.

## Tech Stack
- **Orchestration:** LangGraph
- **Vector Store:** FAISS
- **Embeddings / LLM:** Local Ollama
- **Language:** Python

## Project Structure
```text
langgraph-rag-helpdesk/
├── .env.example
├── .gitignore
├── rag_agent_bot.py
├── requirements.txt
└── vector_store.py
```

## Quick Start
```bash
git clone https://github.com/dwivediishan457/langgraph-rag-helpdesk.git
cd langgraph-rag-helpdesk
pip install -r requirements.txt
cp .env.example .env
python rag_agent_bot.py
```

## Status
Local portfolio prototype designed to run with Ollama and SMTP credentials configured in `.env`.
