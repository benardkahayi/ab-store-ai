# ab-store-ai

Bilingual (en/sw) RAG customer-support API for AB Store China Agency. See README.md for setup.

Stack: Python 3.11, FastAPI, LangChain/LangGraph, ChromaDB + BM25 (rank-bm25), EURI API, SQLite

## Commands
- `pip install -r requirements.txt` (inside `.venv`)
- `python -m pytest`
- `python scripts/index_knowledge_base.py` after editing `knowledge_base/`
- `python evaluation/retrieval_eval.py`
- `uvicorn app.main:app --reload`

## Layout
- `app/main.py` routes; `app/config.py` settings; `app/security.py`; `app/handoff.py`
- `app/rag/` loader, splitter, vector_store, hybrid_retriever, prompts, pipeline (tool calling), memory, chat_store (SQLite), language
- `app/tools/shipping.py` official rates (single source in code); `app/tools/chat_tools.py` LLM tools
- `knowledge_base/` bilingual Markdown; `evaluation/`; `scripts/`; `tests/`

## Conventions
- Secrets only in `.env`; `.env.example` stays blank.
- Money uses `Decimal`; never let the LLM do arithmetic, add a tool instead.
- Rates live in `app/tools/shipping.py` and the KB; `tests/test_rates_consistency.py` keeps them in sync.
- Every KB section has English and Kiswahili text; customer questions go under "Maswali ya Wateja".
- Files use Windows (CRLF) line endings.
