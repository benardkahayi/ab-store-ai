# AB Store AI Assistant

Bilingual (English / Kiswahili) customer-support chatbot for **AB Store China Agency**.
It answers from AB Store's own knowledge base, calculates shipping costs with
fixed rules, remembers each conversation, and hands difficult cases to a person.

**Stack:** FastAPI · LangChain / LangGraph · ChromaDB + BM25 hybrid search · EURI API (OpenAI-compatible) · SQLite

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env      # then put your EURI_API_KEY in .env
python scripts/index_knowledge_base.py
```

> Put secrets in `.env` only. `.env.example` is committed to git and must stay blank.

## Run

```powershell
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try the API.
In production, run behind a proxy with `--proxy-headers` so rate limiting sees real customer IPs.

## Test and evaluate

```powershell
python -m pytest                          # unit tests (no API key needed)
python evaluation/retrieval_eval.py       # retrieval quality on 56 EN/SW questions (needs key)
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/support/chat` | Ask a question. Send `session_id` from the first reply to continue the conversation. Leave out `language` to detect English/Kiswahili automatically. |
| `POST /api/support/handoff` | Pass a customer to the AB Store team (saved to SQLite, emailed if SMTP is set). |
| `POST /api/shipping/quote` | Product subtotal + shipping estimate. |
| `POST /api/shipping/estimate` | Check a shipping estimate against the standard air/sea rate. |
| `GET /health` | Health check. |

Chat replies include `human_support_required: true` when the bot could not answer; show a "talk to a person" option then.

## Updating business information

1. Edit or add Markdown files in `knowledge_base/` (English and Kiswahili sections, `##` headings).
2. If a **rate** changed, also change it in `app/tools/shipping.py` (exchange rate: `EXCHANGE_RATE_TZS_PER_USD` in `.env`).
   `python -m pytest` lists every file that still has the old number.
3. Re-index and restart the API:
   ```powershell
   python scripts/index_knowledge_base.py
   ```

## Project layout

```
app/
  main.py              API routes, sessions, CORS, fallback answers
  config.py            settings read from .env
  security.py          rate limit and optional API key
  handoff.py           human-support requests (SQLite + email)
  rag/                 retrieval, prompt, LLM, chat memory, language detection
  tools/               shipping calculations used by the chatbot
knowledge_base/        business facts the bot answers from (EN + SW)
evaluation/            retrieval test questions and results
scripts/               indexing and EURI connection checks
tests/                 unit tests
data/                  runtime databases (git-ignored)
```
